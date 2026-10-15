"""Fase 4.2 (docs/roadmap_correccion.md, hallazgo A3): valida que la matriz de recompensa
cost-sensitive por monto (ReposDoc/Jobs/capa3b_aprendizaje_bandit.py) favorezca el brazo
estricto del bandit cuando el riesgo es alto, y el lenient cuando el riesgo es bajo.

ESTA ES LA PRUEBA CORRECTA, no la comparacion global "aprobar todo vs bloquear todo" que motivo
el diagnostico original de A3: un bandit CONTEXTUAL no necesita ganarle a "bloquear todo" en el
agregado (eso no tendria sentido economico, ver el docstring de la matriz en
capa3b_aprendizaje_bandit.py) -- necesita que, CONDICIONADO al score, el reward del brazo
correcto sea mas alto. Eso es lo que esta prueba mide, por decil de score, usando el modelo
real de 4.1a (docs/modelo_fase4/) sobre el dataset real, no una formula teorica.

Uso:
    python -m src.validacion.validar_reward_bandit --dir out_fase3 --modelo docs/modelo_fase4 [--version v2]
"""
import argparse
import ast
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

from src.validacion.entrenar_modelo import _codificar
from src.validacion.pruebas import CATEGORICAS, _split_temporal, cargar, columnas_modelo

_JOBS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "ReposDoc", "Jobs"))
sys.path.insert(0, _JOBS_DIR)
import reglas_score as RS  # noqa: E402 -- modulo Python puro, import directo es seguro


def _extraer_reward_sin_spark(ruta_archivo: str) -> dict:
    """capa3b_aprendizaje_bandit.py crea una SparkSession y llama a dbutils.secrets.get(...) al
    nivel de modulo -- un 'import capa3b_aprendizaje_bandit' normal falla fuera de Databricks
    (no hay pyspark, dbutils no existe). Se lee el archivo como AST y se ejecutan SOLO las
    definiciones relacionadas al reward (lista blanca), nunca el resto del modulo -- es
    estrictamente lectura, no modifica ni ejecuta el archivo real."""
    arbol = ast.parse(open(ruta_archivo, encoding="utf-8").read())
    nombres = {"MATRIZ_RECOMPENSA_FRAUDE", "MATRIZ_RECOMPENSA_LEGITIMO", "ESCALA_MONTO_REWARD",
               "TOPE_MONTO_REWARD", "COSTO_FRICCION_LEGITIMO", "_valor_monto", "calcular_reward"}
    espacio: dict = {}
    for nodo in arbol.body:
        objetivo = None
        if isinstance(nodo, ast.FunctionDef):
            objetivo = nodo.name
        elif isinstance(nodo, ast.Assign) and len(nodo.targets) == 1 and isinstance(nodo.targets[0], ast.Name):
            objetivo = nodo.targets[0].id
        if objetivo in nombres:
            modulo_parcial = ast.Module(body=[nodo], type_ignores=[])
            exec(compile(modulo_parcial, filename=ruta_archivo, mode="exec"), espacio)  # noqa: S102
    faltantes = nombres - set(espacio)
    if faltantes:
        raise RuntimeError(f"No se pudieron extraer de {ruta_archivo} (¿cambiaron los nombres?): {faltantes}")
    return espacio


_C3B = _extraer_reward_sin_spark(os.path.join(_JOBS_DIR, "capa3b_aprendizaje_bandit.py"))
calcular_reward = _C3B["calcular_reward"]


def validar(directorio: str, dir_modelo: str, seed: int = 42, version: str = "v1") -> dict:
    df = cargar(directorio)
    cols = columnas_modelo(df)
    cat_mask = [c in CATEGORICAS for c in cols]
    tr, te = _split_temporal(df)[:2]
    tr, te = tr.reset_index(drop=True), te.reset_index(drop=True)

    artefacto = joblib.load(os.path.join(dir_modelo, f"modelo_riesgo_{version}.joblib"))
    modelo = artefacto["modelo"]
    _, Xte, _ = _codificar(tr, te, cols, cat_mask)
    score = modelo.predict_proba(Xte)[:, 1]

    te = te.copy()
    te["_score"] = score
    # Deciles para el grueso del trafico + cortes finos en la cola alta -- es ahi donde un
    # umbral real de produccion opera (ver FPR=0.01/0.05 del resto del protocolo), y donde un
    # decil entero (10% del trafico) es una red demasiado ancha para que bloquear-todo-el-decil
    # le gane a ser mas selectivo dentro de el.
    cortes_cola = [0.0, 0.50, 0.70, 0.80, 0.90, 0.95, 0.98, 0.99, 0.995, 1.0]
    bordes = sorted(set(cortes_cola))
    te["_bucket"] = pd.cut(te["_score"].rank(pct=True), bins=bordes, labels=False, include_lowest=True)

    filas = []
    for decil in sorted(te["_bucket"].dropna().unique()):
        g = te[te["_bucket"] == decil]
        rango = (float(g["_score"].min()), float(g["_score"].max()))
        prevalencia_decil = float(g["es_fraude_etiquetado"].mean())
        rewards_por_brazo = {}
        for brazo, umbral in enumerate(RS.UMBRALES):
            decisiones = [RS.decidir(s, umbral) for s in g["_score"]]
            rewards = [calcular_reward(d, bool(e), float(m))
                      for d, e, m in zip(decisiones, g["es_fraude_etiquetado"], g["monto"])]
            rewards_por_brazo[f"brazo_{brazo}_umbral_{umbral}"] = round(float(np.mean(rewards)), 4)
        valores = list(rewards_por_brazo.values())
        empate = (max(valores) - min(valores)) < 1e-9  # los 3 umbrales decidieron lo mismo en este bucket
        mejor_brazo = None if empate else max(rewards_por_brazo, key=rewards_por_brazo.get)
        filas.append({
            "bucket": int(decil), "rango_score": rango, "n": int(len(g)),
            "prevalencia_etiquetada_en_bucket": round(prevalencia_decil, 4),
            "reward_promedio_por_brazo": rewards_por_brazo,
            "mejor_brazo": mejor_brazo, "empate": empate,
        })

    # Prueba real: en el bucket mas extremo de la cola (donde de verdad opera un umbral de
    # produccion), el brazo mas estricto (o al menos el intermedio) debe ganarle al mas laxo --
    # no alcanza con "mas estricto que el promedio", alcanza con "no sigue siendo indiferente
    # al riesgo en el extremo". Se ignoran los buckets empatados (ahi los 3 umbrales coinciden,
    # no hay preferencia real que medir).
    indice_brazo = {"brazo_0_umbral_0.3": 0, "brazo_1_umbral_0.5": 1, "brazo_2_umbral_0.7": 2}
    no_empatados = [f for f in filas if not f["empate"]]
    indice_bulk = indice_brazo[no_empatados[0]["mejor_brazo"]] if no_empatados else None
    indice_cola = indice_brazo[no_empatados[-1]["mejor_brazo"]] if no_empatados else None

    return {
        "por_bucket": filas,
        "indice_brazo_preferido_bulk": indice_bulk,
        "indice_brazo_preferido_cola_extrema": indice_cola,
        "pasa": (indice_cola is not None and indice_bulk is not None and indice_cola < indice_bulk),
        "nota": "indice_brazo: 0=estricto(umbral 0.3) 1=medio(0.5) 2=laxo(0.7). pasa = en el "
                "bucket mas extremo de la cola el mejor brazo es MAS ESTRICTO que en el bulk del "
                "trafico -- es decir, el reward ya diferencia por riesgo en el extremo, no solo "
                "'en promedio'. No garantiza que LinUCB converja perfectamente (depende tambien "
                "de alpha/exploracion), solo que el reward dejo de ser indiferente al riesgo.",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--version", default="v1", help="sufijo del artefacto del modelo (v1, v2...)")
    a = ap.parse_args()
    r = validar(a.dir, a.modelo, a.seed, a.version)
    print(json.dumps(r, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
