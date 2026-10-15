"""Fase 4.1a (docs/roadmap_correccion.md, hallazgo A2): entrenar y versionar un modelo de
riesgo real, y compararlo en igualdad de condiciones contra la heuristica de pesos fijos que
hoy usa capa3_cads.py (ReposDoc/Jobs/reglas_score.py).

ALCANCE DE 4.1a -- leer antes de extender esto:
  Esto es SOLO entrenamiento y validacion OFFLINE (sin Azure, sin tocar ReposDoc/Jobs/). El
  cableado hacia capa3_cads.py (que cargaria este artefacto desde Blob Storage y lo usaria en
  produccion Spark) es 4.1b, deliberadamente diferido a la Fase 5 -- ver la conversacion sobre
  impacto de infraestructura en docs/roadmap_correccion.md.

LIMITACIONES DECLARADAS (no resueltas aqui a proposito):
  1. La codificacion de columnas categoricas se fija contra lo observado en ESTE dataset de
     entrenamiento, no contra un vocabulario canonico del esquema. Portarla a produccion exige
     fijarla contra el vocabulario real (4.1b), no contra una corrida particular.
  2. El score de la heuristica se calcula con features_2a vacio (no hay Redis offline) y
     features_2b aproximado solo con el booleano de ciclo que el propio evento ya trae (es lo
     unico que GESF relaya para ese factor especifico, ver capa2b_gesf.py). Esto SUBESTIMA
     levemente el score real en produccion para relaciones con historial ya acumulado en Redis
     -- es el precio de comparar sin depender de Azure.
  3. Esto NO es la prueba automatica de circularidad de 4.3 (esa se construye aparte, sobre las
     features que este modelo realmente use).

Uso:
    python -m src.validacion.entrenar_modelo --dir out_fase3 --salida docs/modelo_fase4 [--version v2]
"""
import argparse
import datetime as dt
import json
import os
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.validacion.pruebas import CATEGORICAS, _auc, _gbm, _split_temporal, cargar, columnas_modelo

# Import de SOLO LECTURA de la heuristica actual, para comparar en igualdad de condiciones.
# No se modifica ningun archivo de ReposDoc/Jobs/.
_JOBS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "ReposDoc", "Jobs"))
sys.path.insert(0, _JOBS_DIR)
import reglas_score as RS  # noqa: E402


def _git_commit() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                           text=True, check=True, cwd=os.path.dirname(_JOBS_DIR))
        return r.stdout.strip()
    except Exception:
        return "desconocido"


def _codificar(df_train: pd.DataFrame, df_eval: pd.DataFrame, cols, cat_mask):
    """Codificacion categorica fijada en TRAIN (nunca en test): una categoria no vista en
    entrenamiento se trata como 'desconocida' (NaN) en evaluacion, en vez de que el propio
    conjunto de test defina sus propios codigos (eso si seria fuga del esquema de codificacion,
    aunque no de la etiqueta)."""
    codigos = {}
    Xtr = pd.DataFrame(index=df_train.index)
    Xev = pd.DataFrame(index=df_eval.index)
    for c, es_cat in zip(cols, cat_mask):
        if es_cat:
            cats = sorted(df_train[c].dropna().unique().tolist())
            codigo = {v: float(i) for i, v in enumerate(cats)}
            codigos[c] = codigo
            Xtr[c] = df_train[c].map(codigo)
            Xev[c] = df_eval[c].map(codigo)  # NaN si la categoria no estaba en train
        else:
            Xtr[c] = pd.to_numeric(df_train[c].astype(float), errors="coerce")
            Xev[c] = pd.to_numeric(df_eval[c].astype(float), errors="coerce")
    return Xtr, Xev, codigos


_CAMPOS_HEURISTICA = [
    "event_type", "documento.tiene_oc_asociada", "documento.diferencia_pct_factura_oc",
    "documento.similitud_factura_max_30d", "dispositivo.dispositivo_reconocido",
    "dispositivo.red_conexion", "contexto_temporal.es_horario_habitual",
    "comportamiento.transacciones_recientes_comprador", "comportamiento.razon_salida_entrada_24h",
    "comportamiento.horas_desde_ultima_entrada", "proveedor.dias_desde_cambio_cuenta_destino",
    "proveedor.cuenta_compartida_n", "proveedor.antiguedad_dias", "geo.pais_cuenta_destino",
    "geo.pais_proveedor", "grafo.atributos_compartidos_n", "grafo.forma_parte_de_ciclo",
    "grafo.grado_conectividad_proveedor", "relacion_historica.desviacion_monto_categoria",
    "relacion_historica.num_transacciones_previas",
]


def _fila_a_evento(fila: pd.Series) -> dict:
    ev = {}
    for campo in _CAMPOS_HEURISTICA:
        bloque, _, clave = campo.partition(".")
        if clave:
            ev.setdefault(bloque, {})[clave] = fila[campo]
        else:
            ev[bloque] = fila[campo]
    return ev


def _score_heuristica(df_eval: pd.DataFrame) -> np.ndarray:
    scores = np.empty(len(df_eval))
    for i, (_, fila) in enumerate(df_eval.iterrows()):
        evento = _fila_a_evento(fila)
        f2b = {"forma_parte_de_ciclo": fila["grafo.forma_parte_de_ciclo"]}
        factores = RS.calcular_factores(evento, {}, f2b)
        scores[i] = RS.calcular_score(factores)
    return scores


def _recall_por_tipologia(te: pd.DataFrame, p: np.ndarray, fpr_obj: float) -> dict:
    es_real = te["es_fraude_real"].values
    legit = p[~es_real]
    umbral = float(np.quantile(legit, 1 - fpr_obj))
    out = {}
    for tip, g in te[es_real].groupby("tipologia"):
        idx = g.index.to_numpy()
        out[tip] = {"n_test": int(len(g)), "recall": float((p[idx] > umbral).mean())}
    return out, umbral


def comparar(directorio: str, seed: int = 42, importancia: str = "top10") -> dict:
    """Entrena el modelo con particion temporal y lo compara contra la heuristica sobre el
    mismo test. No escribe nada a disco: lo usan entrenar() (que versiona el artefacto) y el
    reporte multi-semilla de cierre de Fase 4 (src/validacion/reporte_cierre_fase4.py).
    importancia: "top10" (como 4.1a), "todas" (ranking completo, para cruzar contra P11) o
    "ninguna" (mas rapido, para la rejilla multi-semilla)."""
    df = cargar(directorio)
    cols = columnas_modelo(df)
    cat_mask = [c in CATEGORICAS for c in cols]
    tr, te, corte = _split_temporal(df)
    te = te.reset_index(drop=True)
    tr = tr.reset_index(drop=True)
    y_tr = tr["es_fraude_etiquetado"].astype(int).values
    y_te_real = te["es_fraude_real"].astype(int).values

    Xtr, Xte, codigos = _codificar(tr, te, cols, cat_mask)
    modelo = _gbm(Xtr, y_tr, cat_mask, seed=seed)
    p_modelo = modelo.predict_proba(Xte)[:, 1]
    p_heur = _score_heuristica(te)

    auc_m, prauc_m = _auc(y_te_real, p_modelo), average_precision_score(y_te_real, p_modelo)
    auc_h, prauc_h = _auc(y_te_real, p_heur), average_precision_score(y_te_real, p_heur)

    recall_m_01, umb_m_01 = _recall_por_tipologia(te, p_modelo, 0.01)
    recall_h_01, umb_h_01 = _recall_por_tipologia(te, p_heur, 0.01)
    recall_m_05, _ = _recall_por_tipologia(te, p_modelo, 0.05)
    recall_h_05, _ = _recall_por_tipologia(te, p_heur, 0.05)

    # HistGradientBoostingClassifier no expone feature_importances_ (eso es de
    # GradientBoostingClassifier/Random Forest) -- se usa importancia por permutacion, que
    # aplica a cualquier estimador. n_repeats bajo porque es sobre ~20k filas de test.
    importancias = {}
    if importancia != "ninguna":
        from sklearn.inspection import permutation_importance

        perm = permutation_importance(modelo, Xte, y_te_real, scoring="roc_auc", n_repeats=3,
                                       random_state=seed, n_jobs=-1)
        ranking = sorted(zip(cols, [float(x) for x in perm.importances_mean]), key=lambda kv: -kv[1])
        importancias = dict(ranking[:10])

    metadata = {
        "entrenado_en": dt.datetime.now(dt.timezone.utc).isoformat(),
        "commit_git": _git_commit(),
        "dataset_dir": os.path.abspath(directorio),
        "n_train": len(tr), "n_test": len(te), "corte_temporal": str(corte),
        "seed_modelo": seed,
        "schema_version_dataset": "2.0",
        "columnas_modelo": cols,
        "columnas_categoricas": [c for c, m in zip(cols, cat_mask) if m],
        "comparacion": {
            "modelo": {"auc_temporal": auc_m, "pr_auc_temporal": prauc_m,
                       "recall_por_tipologia_fpr01": recall_m_01, "recall_por_tipologia_fpr05": recall_m_05,
                       "umbral_fpr01": umb_m_01},
            "heuristica_actual": {"auc_temporal": auc_h, "pr_auc_temporal": prauc_h,
                                  "recall_por_tipologia_fpr01": recall_h_01, "recall_por_tipologia_fpr05": recall_h_05,
                                  "umbral_fpr01": umb_h_01,
                                  "nota": "features_2a vacio, features_2b aproximado solo con el ciclo del propio "
                                          "evento -- subestima el score real de produccion con Redis poblado."},
        },
        "top10_importancia_features": importancias,
        "importancia_permutacion_completa": dict(ranking) if importancia == "todas" else None,
        "limitaciones": [
            "Codificacion categorica fijada contra este dataset, no contra un vocabulario canonico "
            "del esquema -- portar a produccion (4.1b) exige fijarla contra el esquema real.",
            "No reemplaza la prueba automatica de circularidad (4.3): no se verifico aqui si alguna "
            "feature de top-importancia es funcion determinista 1:1 de un parametro de construccion.",
        ],
    }

    artefacto = {"modelo": modelo, "columnas": cols, "cat_mask": cat_mask, "codigos_categoricos": codigos,
                 "metadata": metadata}
    return artefacto


def entrenar(directorio: str, salida: str, seed: int = 42, version: str = "v1") -> dict:
    """version: sufijo del artefacto. Un modelo reentrenado sobre otra distribucion se versiona
    con un sufijo nuevo (v2, v3...) -- nunca pisa el anterior, que queda como evidencia del
    reporte con el que se produjo."""
    artefacto = comparar(directorio, seed, importancia="todas")
    metadata = artefacto["metadata"]
    os.makedirs(salida, exist_ok=True)
    ruta_modelo = os.path.join(salida, f"modelo_riesgo_{version}.joblib")
    if os.path.exists(ruta_modelo):
        raise FileExistsError(f"{ruta_modelo} ya existe -- usar un --version nuevo en vez de sobrescribir.")
    joblib.dump(artefacto, ruta_modelo)
    with open(os.path.join(salida, f"metadata_modelo_{version}.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False, default=lambda o: str(o))

    return metadata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="directorio con eventos-features.jsonl / eventos-ground-truth.jsonl")
    ap.add_argument("--salida", required=True, help="directorio donde versionar el artefacto del modelo")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--version", default="v1", help="sufijo del artefacto (v1, v2...); nunca sobrescribe")
    a = ap.parse_args()
    meta = entrenar(a.dir, a.salida, a.seed, a.version)
    print(json.dumps(meta["comparacion"], indent=2, ensure_ascii=False, default=str))
    print("\nTop-10 importancia:")
    for f, v in meta["top10_importancia_features"].items():
        print(f"  {f}: {v:.4f}")


if __name__ == "__main__":
    main()
