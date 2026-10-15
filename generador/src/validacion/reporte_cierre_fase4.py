"""Puerta de salida de la Fase 4 (docs/roadmap_correccion.md): recall por tipologia del modelo
real contra la heuristica de pesos fijos (reglas_score.py), MULTI-SEMILLA.

Por que multi-semilla y no una sola corrida: al validar 3.2(a) se midio que, con el mismo
codigo, el recall por tipologia varia enormemente entre semillas (proveedor_fantasma entre 0,12
y 0,87 -- docs/validacion_fase4/multiseed_3.2a.json). Con ~30 instancias por tipologia en test,
agrupadas en pocas campanas, una sola semilla no sostiene una comparacion por tipologia. Aqui
cada semilla genera su propio dataset; modelo y heuristica se evaluan sobre el MISMO test de
esa semilla, y la comparacion se hace por diferencias PAREADAS por semilla (Wilcoxon de rangos
con signo), no comparando medias de dos grupos independientes.

La semilla del modelo (HistGradientBoosting) queda fija: la variacion medida es la del mundo
simulado, no la del entrenamiento.

Uso:
    python -m src.validacion.reporte_cierre_fase4 --trabajo <dir_temporal> \\
        --salida docs/validacion_fase4/reporte_cierre_fase4.json [--seeds 1,2,...,42] [--dias 182]
"""
import argparse
import datetime as dt
import json
import os
import shutil
import statistics as st
import subprocess
import sys

from scipy.stats import wilcoxon

from src.validacion.entrenar_modelo import _git_commit, comparar

SEEDS_DEFECTO = "1,2,3,4,5,6,7,8,9,42"
SEED_MODELO = 42


def _generar(seed: int, dias: float, directorio: str):
    if os.path.exists(os.path.join(directorio, "eventos-features.jsonl")):
        return
    raiz = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    r = subprocess.run([sys.executable, "-m", "src.main", "--offline", "--dias", str(dias), "--seed", str(seed),
                        "--salida", directorio], cwd=raiz, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"fallo la generacion de seed {seed}:\n{r.stderr[-2000:]}")


def _resumen(v):
    return {"media": round(st.mean(v), 4), "min": round(min(v), 4), "max": round(max(v), 4),
            "desv": round(st.stdev(v), 4) if len(v) > 1 else 0.0}


def _pareado(m, h):
    dif = [a - b for a, b in zip(m, h)]
    gana = sum(1 for d in dif if d > 1e-9)
    pierde = sum(1 for d in dif if d < -1e-9)
    p = None
    if any(abs(d) > 1e-9 for d in dif):
        p = float(wilcoxon(m, h, zero_method="wilcox").pvalue)
    return {"dif_media": round(st.mean(dif), 4), "modelo_gana": gana, "empates": len(dif) - gana - pierde,
            "modelo_pierde": pierde, "wilcoxon_p": None if p is None else round(p, 4)}


def reporte(seeds, dias, trabajo, conservar=False) -> dict:
    por_seed = {}
    for seed in seeds:
        d = os.path.join(trabajo, f"seed_{seed}")
        _generar(seed, dias, d)
        with open(os.path.join(d, "manifest.json"), encoding="utf-8") as f:
            huella = json.load(f).get("huella_config")
        meta = comparar(d, seed=SEED_MODELO, importancia="ninguna")["metadata"]
        por_seed[seed] = {"huella_config": huella, "n_test": meta["n_test"], "comparacion": meta["comparacion"]}
        if not conservar:
            shutil.rmtree(d, ignore_errors=True)
        c = meta["comparacion"]
        print(f"seed {seed}: AUC modelo {c['modelo']['auc_temporal']:.3f} / heuristica "
              f"{c['heuristica_actual']['auc_temporal']:.3f}", flush=True)

    S = [por_seed[s]["comparacion"] for s in seeds]
    agregado = {}
    for met in ("auc_temporal", "pr_auc_temporal"):
        m = [c["modelo"][met] for c in S]
        h = [c["heuristica_actual"][met] for c in S]
        agregado[met] = {"modelo": _resumen(m), "heuristica": _resumen(h), "pareado": _pareado(m, h)}

    tipologias = sorted({t for c in S for t in c["modelo"]["recall_por_tipologia_fpr01"]})
    por_tip = {}
    for fpr in ("fpr01", "fpr05"):
        clave = f"recall_por_tipologia_{fpr}"
        por_tip[fpr] = {}
        for t in tipologias:
            filas = [c for c in S if t in c["modelo"][clave]]
            m = [c["modelo"][clave][t]["recall"] for c in filas]
            h = [c["heuristica_actual"][clave][t]["recall"] for c in filas]
            n = [c["modelo"][clave][t]["n_test"] for c in filas]
            por_tip[fpr][t] = {"n_seeds": len(filas), "n_test": _resumen(n), "modelo": _resumen(m),
                               "heuristica": _resumen(h), "pareado": _pareado(m, h)}

    return {
        "generado_en": dt.datetime.now(dt.timezone.utc).isoformat(),
        "commit_git": _git_commit(),
        "seeds": seeds, "dias": dias, "seed_modelo": SEED_MODELO,
        "nota_estadistica": ("Wilcoxon pareado por semilla, sin correccion por comparaciones multiples "
                             "(8 tipologias x 2 FPR + 2 metricas globales = 18 pruebas; Bonferroni al 5% "
                             "exige p < 0,0028). Con 10 semillas el p minimo alcanzable es ~0,002."),
        "limitaciones_heredadas": ("La heuristica se evalua con features_2a vacio y features_2b aproximado "
                                   "(sin Redis offline): subestima su score real de produccion -- ver "
                                   "entrenar_modelo.py."),
        "agregado": agregado,
        "recall_por_tipologia": por_tip,
        "por_seed": por_seed,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trabajo", required=True, help="directorio temporal para los datasets por semilla")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--seeds", default=SEEDS_DEFECTO)
    ap.add_argument("--dias", type=float, default=182)
    ap.add_argument("--conservar", action="store_true", help="no borrar los datasets generados")
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    r = reporte(seeds, a.dias, a.trabajo, a.conservar)
    os.makedirs(os.path.dirname(os.path.abspath(a.salida)), exist_ok=True)
    with open(a.salida, "w", encoding="utf-8") as f:
        json.dump(r, f, indent=2, ensure_ascii=False, default=str)
    print(json.dumps({"agregado": r["agregado"]}, indent=1))
    for t, v in r["recall_por_tipologia"]["fpr01"].items():
        print(f"{t:28s} modelo {v['modelo']['media']:.3f} [{v['modelo']['min']:.2f}-{v['modelo']['max']:.2f}]  "
              f"heur {v['heuristica']['media']:.3f}  gana/emp/pierde {v['pareado']['modelo_gana']}/"
              f"{v['pareado']['empates']}/{v['pareado']['modelo_pierde']}  p={v['pareado']['wilcoxon_p']}")


if __name__ == "__main__":
    main()
