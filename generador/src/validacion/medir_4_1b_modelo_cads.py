"""4.1b: que esperar de CADS con el modelo v3 (export portable) en una corrida, medido en local
sobre una replica offline (misma semilla y horizonte que la corrida). Sirve para fijar los
criterios ANTES de correr en Azure.

  - paridad del export portable con predict_proba del .joblib (si scikit-learn esta instalado);
  - metricas por umbral del bandit (0,3 / 0,5 / 0,7, margen de revision RS.MARGEN_REVISION) para el
    modelo y para la heuristica SIN contexto de Redis (cota: en vivo la heuristica usa 2a/2b);
  - conteos esperados por event_type (base de verificar_corrida.py --features / --ground-truth).
Una sola semilla: informativo, no se interpreta por tipologia (CLAUDE.md #6).

uso: python src/validacion/medir_4_1b_modelo_cads.py <replica_dir>
"""
import collections
import json
import os
import sys

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.abspath(os.path.join(AQUI, "..", ".."))
sys.path.insert(0, os.path.join(RAIZ, "ReposDoc", "Jobs"))
import modelo_riesgo as MR  # noqa: E402
import reglas_score as RS  # noqa: E402


def main(d):
    datos = open(os.path.join(RAIZ, "docs", "modelo_fase4", RS.MODELO_BLOB_NAME), "rb").read()
    m = MR.cargar(datos, RS.MODELO_SHA256)
    ev = [json.loads(l) for l in open(os.path.join(d, "eventos-features.jsonl"), encoding="utf-8")]
    gt = {x["event_id"]: x for x in (json.loads(l) for l in open(os.path.join(d, "eventos-ground-truth.jsonl"),
                                                                    encoding="utf-8"))}
    y = np.array([gt[e["event_id"]]["es_fraude_real"] for e in ev])
    X = MR.matriz(ev, m)
    p = MR.puntuar_matriz(X, m)
    print(f"replica {os.path.basename(d)}: {len(ev)} eventos, fraude real {int(y.sum())}; modelo {RS.MODELO_VERSION} "
          f"(sha256 {RS.MODELO_SHA256[:12]}...)")
    try:
        import joblib
        sk = joblib.load(os.path.join(RAIZ, "docs", "modelo_fase4", f"modelo_riesgo_{RS.MODELO_VERSION}.joblib"))["modelo"]
        print(f"  paridad con predict_proba: max dif {np.max(np.abs(p - sk.predict_proba(X)[:, 1])):.1e}")
    except ImportError:
        print("  (sin scikit-learn: paridad no medida aqui; pruebas_jobs.py la verifica con el fixture)")
    h = np.array([RS.calcular_score(RS.calcular_factores(e, {}, {})) for e in ev])
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score
        print(f"  AUC modelo {roc_auc_score(y, p):.3f} (PR-AUC {average_precision_score(y, p):.3f}); "
              f"heuristica sin Redis {roc_auc_score(y, h):.3f} (PR-AUC {average_precision_score(y, h):.3f})")
    except ImportError:
        pass
    print(f"  {'':24s} {'rec.bloq':>9s} {'rec.b+r':>8s} {'FPR bloq':>9s} {'FPR b+r':>8s} {'a revision':>11s}")
    for nombre, s in (("modelo", p), ("heuristica sin Redis", h)):
        for i, u in enumerate(RS.UMBRALES):
            b, r = s >= u, s >= u - RS.MARGEN_REVISION
            marca = "  <- sin informacion" if i == RS.BRAZO_SIN_INFORMACION else ""
            print(f"  {nombre:20s} {u:.1f} {100 * b[y].mean():8.1f}% {100 * r[y].mean():7.1f}% "
                  f"{100 * b[~y].mean():8.1f}% {100 * r[~y].mean():7.1f}% {100 * (r & ~b).mean():10.1f}%{marca}")
    print(f"  conteos esperados: features {len(ev)} {dict(sorted(collections.Counter(e['event_type'] for e in ev).items()))}; "
          f"ground truth {len(gt)}")


if __name__ == "__main__":
    main(sys.argv[1])
