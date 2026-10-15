"""4.1c: valida el TreeSHAP de ReposDoc/Jobs/modelo_riesgo.py (explicar_matriz) sobre el export
portable del modelo vigente.

  1. Eficiencia (todas las filas de la replica): valor_base + sum(phi) = logit(probabilidad).
  2. Shapley EXACTO por enumeracion, independiente de cualquier libreria: la funcion de valor de
     TreeSHAP "path-dependent" es aditiva por arbol, v_t(S) = recorrido donde las features de S
     siguen a x y las demas promedian los hijos por cobertura; en cada arbol solo cuentan sus
     propias features (<= 14), asi que se enumeran los 2^k subconjuntos. Se compara phi por columna.
  3. Opcional, si la libreria shap esta instalada: shap.TreeExplainer sobre el .joblib original.
  4. Escribe docs/modelo_fase4/shap_<version>_referencia.json (no sobrescribe): filas + phi exacto,
     para que ReposDoc/Jobs/pruebas_jobs.py verifique TreeSHAP sin enumerar.

uso: python src/validacion/validar_treeshap.py <replica_dir> [n_filas_exacto]
"""
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.abspath(os.path.join(AQUI, "..", ".."))
sys.path.insert(0, os.path.join(RAIZ, "ReposDoc", "Jobs"))
import modelo_riesgo as MR  # noqa: E402
import reglas_score as RS  # noqa: E402

DIR_MODELOS = os.path.join(RAIZ, "docs", "modelo_fase4")


def _v_arbol(a, x_t, m, en_s, j=0):
    if a["is_leaf"][j]:
        return a["value"][j]
    f = int(a["feature_idx"][j])
    izq, der = int(a["left"][j]), int(a["right"][j])
    if f in en_s:
        return _v_arbol(a, x_t, m, en_s, izq if MR._va_izquierda(a, j, x_t[f], m) else der)
    c = a["count"]
    return (c[izq] * _v_arbol(a, x_t, m, en_s, izq) + c[der] * _v_arbol(a, x_t, m, en_s, der)) / c[j]


def shapley_exacto(x_t, m):
    phi = np.zeros(len(x_t))
    for a in m["arboles"]:
        feats = sorted({int(a["feature_idx"][j]) for j in range(len(a["value"])) if not a["is_leaf"][j]})
        k = len(feats)
        v = np.array([_v_arbol(a, x_t, m, {feats[b] for b in range(k) if mask >> b & 1}) for mask in range(1 << k)])
        pesos = [math.factorial(s) * math.factorial(k - s - 1) / math.factorial(k) for s in range(k)]
        for b, f in enumerate(feats):
            total = 0.0
            for mask in range(1 << k):
                if not mask >> b & 1:
                    total += pesos[bin(mask).count("1")] * (v[mask | 1 << b] - v[mask])
            phi[f] += total
    return phi


def main(d, n_exacto=8):
    datos = open(os.path.join(DIR_MODELOS, RS.MODELO_BLOB_NAME), "rb").read()
    m = MR.cargar(datos, RS.MODELO_SHA256)
    ev = [json.loads(l) for l in open(os.path.join(d, "eventos-features.jsonl"), encoding="utf-8")]
    X = MR.matriz(ev, m)
    t0 = time.perf_counter()
    phi = MR.explicar_matriz(X, m)
    seg = time.perf_counter() - t0
    p = MR.puntuar_matriz(X, m)
    efi = np.max(np.abs(MR.valor_base(m) + phi.sum(axis=1) - np.log(p / (1 - p))))
    print(f"replica {os.path.basename(d)}: {len(ev)} filas; TreeSHAP {seg:.1f} s ({1000 * seg / len(ev):.1f} ms/fila)")
    print(f"1. eficiencia: max |base + sum(phi) - logit(p)| = {efi:.1e}  (valor base {MR.valor_base(m):.4f})")

    # filas para Shapley exacto: las de mayor score (las que se explican de verdad) + algunas al azar
    # + filas de estres (nulos, categoria no vista) del fixture de paridad
    rng = np.random.default_rng(0)
    idx = list(np.argsort(-p)[: n_exacto // 2]) + list(rng.choice(len(ev), n_exacto - n_exacto // 2, replace=False))
    fx = json.load(open(os.path.join(DIR_MODELOS, f"paridad_{RS.MODELO_VERSION}_portable.json"), encoding="utf-8"))
    X_fx = np.array([[np.nan if v is None else v for v in f] for f in fx["filas"][:4]], dtype=float)
    Xe = np.vstack([X[idx], X_fx])
    original = list(m["orden_cat"]) + list(m["orden_num"])
    t0 = time.perf_counter()
    peor = 0.0
    exactos = []
    phi_e = MR.explicar_matriz(Xe, m)
    for r in range(len(Xe)):
        ex_t = shapley_exacto(MR._transformar(Xe[r:r + 1], m)[0], m)
        ex = np.zeros(Xe.shape[1])
        ex[original] = ex_t
        exactos.append(ex)
        peor = max(peor, float(np.max(np.abs(ex - phi_e[r]))))
    print(f"2. Shapley exacto (enumeracion, {len(Xe)} filas incl. 4 de estres, {time.perf_counter() - t0:.0f} s): "
          f"max |TreeSHAP - exacto| = {peor:.1e}")

    try:
        import joblib
        import shap
        sk = joblib.load(os.path.join(DIR_MODELOS, f"modelo_riesgo_{RS.MODELO_VERSION}.joblib"))["modelo"]
        expl = shap.TreeExplainer(sk)
        sv = np.asarray(expl.shap_values(Xe))
        crudo = sk._raw_predict(Xe).ravel()
        base_sh = float(np.ravel(expl.expected_value)[0])
        print(f"3. libreria shap {shap.__version__}: max |shap - TreeSHAP propio| = {np.max(np.abs(sv - phi_e)):.1e}; "
              f"valor base shap {base_sh:.4f}")
        # quien tiene razon: las explicaciones deben sumar la salida REAL del modelo (eficiencia)
        print(f"   eficiencia contra la salida real del modelo: shap {np.max(np.abs(base_sh + sv.sum(1) - crudo)):.1e}"
              f" | propio {np.max(np.abs(MR.valor_base(m) + phi_e.sum(1) - crudo)):.1e}"
              "  (si shap no la cumple, no esta explicando este modelo: divisiones categoricas internas)")
    except ImportError:
        print("3. (libreria shap no instalada: se omite la comparacion con shap.TreeExplainer)")
    except Exception as e:  # p. ej. si shap no soporta divisiones categoricas del HistGradientBoosting
        print(f"3. libreria shap no aplicable a este modelo: {type(e).__name__}: {str(e)[:200]}")

    destino = os.path.join(DIR_MODELOS, f"shap_{RS.MODELO_VERSION}_referencia.json")
    if os.path.exists(destino):
        print(f"4. {destino} ya existe: no se sobrescribe")
    elif peor <= 1e-9:
        json.dump({"version": RS.MODELO_VERSION, "modelo_sha256": RS.MODELO_SHA256,
                   "filas": [[None if np.isnan(v) else float(v) for v in f] for f in Xe],
                   "phi_exacto": [list(map(float, e)) for e in exactos]},
                  open(destino, "w"), separators=(",", ":"))
        print(f"4. escrito {destino} ({len(Xe)} filas)")
    else:
        print("4. NO se escribe la referencia: TreeSHAP difiere del Shapley exacto")
    print(hashlib.sha256(datos).hexdigest()[:12])


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8)
