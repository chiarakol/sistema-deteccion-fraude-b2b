"""4.1b: exporta un modelo versionado de docs/modelo_fase4 (HistGradientBoosting de scikit-learn) a
un JSON que ReposDoc/Jobs/modelo_riesgo.py evalua con numpy, sin scikit-learn ni pickle en el
cluster (ver el docstring de modelo_riesgo.py: el .joblib se guardo con numpy 2 y el runtime del
cluster trae numpy 1.23).

NO reentrena ni cambia el modelo: copia sus arboles. Antes de escribir, compara el JSON contra
predict_proba del .joblib sobre los datasets dados (deben cubrir varias semillas) y se niega a
escribir si alguna probabilidad difiere en mas de TOLERANCIA. Tampoco sobrescribe un archivo
existente (mismo criterio que entrenar_modelo.py --version).

uso:
  python src/validacion/exportar_modelo_portable.py v3 <dataset_dir> [<dataset_dir> ...]
  python src/validacion/exportar_modelo_portable.py fixture v3 <dataset_dir>
      -> docs/modelo_fase4/paridad_v3_portable.json: filas de referencia (con nulos, categorias no
         vistas y valores extremos) + su predict_proba, para que ReposDoc/Jobs/pruebas_jobs.py
         verifique la paridad SIN scikit-learn
"""
import hashlib
import json
import os
import sys

import joblib
import numpy as np
import sklearn

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.abspath(os.path.join(AQUI, "..", ".."))
sys.path.insert(0, os.path.join(RAIZ, "ReposDoc", "Jobs"))
import modelo_riesgo as MR  # noqa: E402

DIR_MODELOS = os.path.join(RAIZ, "docs", "modelo_fase4")
TOLERANCIA = 1e-12


def exportar(version: str) -> dict:
    art = joblib.load(os.path.join(DIR_MODELOS, f"modelo_riesgo_{version}.joblib"))
    m = art["modelo"]
    if m.n_trees_per_iteration_ != 1:
        raise SystemExit("solo clasificacion binaria (un arbol por iteracion)")
    ct = m._preprocessor
    cols_ct = {nombre: idx for nombre, _, idx in ct.transformers_}
    orden_cat = [int(i) for i in np.flatnonzero(cols_ct["encoder"])]
    orden_num = [int(i) for i in np.flatnonzero(cols_ct["numerical"])]
    if ct.output_indices_["encoder"].start != 0 or len(orden_cat) + len(orden_num) != len(art["columnas"]):
        raise SystemExit("el preprocesador interno no tiene la forma esperada (categoricas primero)")
    enc = ct.named_transformers_["encoder"]
    known, f_idx_map = m._bin_mapper.make_known_categories_bitsets()
    arboles = []
    for (pred,) in m._predictors:
        n = pred.nodes
        arboles.append({
            "value": n["value"].tolist(), "num_threshold": n["num_threshold"].tolist(),
            "feature_idx": n["feature_idx"].tolist(), "left": n["left"].tolist(), "right": n["right"].tolist(),
            "missing_go_to_left": n["missing_go_to_left"].astype(bool).tolist(),
            "is_leaf": n["is_leaf"].astype(bool).tolist(), "is_categorical": n["is_categorical"].astype(bool).tolist(),
            "bitset_idx": n["bitset_idx"].tolist(), "count": n["count"].tolist(),
            "raw_left_cat_bitsets": pred.raw_left_cat_bitsets.tolist(),
        })
    sha_joblib = hashlib.sha256(open(os.path.join(DIR_MODELOS, f"modelo_riesgo_{version}.joblib"), "rb").read()).hexdigest()
    return {
        "formato": MR.FORMATO, "version": version, "origen": f"modelo_riesgo_{version}.joblib",
        "origen_sha256": sha_joblib, "sklearn_origen": sklearn.__version__,
        "columnas": art["columnas"], "cat_mask": [bool(x) for x in art["cat_mask"]],
        "codigos_categoricos": art["codigos_categoricos"],
        "orden_cat": orden_cat, "orden_num": orden_num,
        "categorias_ordinales": [[float(v) for v in c] for c in enc.categories_],
        "known_cat_bitsets": known.tolist(), "f_idx_map": f_idx_map.tolist(),
        "baseline": float(np.ravel(m._baseline_prediction)[0]),
        "arboles": arboles,
    }, m


def fixture(version: str, d: str, n: int = 400):
    destino = os.path.join(DIR_MODELOS, f"paridad_{version}_portable.json")
    if os.path.exists(destino):
        raise SystemExit(f"{destino} ya existe: no se sobrescribe")
    datos = open(os.path.join(DIR_MODELOS, f"modelo_riesgo_{version}_portable.json"), "rb").read()
    m_port = MR.cargar(datos, hashlib.sha256(datos).hexdigest())
    m = joblib.load(os.path.join(DIR_MODELOS, f"modelo_riesgo_{version}.joblib"))["modelo"]
    eventos = [json.loads(l) for l in open(os.path.join(d, "eventos-features.jsonl"), encoding="utf-8")]
    rng = np.random.default_rng(0)
    X = MR.matriz([eventos[i] for i in rng.choice(len(eventos), n, replace=False)], m_port)
    cat = np.array(m_port["cat_mask"])
    X[rng.random(X.shape) < 0.3] = np.nan
    X[:, cat] = np.where(rng.random((n, cat.sum())) < 0.1, rng.integers(7, 300, (n, cat.sum())), X[:, cat])
    X[:, ~cat] *= np.where(rng.random((n, (~cat).sum())) < 0.1,
                           rng.choice([-1e9, 1e9, -1.0], (n, (~cat).sum())), 1.0)
    p = m.predict_proba(X)[:, 1]
    filas = [[None if np.isnan(v) else float(v) for v in fila] for fila in X]
    json.dump({"version": version, "filas": filas, "p_sklearn": p.tolist()}, open(destino, "w"), separators=(",", ":"))
    print(f"escrito {destino}: {n} filas; max dif portable {np.max(np.abs(MR.puntuar_matriz(X, m_port) - p)):.2e}")


def main():
    if sys.argv[1] == "fixture":
        return fixture(sys.argv[2], sys.argv[3])
    version, dirs = sys.argv[1], sys.argv[2:]
    if not dirs:
        raise SystemExit("hace falta al menos un dataset para la prueba de paridad")
    destino = os.path.join(DIR_MODELOS, f"modelo_riesgo_{version}_portable.json")
    if os.path.exists(destino):
        raise SystemExit(f"{destino} ya existe: no se sobrescribe")
    portable, m = exportar(version)
    datos = json.dumps(portable, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sha = hashlib.sha256(datos).hexdigest()
    cargado = MR.cargar(datos, sha)
    peor = 0.0
    for d in dirs:
        eventos = [json.loads(l) for l in open(os.path.join(d, "eventos-features.jsonl"), encoding="utf-8")]
        X = MR.matriz(eventos, cargado)
        p_portable = MR.puntuar_matriz(X, cargado)
        p_sklearn = m.predict_proba(X)[:, 1]
        dif = float(np.max(np.abs(p_portable - p_sklearn)))
        peor = max(peor, dif)
        print(f"  {d}: {len(eventos)} eventos, max |portable - predict_proba| = {dif:.2e}")
    if peor > TOLERANCIA:
        raise SystemExit(f"NO se exporta: diferencia {peor:.2e} > {TOLERANCIA}")
    open(destino, "wb").write(datos)
    print(f"escrito {destino} ({len(datos)} bytes)\nsha256 {sha}")


if __name__ == "__main__":
    main()
