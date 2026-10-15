"""
modelo_riesgo.py -- NUEVO (4.1b). Score de riesgo de CADS con el modelo entrenado en 4.1a
(docs/modelo_fase4/modelo_riesgo_v3.joblib), evaluado SIN scikit-learn.

Por que no se carga el .joblib en el cluster: se guardo con scikit-learn 1.7.2 / numpy 2.3 y el
runtime del cluster (DBR 14.3) trae numpy 1.23; un pickle de numpy 2 no se abre con numpy 1.x, y
subir numpy en el cluster rompe pandas/pyspark del runtime. En vez de tocar las librerias del
cluster, src/validacion/exportar_modelo_portable.py vuelca los arboles del MISMO modelo a JSON
(umbrales, hojas, bitsets de categorias, codificacion) y este modulo los recorre con numpy. La
equivalencia con predict_proba se prueba exacta en local antes de exportar (el exportador se niega
a escribir si difiere) y pruebas_jobs.py la vuelve a verificar contra el JSON versionado.

Entrada: el evento de eventos-features como dict anidado (el mismo que ve CADS); solo campos de
features (nunca etiqueta: pruebas_jobs.py cruza las columnas contra CAMPOS_PROHIBIDOS_EN_FEATURES).
El modelo NO usa el contexto 2a/2b de Redis: se entreno sin el (declarado en 4.1b).
Python puro + numpy: se prueba sin Spark.
"""
import hashlib
import json

from typing import Any, Dict, List

import numpy as np

FORMATO = "hgb-portable-1"


def cargar(datos: bytes, sha256_esperado: str) -> Dict[str, Any]:
    """Valida la huella del artefacto y lo deja listo para puntuar. Falla fuerte si no coincide:
    CADS nunca decide con un modelo distinto del versionado (reglas_score.MODELO_SHA256)."""
    sha = hashlib.sha256(datos).hexdigest()
    if sha != sha256_esperado:
        raise RuntimeError(f"modelo de riesgo con huella {sha}, se esperaba {sha256_esperado}")
    m = json.loads(datos.decode("utf-8"))
    if m.get("formato") != FORMATO:
        raise RuntimeError(f"formato de modelo {m.get('formato')!r}, se esperaba {FORMATO!r}")
    for a in m["arboles"]:
        a["value"] = np.asarray(a["value"], dtype=np.float64)
        a["num_threshold"] = np.asarray(a["num_threshold"], dtype=np.float64)
        a["count"] = np.asarray(a["count"], dtype=np.float64)   # cobertura para TreeSHAP (4.1c)
        for k in ("feature_idx", "left", "right", "bitset_idx"):
            a[k] = np.asarray(a[k], dtype=np.int64)
        for k in ("missing_go_to_left", "is_leaf", "is_categorical"):
            a[k] = np.asarray(a[k], dtype=bool)
        a["raw_left_cat_bitsets"] = np.asarray(a["raw_left_cat_bitsets"], dtype=np.uint32).reshape(-1, 8)
    m["known_cat_bitsets"] = np.asarray(m["known_cat_bitsets"], dtype=np.uint32).reshape(-1, 8)
    m["f_idx_map"] = np.asarray(m["f_idx_map"], dtype=np.int64)
    m["_categorias_ordinales"] = [{float(v): float(i) for i, v in enumerate(c)} for c in m["categorias_ordinales"]]
    return m


def _valor(e: Dict[str, Any], ruta: str) -> Any:
    for parte in ruta.split("."):
        e = e.get(parte) if isinstance(e, dict) else None
    return e


def matriz(eventos: List[Dict[str, Any]], m: Dict[str, Any]) -> np.ndarray:
    """Columnas del modelo con la codificacion de ENTRENAMIENTO (entrenar_modelo._codificar):
    categoria no vista o ausente -> NaN; numericas y booleanas -> float."""
    X = np.full((len(eventos), len(m["columnas"])), np.nan)
    for j, (c, es_cat) in enumerate(zip(m["columnas"], m["cat_mask"])):
        codigo = m["codigos_categoricos"].get(c, {})
        for i, e in enumerate(eventos):
            v = _valor(e, c)
            if v is None:
                continue
            X[i, j] = codigo.get(v, np.nan) if es_cat else float(v)
    return X


def _transformar(X: np.ndarray, m: Dict[str, Any]) -> np.ndarray:
    """Replica el preprocesador interno del HistGradientBoosting (ColumnTransformer): categoricas
    primero, re-codificadas a su ordinal; numericas despues, sin cambios."""
    partes = []
    for k, j in enumerate(m["orden_cat"]):
        mapa = m["_categorias_ordinales"][k]
        col = X[:, j]
        partes.append(np.array([mapa.get(v, np.nan) if not np.isnan(v) else np.nan for v in col]))
    for j in m["orden_num"]:
        partes.append(X[:, j])
    return np.column_stack(partes) if partes else X


def _bit(bitsets: np.ndarray, filas: np.ndarray, valores: np.ndarray) -> np.ndarray:
    palabra = bitsets[filas, valores >> 5]
    return ((palabra >> (valores & 31).astype(np.uint32)) & 1).astype(bool)


def puntuar_matriz(X: np.ndarray, m: Dict[str, Any]) -> np.ndarray:
    """Probabilidad de fraude (= predict_proba[:, 1] del modelo original)."""
    Xt = _transformar(X, m)
    n = Xt.shape[0]
    filas = np.arange(n)
    raw = np.full(n, m["baseline"], dtype=np.float64)
    known, f_idx_map = m["known_cat_bitsets"], m["f_idx_map"]
    for a in m["arboles"]:
        nodo = np.zeros(n, dtype=np.int64)
        hay_cat = a["raw_left_cat_bitsets"].shape[0] > 0
        for _ in range(len(a["value"])):
            hoja = a["is_leaf"][nodo]
            if hoja.all():
                break
            f = a["feature_idx"][nodo]
            x = Xt[filas, f]
            nan = np.isnan(x)
            mgl = a["missing_go_to_left"][nodo]
            izq = np.where(nan, mgl, x <= a["num_threshold"][nodo])
            if hay_cat:
                cat = a["is_categorical"][nodo] & ~nan
                if cat.any():
                    xi = np.where(cat & (x >= 0), x, 0).astype(np.int64)
                    en_izq = _bit(a["raw_left_cat_bitsets"], a["bitset_idx"][nodo], xi)
                    conocida = _bit(known, f_idx_map[f], xi)
                    izq_cat = np.where(x < 0, mgl, np.where(en_izq, True, np.where(conocida, False, mgl)))
                    izq = np.where(cat, izq_cat, izq)
            siguiente = np.where(izq, a["left"][nodo], a["right"][nodo])
            nodo = np.where(hoja, nodo, siguiente)
        raw += a["value"][nodo]
    return 1.0 / (1.0 + np.exp(-raw))


def puntuar(eventos: List[Dict[str, Any]], m: Dict[str, Any]) -> np.ndarray:
    """Un llamado por lote de CADS (vectorizado; no por evento)."""
    if not eventos:
        return np.zeros(0)
    return puntuar_matriz(matriz(eventos, m), m)


# ----------------------------------------------------------------------
# 4.1c: SHAP del modelo (TreeSHAP "path-dependent", Lundberg et al. 2018, algoritmo 2) sobre los
# mismos arboles del export portable: sin la libreria shap ni scikit-learn en el cluster. Valores
# en LOG-ODDS (la salida cruda del modelo): valor_base + sum(phi) = logit(probabilidad). La
# cobertura de cada nodo es su conteo de muestras de entrenamiento ("count" del export). Validado
# en local contra Shapley exacto por enumeracion de subconjuntos (src/validacion/validar_treeshap.py).
# ----------------------------------------------------------------------
def _va_izquierda(a: Dict[str, Any], j: int, x: float, m: Dict[str, Any]) -> bool:
    """La misma regla de decision que puntuar_matriz, para un nodo y un valor."""
    if np.isnan(x):
        return bool(a["missing_go_to_left"][j])
    if a["is_categorical"][j]:
        if x < 0:
            return bool(a["missing_go_to_left"][j])
        xi = int(x)
        bits = a["raw_left_cat_bitsets"][a["bitset_idx"][j]]
        if (int(bits[xi >> 5]) >> (xi & 31)) & 1:
            return True
        conocidas = m["known_cat_bitsets"][m["f_idx_map"][a["feature_idx"][j]]]
        if (int(conocidas[xi >> 5]) >> (xi & 31)) & 1:
            return False
        return bool(a["missing_go_to_left"][j])
    return bool(x <= a["num_threshold"][j])


def _extender(d, z, o, w, pz, po, pi):
    n = len(d)
    d.append(pi)
    z.append(pz)
    o.append(po)
    w.append(1.0 if n == 0 else 0.0)
    for i in range(n - 1, -1, -1):
        w[i + 1] += po * w[i] * (i + 1) / (n + 1)
        w[i] = pz * w[i] * (n - i) / (n + 1)


def _desenrollar(d, z, o, w, i):
    n = len(d) - 1
    sig = w[n]
    oi, zi = o[i], z[i]
    for j in range(n - 1, -1, -1):
        if oi != 0:
            t = w[j]
            w[j] = sig * (n + 1) / ((j + 1) * oi)
            sig = t - w[j] * zi * (n - j) / (n + 1)
        else:
            w[j] = (w[j] * (n + 1)) / (zi * (n - j))
    for j in range(i, n):
        d[j], z[j], o[j] = d[j + 1], z[j + 1], o[j + 1]
    d.pop()
    z.pop()
    o.pop()
    w.pop()


def _suma_desenrollada(z, o, w, i):
    n = len(w) - 1
    oi, zi = o[i], z[i]
    sig = w[n]
    total = 0.0
    for j in range(n - 1, -1, -1):
        if oi != 0:
            t = sig * (n + 1) / ((j + 1) * oi)
            total += t
            sig = w[j] - t * zi * (n - j) / (n + 1)
        else:
            total += (w[j] / zi) / ((n - j) / (n + 1))
    return total


def _treeshap_arbol(a, x_t, m, phi):
    cuenta = a["count"]

    def recorrer(j, d, z, o, w, pz, po, pi):
        d, z, o, w = list(d), list(z), list(o), list(w)
        _extender(d, z, o, w, pz, po, pi)
        if a["is_leaf"][j]:
            v = a["value"][j]
            for i in range(1, len(d)):
                phi[d[i]] += _suma_desenrollada(z, o, w, i) * (o[i] - z[i]) * v
            return
        f = int(a["feature_idx"][j])
        izq, der = int(a["left"][j]), int(a["right"][j])
        caliente, fria = (izq, der) if _va_izquierda(a, j, x_t[f], m) else (der, izq)
        iz = io = 1.0
        k = next((k for k in range(1, len(d)) if d[k] == f), None)
        if k is not None:
            iz, io = z[k], o[k]
            _desenrollar(d, z, o, w, k)
        recorrer(caliente, d, z, o, w, iz * cuenta[caliente] / cuenta[j], io, f)
        recorrer(fria, d, z, o, w, iz * cuenta[fria] / cuenta[j], 0.0, f)

    recorrer(0, [], [], [], [], 1.0, 1.0, -1)


def _valor_esperado_arbol(a) -> float:
    hojas = a["is_leaf"]
    return float(np.sum(a["value"][hojas] * a["count"][hojas]) / a["count"][0])


def valor_base(m: Dict[str, Any]) -> float:
    """E[salida cruda] bajo las coberturas de entrenamiento: baseline + valor esperado de cada arbol."""
    if "_valor_base" not in m:
        m["_valor_base"] = m["baseline"] + sum(_valor_esperado_arbol(a) for a in m["arboles"])
    return m["_valor_base"]


def explicar_matriz(X: np.ndarray, m: Dict[str, Any]) -> np.ndarray:
    """SHAP (log-odds) por fila y por columna ORIGINAL del modelo (orden de m["columnas"])."""
    Xt = _transformar(X, m)
    original = list(m["orden_cat"]) + list(m["orden_num"])   # indice transformado -> columna original
    out = np.zeros((X.shape[0], X.shape[1]))
    for r in range(X.shape[0]):
        phi_t = np.zeros(Xt.shape[1])
        for a in m["arboles"]:
            _treeshap_arbol(a, Xt[r], m, phi_t)
        out[r, original] = phi_t
    return out
