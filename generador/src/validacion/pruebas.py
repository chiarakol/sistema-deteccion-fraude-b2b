"""Protocolo de validacion del generador (seccion 8 del documento de especificacion).

Pruebas automatizadas:
  P1 Oraculo univariante        ninguna variable con AUC > 0.95 ni nivel con pureza 100 %
  P2 Atajo por bloques nulos    un modelo solo con indicadores de nulidad no debe separar clases
  P3 Ablacion por familias      ninguna familia sola sostiene el desempeno del modelo completo
  P4 Particion temporal         sin fuga: entrena con lo etiquetado a la fecha de corte
  P8 Ruido de etiquetas         degradacion gradual y medida
  P9 Reproducibilidad           misma semilla => mismo dataset (hash)
  P11 Circularidad (Fase 4.3)   ninguna regla constructiva conocida sigue siendo casi
                                determinista de su propia tipologia; ninguna feature numerica
                                es reconstruible desde (monto, categoria) solos
  +  Integridad de saldos y reporte de realismo distribucional (P6, informativo)

P5 sensibilidad: automatizada pero fuera de la rutina (flag --sensibilidad, rejilla de corridas).
No automatizada (requiere datos reales, que no existen): P7 transferencia.

Uso:
    python -m src.validacion.pruebas --dir output/offline_s42 [--repro]
Requiere: pandas, numpy, scikit-learn (requirements-validacion.txt).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

FAMILIAS = {
    "basicas": ["monto", "event_type", "moneda", "categoria", "canal", "metodo_pago"],
    "relacion_historica": ["relacion_historica."],
    "documento": ["documento."],
    "grafo": ["grafo."],
    "dispositivo": ["dispositivo."],
    "comportamiento": ["comportamiento."],
    "proveedor": ["proveedor."],
    "contexto_temporal": ["contexto_temporal."],
    "geo": ["geo."],
    "saldo": ["saldo."],
}
IDS_Y_TEXTO = {"event_id", "schema_version", "comprador_id", "proveedor_id", "cuenta_origen_id",
               "cuenta_destino_id", "timestamp", "relacion_historica.fecha_primera_transaccion",
               "documento.numero_orden_compra", "documento.numero_factura"}
CATEGORICAS = {"event_type", "moneda", "categoria", "canal", "metodo_pago", "dispositivo.tipo_dispositivo",
               "dispositivo.red_conexion", "geo.pais_comprador", "geo.pais_proveedor", "geo.pais_cuenta_destino"}


def cargar(directorio: str) -> pd.DataFrame:
    with open(os.path.join(directorio, "eventos-features.jsonl"), encoding="utf-8") as f:
        feats = pd.json_normalize([json.loads(l) for l in f])
    with open(os.path.join(directorio, "eventos-ground-truth.jsonl"), encoding="utf-8") as f:
        gt = pd.DataFrame([json.loads(l) for l in f])
    df = feats.merge(gt, on="event_id", how="left", validate="one_to_one", suffixes=("", "_gt"))
    df["t_evento"] = pd.to_datetime(df["timestamp"])
    df["t_etiqueta"] = pd.to_datetime(df["timestamp_etiqueta"])
    return df.sort_values("t_evento").reset_index(drop=True)


def columnas_modelo(df: pd.DataFrame) -> List[str]:
    gt_cols = {"schema_version_gt", "timestamp_evento", "timestamp_etiqueta", "es_fraude_real",
               "es_fraude_etiquetado", "tipologia", "variante", "campana_id", "fase_campana",
               "t_evento", "t_etiqueta"}
    return [c for c in df.columns if c not in IDS_Y_TEXTO and c not in gt_cols]


def matriz(df: pd.DataFrame, cols: List[str]):
    X = pd.DataFrame(index=df.index)
    cat_mask = []
    for c in cols:
        if c in CATEGORICAS:
            X[c] = df[c].astype("category").cat.codes.astype(float)
            X.loc[df[c].isna(), c] = np.nan
            cat_mask.append(True)
        else:
            X[c] = pd.to_numeric(df[c].astype(float), errors="coerce")
            cat_mask.append(False)
    return X, cat_mask


def _auc(y, s) -> float:
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else float("nan")


def _gbm(X, y, cat_mask, seed=0):
    m = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=15,
                                       categorical_features=cat_mask if any(cat_mask) else None,
                                       class_weight="balanced", random_state=seed)
    return m.fit(X, y)


def _evaluar(df_tr, df_te, cols, y_tr, y_te) -> Dict[str, float]:
    Xtr, cm = matriz(df_tr, cols)
    Xte, _ = matriz(df_te, cols)
    if y_tr.sum() < 5 or y_te.sum() < 3:
        return {"auc": float("nan"), "pr_auc": float("nan")}
    m = _gbm(Xtr, y_tr, cm)
    p = m.predict_proba(Xte)[:, 1]
    return {"auc": _auc(y_te, p), "pr_auc": average_precision_score(y_te, p)}


# ----------------------------------------------------------------------
def p1_oraculo(df: pd.DataFrame) -> Dict:
    y = df["es_fraude_real"].astype(int).values
    cols = columnas_modelo(df)
    res, marcadas = [], []
    half = len(df) // 2
    for c in cols:
        if c in CATEGORICAS:
            # codificacion por frecuencia de fraude calculada en la mitad A y evaluada en B
            a, b = df.iloc[:half], df.iloc[half:]
            tasa = a.groupby(c, dropna=False)["es_fraude_real"].mean()
            s = b[c].map(tasa).fillna(tasa.mean())
            auc = _auc(b["es_fraude_real"].astype(int).values, s.values)
        else:
            s = pd.to_numeric(df[c].astype(float), errors="coerce").fillna(-1e9)
            auc = _auc(y, s.values)
        auc = max(auc, 1 - auc) if auc == auc else float("nan")
        res.append((c, auc))
        if auc > 0.95:
            marcadas.append((c, auc))
    puros = []
    for c in cols:
        if c in CATEGORICAS or df[c].dtype == bool or df[c].dropna().nunique() <= 12:
            g = df.groupby(c, dropna=False)["es_fraude_real"].agg(["sum", "count"])
            for nivel, r in g.iterrows():
                if r["count"] >= 30 and r["sum"] == r["count"]:
                    puros.append((c, str(nivel), int(r["count"])))
    res.sort(key=lambda x: -(x[1] if x[1] == x[1] else 0))
    return {"top": res[:12], "marcadas_auc_mayor_095": marcadas, "niveles_puros": puros,
            "pasa": not marcadas and not puros}


def p2_nulos(df: pd.DataFrame) -> Dict:
    """Atajo por bloques nulos. En v2 TODOS los eventos comparten un unico esquema, asi que la
    nulidad ya no depende de la fuente sino del negocio (relacion nueva => historial nulo; sin OC
    => campos de OC nulos; etc.). El criterio es que los indicadores de nulidad NO aporten
    informacion que no este ya en campos observados: AUC(solo nulidad) <= AUC(campos observados
    equivalentes) + 0.03. Se informa ademas el AUC crudo."""
    cols = [c for c in columnas_modelo(df) if df[c].isna().any()]
    ind = df[cols].isna().astype(int)
    obs = pd.DataFrame({
        "relacion_nueva": (df["relacion_historica.num_transacciones_previas"] == 0).astype(int),
        "tiene_oc": df["documento.tiene_oc_asociada"].astype(int),
        "en_ciclo": df["grafo.forma_parte_de_ciclo"].astype(int),
        "cambio_cuenta_reciente": df["proveedor.dias_desde_cambio_cuenta_destino"].notna().astype(int),
        "tipo_compra": (df["event_type"] == "compra").astype(int),
        "tipo_pago": (df["event_type"] == "pago").astype(int),
    })
    out = {}
    for nombre, mask in (("todos_los_eventos", np.ones(len(df), bool)),
                         ("solo_compras", (df["event_type"] == "compra").values)):
        d = df[mask]
        corte = int(len(d) * 0.6)
        ytr = d["es_fraude_real"].astype(int).values[:corte]
        yte = d["es_fraude_real"].astype(int).values[corte:]
        if ytr.sum() < 5 or yte.sum() < 3:
            out[nombre] = {"auc_solo_nulidad": float("nan"), "auc_campos_observados_equivalentes": float("nan")}
            continue
        r = {}
        for etiqueta, M in (("auc_solo_nulidad", ind[mask]), ("auc_campos_observados_equivalentes", obs[mask])):
            m = _gbm(M.iloc[:corte], ytr, [False] * M.shape[1])
            r[etiqueta] = _auc(yte, m.predict_proba(M.iloc[corte:])[:, 1])
        out[nombre] = r
    sc = out["solo_compras"]
    nan = sc["auc_solo_nulidad"] != sc["auc_solo_nulidad"]
    out["pasa"] = bool(nan or sc["auc_solo_nulidad"] <= sc["auc_campos_observados_equivalentes"] + 0.03)
    out["nota"] = ("Criterio ajustado respecto al documento (AUC cercano a 0.5): sin 'event_source' la nulidad es "
                   "semantica del negocio y ya esta determinada por campos observados; lo que se exige es que no "
                   "aporte informacion adicional.")
    return out


def _split_temporal(df, frac=0.6):
    corte = df["t_evento"].iloc[int(len(df) * frac)]
    tr = df[(df["t_evento"] < corte) & (df["t_etiqueta"] <= corte)]
    te = df[df["t_evento"] >= corte]
    return tr, te, corte


def p3_ablacion(df: pd.DataFrame) -> Dict:
    tr, te, _ = _split_temporal(df)
    cols = columnas_modelo(df)
    y_tr = tr["es_fraude_etiquetado"].astype(int).values
    y_te = te["es_fraude_real"].astype(int).values
    completo = _evaluar(tr, te, cols, y_tr, y_te)
    sola, sin = {}, {}
    for fam, prefijos in FAMILIAS.items():
        fcols = [c for c in cols if any(c == p or c.startswith(p) for p in prefijos)]
        resto = [c for c in cols if c not in fcols]
        sola[fam] = _evaluar(tr, te, fcols, y_tr, y_te)["auc"] if fcols else float("nan")
        sin[fam] = _evaluar(tr, te, resto, y_tr, y_te)["auc"]
    dep = [f for f, a in sola.items() if a == a and completo["auc"] == completo["auc"] and a >= 0.95 * completo["auc"]]
    return {"completo": completo, "familia_sola_auc": sola, "sin_familia_auc": sin,
            "familias_que_sostienen_el_modelo": dep, "pasa": len(dep) == 0}


def p4_temporal(df: pd.DataFrame) -> Dict:
    cols = columnas_modelo(df)
    tr, te, corte = _split_temporal(df)
    temporal = _evaluar(tr, te, cols, tr["es_fraude_etiquetado"].astype(int).values,
                        te["es_fraude_real"].astype(int).values)
    rng = np.random.RandomState(0)
    idx = rng.permutation(len(df))
    k = int(len(df) * 0.6)
    a, b = df.iloc[idx[:k]], df.iloc[idx[k:]]
    aleatoria = _evaluar(a, b, cols, a["es_fraude_etiquetado"].astype(int).values,
                         b["es_fraude_real"].astype(int).values)
    return {"corte": str(corte), "n_train_temporal": len(tr), "n_test_temporal": len(te),
            "temporal": temporal, "aleatoria_con_fuga": aleatoria,
            "optimismo_pr_auc": (aleatoria["pr_auc"] - temporal["pr_auc"]) if temporal["pr_auc"] == temporal["pr_auc"] else float("nan")}


def p10_recall_por_tipologia(df: pd.DataFrame) -> Dict:
    """Informativo: con un modelo GBM de referencia (entrenado sin fuga, con particion temporal)
    recall por tipologia a FPR 1 % y 5 %. Sirve para ver si alguna tipologia es trivial
    (recall ~1) o imposible (recall ~ FPR)."""
    cols = columnas_modelo(df)
    tr, te, _ = _split_temporal(df)
    Xtr, cm = matriz(tr, cols)
    Xte, _ = matriz(te, cols)
    y_tr = tr["es_fraude_etiquetado"].astype(int).values
    if y_tr.sum() < 5:
        return {}
    p = _gbm(Xtr, y_tr, cm).predict_proba(Xte)[:, 1]
    legit = p[~te["es_fraude_real"].values]
    out = {}
    for fpr in (0.01, 0.05):
        umbral = np.quantile(legit, 1 - fpr)
        r = {}
        for tip, g in te[te["es_fraude_real"]].groupby("tipologia"):
            r[tip] = {"n_test": int(len(g)), "recall": float((p[g.index.map(lambda i: te.index.get_loc(i))] > umbral).mean())}
        out["FPR=%.2f" % fpr] = r
    return out


# ----------------------------------------------------------------------
# P11 Circularidad (Fase 4.3, docs/roadmap_correccion.md, hallazgo A1).
#
# Automatiza dos auditorias que hasta ahora se hicieron a mano (B1 y la medicion de 3.3):
#   (a) Reglas constructivas conocidas: si un campo observable sigue siendo casi determinista
#       del fraude de SU PROPIA tipologia (no solo "predice fraude en general", que ya cubre
#       P1 -- esto es mas especifico: "este campo ES esta tipologia"). Complementa P1, que no
#       distingue por tipologia.
#   (b) Reconstructibilidad exacta: ninguna feature numerica puede ser una funcion (casi)
#       exacta de (monto, categoria) solos -- el patron que B1 encontro en
#       desviacion_monto_categoria antes de corregirlo.
# Si se agrega una tipologia o un parametro de construccion nuevo, agregar aqui la regla
# correspondiente -- esta prueba no "adivina" reglas nuevas, solo vigila las conocidas.
REGLAS_CONSTRUCTIVAS_CONOCIDAS = [
    # (nombre, columna, condicion, tipologia asociada o None si no es de una sola)
    ("T2_antiguedad_proveedor_menor_90d", "proveedor.antiguedad_dias",
     lambda v: v < 90, "proveedor_fantasma"),
    ("T7_cambio_cuenta_menor_14d", "proveedor.dias_desde_cambio_cuenta_destino",
     lambda v: v is not None and v == v and v <= 14, "bec_datos_bancarios"),
    ("atributos_compartidos_mayor_0", "grafo.atributos_compartidos_n", lambda v: v >= 1, None),
]
UMBRAL_PRECISION_CIRCULAR = 0.5  # una regla sola con precision > esto es sospechosamente determinista
UMBRAL_R2_RECONSTRUCCION = 0.98  # R^2 de una feature contra (monto, categoria) por encima de esto = alarma


def p11_circularidad(df: pd.DataFrame) -> Dict:
    resultados = {}
    for nombre, col, cond, tip in REGLAS_CONSTRUCTIVAS_CONOCIDAS:
        disparos = df[col].apply(lambda v: bool(cond(v)) if pd.notna(v) else False)
        n = int(disparos.sum())
        if n < 10:
            resultados[nombre] = {"disparos": n, "precision": None, "circular": False,
                                  "nota": "muy pocos disparos para medir precision con confianza"}
            continue
        fraude = df.loc[disparos, "es_fraude_real"]
        precision = float(fraude.mean())
        recall = None
        if tip:
            nf_tip = int((df["es_fraude_real"] & (df["tipologia"] == tip)).sum())
            if nf_tip:
                recall = float((disparos & df["es_fraude_real"] & (df["tipologia"] == tip)).sum() / nf_tip)
        resultados[nombre] = {
            "disparos": n, "fraude_capturado": int(fraude.sum()), "precision": round(precision, 4),
            "recall_de_tipologia_asociada": round(recall, 4) if recall is not None else None,
            "circular": precision > UMBRAL_PRECISION_CIRCULAR,
        }

    # Solo la familia relacion_historica.*: es la que afirma cargar informacion DEL PASADO de
    # la relacion. Un campo del MISMO documento/transaccion (ej. documento.monto_oc) puede
    # correlacionar fuerte con el monto por diseno de negocio sin que eso sea circularidad --
    # restringir aqui evita ese falso positivo (se probo sin restringir: marcaba 'monto' contra
    # si mismo y 'documento.monto_oc', ninguno de los dos es un hallazgo real).
    cols_num = [c for c in columnas_modelo(df) if c.startswith("relacion_historica.") and df[c].dtype != bool]
    sospechosas = []
    try:
        from sklearn.linear_model import LinearRegression
        dummies_cat = pd.get_dummies(df["categoria"], prefix="cat")
        base = pd.concat([df[["monto"]].reset_index(drop=True), dummies_cat.reset_index(drop=True)], axis=1)
        for c in cols_num:
            y = pd.to_numeric(df[c], errors="coerce")
            mask = y.notna().values
            if mask.sum() < 100:
                continue
            reg = LinearRegression().fit(base[mask], y[mask])
            r2 = reg.score(base[mask], y[mask])
            if r2 > UMBRAL_R2_RECONSTRUCCION:
                sospechosas.append({"campo": c, "r2_vs_monto_categoria": round(float(r2), 6)})
    except ImportError:
        pass

    circulares = [n for n, r in resultados.items() if r.get("circular")]
    return {
        "reglas_constructivas_conocidas": resultados,
        "features_reconstruibles_desde_monto_categoria": sospechosas,
        "pasa": not circulares and not sospechosas,
        "nota": "P11 vigila reglas YA CONOCIDAS (ver REGLAS_CONSTRUCTIVAS_CONOCIDAS); no "
                "descubre pares nuevos por si sola. Si se agrega una tipologia o un parametro "
                "de construccion nuevo, agregar su regla aqui.",
    }


def p8_ruido(df: pd.DataFrame) -> Dict:
    cols = columnas_modelo(df)
    tr, te, _ = _split_temporal(df)
    y_te = te["es_fraude_real"].astype(int).values
    y_real = tr["es_fraude_real"].astype(int).values
    rng = np.random.RandomState(1)
    out = {}
    for fn, fp in [(0.0, 0.0), (0.05, 0.005), (0.20, 0.005), (0.05, 0.02), (0.40, 0.02)]:
        y = y_real.copy()
        pos = np.where(y == 1)[0]
        neg = np.where(y == 0)[0]
        y[rng.choice(pos, int(len(pos) * fn), replace=False)] = 0
        y[rng.choice(neg, int(len(neg) * fp), replace=False)] = 1
        out["FN=%.2f/FP=%.3f" % (fn, fp)] = _evaluar(tr, te, cols, y, y_te)
    return out


def integridad_saldos(df: pd.DataFrame) -> Dict:
    d = df[df["saldo.saldo_origen_antes"].notna() & (df["cuenta_origen_id"] != df["cuenta_destino_id"])]
    ident_o = (d["saldo.saldo_origen_antes"] - d["saldo.saldo_origen_despues"] - d["monto"]).abs().max()
    ident_d = (d["saldo.saldo_destino_despues"] - d["saldo.saldo_destino_antes"] - d["monto"]).abs().max()
    negativos = int((d[["saldo.saldo_origen_despues", "saldo.saldo_destino_despues"]] < -0.01).any(axis=1).sum())
    ultimo, viol = {}, 0
    ca, cd = d["cuenta_origen_id"].values, d["cuenta_destino_id"].values
    so_a, so_d = d["saldo.saldo_origen_antes"].values, d["saldo.saldo_origen_despues"].values
    sd_a, sd_d = d["saldo.saldo_destino_antes"].values, d["saldo.saldo_destino_despues"].values
    for i in range(len(d)):
        for cta, antes, despues in ((ca[i], so_a[i], so_d[i]), (cd[i], sd_a[i], sd_d[i])):
            if cta in ultimo and antes < ultimo[cta] - 0.02:
                viol += 1
            ultimo[cta] = despues
    return {"max_error_identidad_origen": float(ident_o), "max_error_identidad_destino": float(ident_d),
            "saldos_negativos": negativos, "violaciones_continuidad": viol,
            "pasa": bool(ident_o < 0.02 and ident_d < 0.02 and negativos == 0 and viol == 0)}


def realismo(df: pd.DataFrame) -> Dict:
    y = df["es_fraude_real"].astype(int)
    comp = df[df["event_type"] == "compra"]
    out = {
        "n_eventos": len(df),
        "prevalencia_real": float(y.mean()),
        "prevalencia_etiquetada": float(df["es_fraude_etiquetado"].mean()),
        "mezcla_eventos": df["event_type"].value_counts(normalize=True).round(4).to_dict(),
        "fraude_por_tipologia": df[df["es_fraude_real"]].groupby("tipologia").size().to_dict(),
        "campanas_por_tipologia": df[df["es_fraude_real"]].groupby("tipologia")["campana_id"].nunique().to_dict(),
        "monto_auc_univariante": float(max(_auc(y.values, df["monto"].values), 1 - _auc(y.values, df["monto"].values))),
        "monto_mediana_legit": float(df[~df["es_fraude_real"]]["monto"].median()),
        "monto_mediana_fraude": float(df[df["es_fraude_real"]]["monto"].median()),
        "eventos_en_ciclo": int(df["grafo.forma_parte_de_ciclo"].sum()),
        "ciclo_pct_fraude": float(df[df["grafo.forma_parte_de_ciclo"]]["es_fraude_real"].mean()) if df["grafo.forma_parte_de_ciclo"].any() else None,
        "grado_proveedor_p50_p90_p99": [float(x) for x in df["grafo.grado_conectividad_proveedor"].quantile([.5, .9, .99])],
        "retraso_etiqueta_dias_mediana_legit": float(((df["t_etiqueta"] - df["t_evento"]).dt.total_seconds() / 86400)[~df["es_fraude_real"]].median()),
        "retraso_etiqueta_dias_mediana_fraude": float(((df["t_etiqueta"] - df["t_evento"]).dt.total_seconds() / 86400)[df["es_fraude_real"]].median()),
        "fraude_etiquetado_pct_de_real": float(df[df["es_fraude_real"]]["es_fraude_etiquetado"].mean()),
        "legitimo_etiquetado_fraude_pct": float(df[~df["es_fraude_real"]]["es_fraude_etiquetado"].mean()),
        "horas_pico_vs_noche": float(df[df["contexto_temporal.hora_del_dia"].between(9, 16)].shape[0] /
                                    max(1, df[df["contexto_temporal.hora_del_dia"].between(0, 5)].shape[0])),
    }
    return out


def p9_repro(dias: int = 20, seed: int = 7) -> Dict:
    import tempfile
    hashes = []
    for k in range(3):
        d = tempfile.mkdtemp(prefix="repro_")
        s = seed if k < 2 else seed + 1
        subprocess.run([sys.executable, "-m", "src.main", "--offline", "--dias", str(dias), "--seed", str(s),
                        "--salida", d], check=True, capture_output=True, text=True)
        h = hashlib.sha256()
        for nombre in ("eventos-features.jsonl", "eventos-ground-truth.jsonl"):
            with open(os.path.join(d, nombre), "rb") as f:
                h.update(f.read())
        hashes.append(h.hexdigest()[:16])
    return {"hash_seed_a": hashes[0], "hash_seed_a_repetida": hashes[1], "hash_otra_seed": hashes[2],
            "pasa": hashes[0] == hashes[1] and hashes[0] != hashes[2]}


# ----------------------------------------------------------------------
# Fase 2 (docs/roadmap_correccion.md, B7 -> P5 seccion 8 del documento de especificacion).
#
# NO existe un dataset B2B propio ni una fuente publica equivalente (IEEE-CIS y PaySim son B2C
# y ya se descartaron como fuente de calibracion en v2, ver CLAUDE.md #4.7). Esto NO es una
# calibracion: no hay "valor correcto" al que converger. Es una prueba de ESTABILIDAD: para
# cada variable que config.py ya declara como hipotesis de diseno no calibrada, se corre el
# generador completo con cada valor del rango (el resto de parametros en su default) y se mide
# si las conclusiones (P1 pasa, AUC/PR-AUC con particion temporal) cambian poco dentro de ese
# rango. Si cambian mucho, el rango elegido es demasiado ancho o la conclusion es fragil -- en
# ningun caso el resultado se reporta como "el generador esta calibrado".
GRID_SENSIBILIDAD_DEFECTO: Dict[str, List[str]] = {
    "PREVALENCIA": ["0.005", "0.01", "0.02", "0.03"],
    "EVENTOS_POR_HORA_SIM": ["3", "5", "8", "12"],
    "MONTO_SIGMA_LOG": ["0.40", "0.65", "0.90"],
}
UMBRAL_INESTABILIDAD_AUC = 0.08  # regla de bolsillo: si el AUC temporal varia mas que esto
                                 # dentro del rango declarado, la conclusion se considera fragil


def _correr_con_override(var: str, valor: str, dias: float, seed: int) -> Dict:
    import shutil
    import tempfile

    d = tempfile.mkdtemp(prefix=f"sens_{var}_")
    try:
        env = os.environ.copy()
        env[var] = valor
        subprocess.run([sys.executable, "-m", "src.main", "--offline", "--dias", str(dias),
                        "--seed", str(seed), "--salida", d], check=True, capture_output=True,
                       text=True, env=env)
        df = cargar(d)
        cols = columnas_modelo(df)
        tr, te, _ = _split_temporal(df)
        y_tr = tr["es_fraude_etiquetado"].astype(int).values
        y_te = te["es_fraude_real"].astype(int).values
        ev = _evaluar(tr, te, cols, y_tr, y_te)
        p1 = p1_oraculo(df)
        return {
            "valor": valor,
            "n_eventos": len(df),
            "prevalencia_real": float(df["es_fraude_real"].mean()),
            "p1_pasa": p1["pasa"],
            "auc_temporal": ev["auc"],
            "pr_auc_temporal": ev["pr_auc"],
        }
    finally:
        shutil.rmtree(d, ignore_errors=True)


def p5_sensibilidad(variables: Dict[str, List[str]] = None, dias: float = 182, seed: int = 42) -> Dict:
    """P5: rejilla de sensibilidad sobre parametros declarados como hipotesis (NO calibracion,
    ver docstring de la seccion arriba). Corre el generador completo una vez por cada (variable,
    valor) -- es lento (varios minutos con la rejilla por defecto), se corre deliberadamente con
    --sensibilidad, no en cada validacion de rutina."""
    variables = variables or GRID_SENSIBILIDAD_DEFECTO
    resultados = {}
    for var, valores in variables.items():
        filas = [_correr_con_override(var, v, dias, seed) for v in valores]
        aucs = [f["auc_temporal"] for f in filas if f["auc_temporal"] == f["auc_temporal"]]
        rango = (round(min(aucs), 4), round(max(aucs), 4)) if aucs else (None, None)
        resultados[var] = {
            "filas": filas,
            "p1_pasa_en_todo_el_rango": all(f["p1_pasa"] for f in filas),
            "rango_auc_temporal": rango,
            "estable": (rango[1] - rango[0] < UMBRAL_INESTABILIDAD_AUC) if aucs and len(aucs) >= 2 else None,
        }
    return resultados


# ----------------------------------------------------------------------
def _conv(x):
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return str(x)


def _fmt(o, nivel=0):
    return json.dumps(o, indent=2, ensure_ascii=False, default=_conv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--repro", action="store_true", help="corre P9 (genera 3 datasets de 20 dias)")
    ap.add_argument("--sensibilidad", action="store_true",
                     help="corre P5 (rejilla de hipotesis no calibradas, ver CLAUDE.md #4.7 -- lento)")
    ap.add_argument("--dias-sensibilidad", type=float, default=182,
                     help="dias simulados por corrida de la rejilla de sensibilidad (default 182)")
    a = ap.parse_args()
    df = cargar(a.dir)
    reporte = {
        "realismo (P6, informativo)": realismo(df),
        "P1 oraculo univariante": p1_oraculo(df),
        "P2 atajo por bloques nulos": p2_nulos(df),
        "P3 ablacion por familias": p3_ablacion(df),
        "P4 particion temporal": p4_temporal(df),
        "P8 robustez al ruido de etiquetas": p8_ruido(df),
        "Recall por tipologia (informativo)": p10_recall_por_tipologia(df),
        "P11 circularidad": p11_circularidad(df),
        "Integridad de saldos": integridad_saldos(df),
    }
    if a.repro:
        reporte["P9 reproducibilidad"] = p9_repro()
    if a.sensibilidad:
        reporte["P5 sensibilidad (rejilla de hipotesis, NO calibracion -- ver CLAUDE.md #4.7)"] = \
            p5_sensibilidad(dias=a.dias_sensibilidad)
    txt = _fmt(reporte)
    print(txt)
    with open(os.path.join(a.dir, "reporte_validacion.json"), "w", encoding="utf-8") as f:
        f.write(txt)


if __name__ == "__main__":
    main()
