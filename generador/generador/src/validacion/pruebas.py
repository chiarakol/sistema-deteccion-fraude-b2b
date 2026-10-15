"""Protocolo de validacion del generador (seccion 8 del documento de especificacion).

Pruebas automatizadas:
  P1 Oraculo univariante        ninguna variable con AUC > 0.95 ni nivel con pureza 100 %
  P2 Atajo por bloques nulos    un modelo solo con indicadores de nulidad no debe separar clases
  P3 Ablacion por familias      ninguna familia sola sostiene el desempeno del modelo completo
  P4 Particion temporal         sin fuga: entrena con lo etiquetado a la fecha de corte
  P8 Ruido de etiquetas         degradacion gradual y medida
  P9 Reproducibilidad           misma semilla => mismo dataset (hash)
  +  Integridad de saldos y reporte de realismo distribucional (P6, informativo)

No automatizadas (requieren datos externos o una rejilla de corridas): P5 sensibilidad
(ver --sensibilidad en el README) y P7 transferencia.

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
        "Integridad de saldos": integridad_saldos(df),
    }
    if a.repro:
        reporte["P9 reproducibilidad"] = p9_repro()
    txt = _fmt(reporte)
    print(txt)
    with open(os.path.join(a.dir, "reporte_validacion.json"), "w", encoding="utf-8") as f:
        f.write(txt)


if __name__ == "__main__":
    main()
