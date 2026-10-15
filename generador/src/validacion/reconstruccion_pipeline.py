"""Reconstruccion sin Spark de CAL -> 2a/2b -> CADS sobre una replica local del dataset.

Compartida por las mediciones de Fase 5 (medir_5_2_desfase_cal.py, medir_5_6_edad_contexto.py):
senales y riesgo preliminar de CAL, ventanas tumbling alineadas a epoch, clave de Redis por
relacion con la ventana del ultimo evento visible, y factores/score de reglas_score.py.
Aproximaciones declaradas: no modela el watermark ni el TTL de Redis; 2b solo aporta el flag de
ciclo (lo unico de 2b que entra en el score).
"""
import collections
import json
import sys
from datetime import datetime

DUR_H = {"alto": 300, "medio": 120, "bajo": 30}   # = VENTANA_HORAS_SIM de capa1_cal.py


def importar_reglas(jobs="ReposDoc/Jobs"):
    sys.path.insert(0, jobs)
    import reglas_score  # noqa: E402
    return reglas_score


def ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def g(d, *r, defecto=None):
    for k in r:
        if not isinstance(d, dict):
            return defecto
        d = d.get(k)
    return defecto if d is None else d


def nivel(riesgo):
    return "alto" if riesgo >= 3 else "medio" if riesgo >= 1 else "bajo"


def cargar(directorio, RS):
    """(eventos con _t/_s/_riesgo/_ventana/_rel, ground truth por event_id, eventos por relacion)."""
    ev = [json.loads(l) for l in open(f"{directorio}/eventos-features.jsonl", encoding="utf-8")]
    gt = {x["event_id"]: x for x in (json.loads(l) for l in
                                     open(f"{directorio}/eventos-ground-truth.jsonl", encoding="utf-8"))}
    for e in ev:
        e["_t"] = ts(e["timestamp"])
        s = RS.senales_evento(e)
        e["_s"] = s
        e["_riesgo"] = (3 * bool(g(e, "grafo", "forma_parte_de_ciclo", defecto=False))
                        + 2 * (g(e, "relacion_historica", "desviacion_monto_categoria", defecto=-1e9) > 2)
                        + (g(e, "grafo", "grado_conectividad_proveedor", defecto=1e9) <= 1)
                        + 2 * s["cuenta_sospechosa"] + s["dispositivo_riesgo"] + s["documento_anomalo"]
                        + s["paso_rapido"] + s["atributos_compartidos"])
        dur = DUR_H[nivel(e["_riesgo"])] * 3600.0
        e["_ventana"] = (dur, (e["_t"] // dur) * dur)   # tumbling alineada a epoch, como window()
        e["_rel"] = (e["comprador_id"], e["proveedor_id"])
    por_rel = collections.defaultdict(list)
    for e in ev:
        por_rel[e["_rel"]].append(e)          # el dataset ya viene ordenado por tiempo
    return ev, gt, por_rel


def contexto(e, por_rel, horizonte, incluir_igual, representante="primero"):
    """(f2a, f2b, ts_contexto) que veria CADS si CAL+2a hubieran procesado todo hasta `horizonte`
    (tiempo simulado). representante: de que evento de la ventana salen relacion_historica y
    categoria -- "primero" (first() de CAL antes de 5.3) o "reciente" (max_by desde 5.3)."""
    vis = [x for x in por_rel[e["_rel"]] if (x["_t"] <= horizonte if incluir_igual else x["_t"] < horizonte)]
    if not vis:
        return {}, {}, None
    ultimo = vis[-1]                       # update mode: la clave queda con la ventana del ultimo evento
    w = [x for x in vis if x["_ventana"] == ultimo["_ventana"]]
    rep = w[0] if representante == "primero" else w[-1]
    ciclo = max(bool(g(x, "grafo", "forma_parte_de_ciclo", defecto=False)) for x in w)
    grados = [g(x, "grafo", "grado_conectividad_proveedor") for x in w
              if g(x, "grafo", "grado_conectividad_proveedor") is not None]
    import reglas_score as RS
    f2a = {
        "num_eventos_en_ventana": len(w),
        "monto_promedio_ventana": sum(x["monto"] for x in w) / len(w),
        "riesgo_max_ventana": max(x["_riesgo"] for x in w),
        "es_relacion_nueva": g(rep, "relacion_historica", "num_transacciones_previas", defecto=0) == 0,
        "monto_anomalo_vs_historico": g(rep, "relacion_historica", "desviacion_monto_categoria", defecto=-1e9) > 2.0,
        "proveedor_poco_conectado": bool(grados) and max(grados) <= 1,
        "forma_parte_de_ciclo": ciclo,
        **{k: any(x["_s"][k] for x in w) for k in RS.SENALES_DE_EVENTO},
    }
    return f2a, {"forma_parte_de_ciclo": ciclo}, max(x["_t"] for x in w)
