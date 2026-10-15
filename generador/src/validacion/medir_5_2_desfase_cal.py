"""Fase 5, item 5.2 (docs/roadmap_correccion.md): mide, sin Spark ni Azure, cuanto depende la
decision de CADS del desfase en tiempo real entre CAL/2a y CADS.

Reconstruye CAL -> 2a/2b -> CADS (senales, riesgo preliminar, ventanas tumbling, clave Redis por
relacion con la ventana del ultimo evento visible, factores y score de reglas_score.py) sobre la
replica local de una corrida real, bajo distintas hipotesis de "hasta que tiempo simulado habian
procesado CAL/2a cuando CADS decidio cada evento", y compara con las decisiones reales exportadas
por verificar_corrida.py --exportar (usa el brazo real de cada evento para el umbral).
Aproximaciones: first() de CAL se toma como el evento mas temprano de la ventana; no se modela el
watermark ni el TTL de Redis. Una sola semilla: no se interpretan metricas de deteccion.

uso:
  python -m src.main --offline --dias 14 --seed 42 --salida <replica>
  python src/validacion/medir_5_2_desfase_cal.py <replica> <decisiones_cads.csv> [ReposDoc/Jobs]
"""
import collections
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reconstruccion_pipeline as RP  # noqa: E402

DIR, CSV_REAL = sys.argv[1:3]
RS = RP.importar_reglas(sys.argv[3] if len(sys.argv) > 3 else "ReposDoc/Jobs")
ESCALA = 3600.0
DUR = {k: h * ESCALA for k, h in RP.DUR_H.items()}

ev, gt, por_rel = RP.cargar(DIR, RS)
real = {r["event_id"]: r for r in csv.DictReader(open(CSV_REAL, encoding="utf-8"))}


def contexto(e, horizonte, incluir_igual):
    """Como lo hacia CAL al medir 5.2 (first() = evento mas temprano de la ventana)."""
    f2a, f2b, _ = RP.contexto(e, por_rel, horizonte, incluir_igual, representante="primero")
    return f2a, f2b


# --- lotes reales de CADS (timestamp_decision) -> rango simulado de cada lote ---
lote = {}
rango = collections.defaultdict(list)
for e in ev:
    k = real[e["event_id"]]["timestamp_decision"]
    lote[e["event_id"]] = k
    rango[k].append(e["_t"])
lotes = sorted(rango)
ini = {k: min(rango[k]) for k in lotes}
fin = {k: max(rango[k]) for k in lotes}
fin_prev = {k: (fin[lotes[i - 1]] if i else -1e18) for i, k in enumerate(lotes)}

HIP = {
    "sin contexto (2a/2b vacios)": None,
    "estricto: solo eventos ANTERIORES a t": lambda e: (e["_t"], False),
    "incluye el propio evento (<= t)": lambda e: (e["_t"], True),
    "lote CADS: hasta el fin del lote previo": lambda e: (fin_prev[lote[e["event_id"]]], True),
    "lote CADS: hasta el fin de SU lote": lambda e: (fin[lote[e["event_id"]]], True),
}
for h in (-48, -24, -12, -6, 6, 12, 24, 48):
    HIP[f"desfase {h:+d} h simuladas"] = (lambda hh: (lambda e: (e["_t"] + hh * 3600, True)))(h)


def decidir_todo(hip):
    out = {}
    for e in ev:
        if hip is None:
            f2a, f2b = {}, {}
        else:
            hz, inc = hip(e)
            f2a, f2b = contexto(e, hz, inc)
        fac = RS.calcular_factores(e, f2a, f2b)
        sc = RS.calcular_score(fac)
        um = RS.UMBRALES[int(real[e["event_id"]]["brazo"])]
        out[e["event_id"]] = (sc, RS.decidir(sc, um), bool(f2a))
    return out


def futuro(e, hip):
    """Cuantos eventos POSTERIORES a t entran en el contexto que veria CADS."""
    if hip is None:
        return 0
    hz, inc = hip(e)
    return sum(1 for x in por_rel[e["_rel"]] if x["_t"] > e["_t"] and (x["_t"] <= hz))


res = {n: decidir_todo(h) for n, h in HIP.items()}
base = res["estricto: solo eventos ANTERIORES a t"]
fraude = {i for i, x in gt.items() if x["es_fraude_real"]}
print(f"eventos {len(ev)} | fraude real {len(fraude)} | lotes CADS reales {len(lotes)}")
print(f"{'hipotesis':44s} {'coinc.real':>10s} {'!=estricto':>10s} {'ctx>0':>6s} {'c/futuro':>8s} "
      f"{'rec.bloq':>8s} {'rec.b+r':>8s} {'FPR b':>7s}")
for n, r in res.items():
    coin = sum(r[i][1] == real[i]["decision"] for i in r) / len(r)
    dif = sum(r[i][1] != base[i][1] for i in r)
    ctx = sum(r[i][2] for i in r)
    fut = sum(futuro(e, HIP[n]) > 0 for e in ev)
    rb = sum(r[i][1] == "bloquear" for i in fraude) / len(fraude)
    rbr = sum(r[i][1] != "aprobar" for i in fraude) / len(fraude)
    fpr = sum(r[i][1] == "bloquear" for i in r if i not in fraude) / (len(r) - len(fraude))
    print(f"{n:44s} {coin:10.1%} {dif:10d} {ctx:6d} {fut:8d} {rb:8.1%} {rbr:8.1%} {fpr:7.1%}")
coin_real = sum(1 for i in real if real[i]["decision"] == "bloquear" and i in fraude) / len(fraude)
print(f"{'REAL (decisiones de esta corrida)':44s} {'':10s} {'':10s} {'':6s} {'':8s} {coin_real:8.1%} "
      f"{sum(real[i]['decision'] != 'aprobar' for i in fraude) / len(fraude):8.1%} "
      f"{sum(real[i]['decision'] == 'bloquear' for i in real if i not in fraude) / (len(real) - len(fraude)):7.1%}")
print("duracion ventanas (h sim):", {k: v / 3600 for k, v in DUR.items()},
      "| tiers:", collections.Counter("alto" if e["_riesgo"] >= 3 else "medio" if e["_riesgo"] >= 1 else "bajo" for e in ev))
print("eventos por relacion: relaciones", len(por_rel), "| con >1 evento:", sum(len(v) > 1 for v in por_rel.values()),
      "| eventos en relaciones con >1:", sum(len(v) for v in por_rel.values() if len(v) > 1))
