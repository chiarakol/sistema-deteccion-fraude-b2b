"""Fase 5, item 5.6 (docs/roadmap_correccion.md): mide, sin Spark ni Azure, que pasa si CADS
descarta el contexto 2a/2b de una relacion cuando es demasiado VIEJO en tiempo simulado.

Hoy las claves de Redis duran 24 h reales (~10 anios simulados a escala 3600): dentro de una
corrida nada expira, y un evento puede heredar flags de una ventana de hace meses. Este script
reconstruye CAL -> 2a/2b -> CADS (reconstruccion_pipeline.py, con max_by de 5.3) en el caso
ideal de la guardia as-of (CADS ve todo evento ESTRICTAMENTE anterior) y aplica una edad maxima
de contexto X (horas simuladas), comparando contra "sin limite".
Una sola semilla y umbral fijo (brazo 0 = 0,3, el que eligio el bandit en todas las corridas):
las metricas de deteccion son informativas, no se interpretan como efecto (CLAUDE.md 6).

uso:
  python -m src.main --offline --dias 182 --seed 42 --salida <replica>
  python src/validacion/medir_5_6_edad_contexto.py <replica> [ReposDoc/Jobs]
"""
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reconstruccion_pipeline as RP  # noqa: E402

DIR = sys.argv[1]
RS = RP.importar_reglas(sys.argv[2] if len(sys.argv) > 2 else "ReposDoc/Jobs")
UMBRAL = RS.UMBRALES[0]
EDADES_H = [None, 720, 300, 120, 30]

ev, gt, por_rel = RP.cargar(DIR, RS)
fraude = {i for i, x in gt.items() if x["es_fraude_real"]}

# contexto ideal as-of (estricto, representante = evento mas reciente, como CAL desde 5.3)
ctx = {}
for e in ev:
    f2a, f2b, ts_ctx = RP.contexto(e, por_rel, e["_t"], False, representante="reciente")
    ctx[e["event_id"]] = (f2a, f2b, None if ts_ctx is None else (e["_t"] - ts_ctx) / 3600.0)

edades = sorted(c[2] for c in ctx.values() if c[2] is not None)


def pct(p):
    return edades[min(len(edades) - 1, max(0, round(p / 100 * len(edades)) - 1))]


dias = (ev[-1]["_t"] - ev[0]["_t"]) / 86400
print(f"replica: {len(ev)} eventos en {dias:.0f} dias simulados | fraude real {len(fraude)} | "
      f"relaciones {len(por_rel)} | umbral {UMBRAL}")
print(f"eventos con contexto anterior: {len(edades)} ({len(edades) / len(ev):.1%}); edad del contexto (h sim): "
      f"p50 {pct(50):.0f}, p75 {pct(75):.0f}, p90 {pct(90):.0f}, p99 {pct(99):.0f}, max {edades[-1]:.0f}")


def decidir(edad_max):
    out = {}
    for e in ev:
        f2a, f2b, edad = ctx[e["event_id"]]
        if edad is not None and edad_max is not None and edad > edad_max:
            f2a, f2b = {}, {}
        sc = RS.calcular_score(RS.calcular_factores(e, f2a, f2b))
        out[e["event_id"]] = RS.decidir(sc, UMBRAL)
    return out


res = {x: decidir(x) for x in EDADES_H}
base = res[None]
print(f"\n{'edad maxima (h sim)':20s} {'ctx usado':>9s} {'desc.edad':>9s} {'!=sin lim':>9s} "
      f"{'rec.bloq':>8s} {'rec.b+r':>8s} {'FPR bloq':>8s} {'FPR b+r':>8s}")
for x, r in res.items():
    usados = sum(1 for c in ctx.values() if c[2] is not None and (x is None or c[2] <= x))
    desc = len(edades) - usados
    dif = sum(r[i] != base[i] for i in r)
    leg = len(r) - len(fraude)
    print(f"{('sin limite' if x is None else str(x)):20s} {usados:9d} {desc:9d} {dif:9d} "
          f"{sum(r[i] == 'bloquear' for i in fraude) / len(fraude):8.1%} "
          f"{sum(r[i] != 'aprobar' for i in fraude) / len(fraude):8.1%} "
          f"{sum(r[i] == 'bloquear' for i in r if i not in fraude) / leg:8.1%} "
          f"{sum(r[i] != 'aprobar' for i in r if i not in fraude) / leg:8.1%}")
for x in EDADES_H[1:]:
    trans = collections.Counter((base[i], res[x][i]) for i in base if base[i] != res[x][i])
    en_fraude = sum(1 for i in base if base[i] != res[x][i] and i in fraude)
    print(f"  {x} h: cambios {dict(trans)} | de ellos en fraude real: {en_fraude}")
