"""Fase 5 (hallazgo de la corrida de 5.6+5.9+5.10): cuanto cuesta que Redis guarde SOLO la ultima
version del contexto 2a/2b, ahora que la guardia as-of descarta la ventana que ya incluye el propio
evento ("futuro_o_propio") y CADS se queda sin contexto aunque existia uno anterior valido.

"Ideal" = lo que daria guardar tambien la version previa: CADS ve siempre la ultima ventana de la
relacion con eventos ESTRICTAMENTE anteriores (reconstruccion_pipeline, max_by de 5.3) y no mas
vieja que la edad maxima de 5.6.

(A) exacta sobre una corrida real: el CSV de decisiones trae, por evento, si CADS uso el contexto
    2a (ctx_2a_descartado / desfase). "Real modelado" = contexto ideal solo donde CADS lo uso.
    Se compara con las decisiones reales (validez del modelo) y con el ideal (costo).
(B) multi-semilla a 182 dias: el ritmo de los streams no se puede simular; SUPUESTO declarado: CADS
    conserva cada contexto ideal con la probabilidad medida en (A), al azar e independiente de las
    features. Diferencias pareadas por semilla, ideal vs real-simulado.
(C) 5.11 (version actual + previa en Redis): sobre una corrida real, cuanto del contexto perdido
    recupera guardar SOLO 2 versiones (no todas, como el "ideal"). El Delta trae el desfase de la
    version que CADS descarto (la actual: ts_contexto - ts_evento). Las versiones de una relacion son
    los ts de sus eventos (CAL en modo update re-emite la ventana con ts_max = su evento mas reciente;
    el dataset va en orden). Con la actual en T_a, la previa es el mayor ts de la relacion < T_a: se
    recupera si es anterior al evento y no mas vieja que la edad maxima. En la practica: "propio"
    (T_a = evento) se recupera; "futuro" (CAL ya proceso eventos POSTERIORES) no, porque la previa
    es el propio evento. Supuesto declarado: CAL/2a no se atrasan entre la escritura de la previa y
    la lectura de CADS (si la actual existe, la previa tambien estaba escrita).
Umbral fijo 0,3 (brazo 0: el bandit eligio ese en todas las corridas). Metricas informativas.

uso:
  python src/validacion/medir_costo_guardia.py A <replica_14d> <decisiones_cads.csv>
  python src/validacion/medir_costo_guardia.py B <p_uso> <replica_182d> [<replica_182d> ...]
  python src/validacion/medir_costo_guardia.py C <replica_14d> <decisiones_cads.csv> [<otro.csv> ...]
"""
import csv
import os
import random
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reconstruccion_pipeline as RP  # noqa: E402

RS = RP.importar_reglas("ReposDoc/Jobs")
UMBRAL = RS.UMBRALES[0]
EDAD_MAX_S = RS.EDAD_MAX_CONTEXTO_H_SIM * 3600.0


def contextos_ideales(ev, por_rel):
    out = {}
    for e in ev:
        f2a, f2b, ts = RP.contexto(e, por_rel, e["_t"], False, representante="reciente")
        if ts is not None and e["_t"] - ts > EDAD_MAX_S:
            f2a, f2b, ts = {}, {}, None
        out[e["event_id"]] = (f2a, f2b) if ts is not None else None
    return out


def decidir(ev, ctx, usar):
    r = {}
    for e in ev:
        c = ctx[e["event_id"]] if usar(e["event_id"]) else None
        f2a, f2b = c if c else ({}, {})
        r[e["event_id"]] = RS.decidir(RS.calcular_score(RS.calcular_factores(e, f2a, f2b)), UMBRAL)
    return r


def metricas(r, fraude):
    leg = len(r) - len(fraude)
    return (sum(r[i] == "bloquear" for i in fraude) / len(fraude) * 100,
            sum(r[i] != "aprobar" for i in fraude) / len(fraude) * 100,
            sum(r[i] == "bloquear" for i in r if i not in fraude) / leg * 100,
            sum(r[i] != "aprobar" for i in r if i not in fraude) / leg * 100)


def fmt(m):
    return "rec.bloq %.1f%% | rec.b+r %.1f%% | FPR bloq %.1f%% | FPR b+r %.1f%%" % m


def parte_a(replica, csv_real):
    ev, gt, por_rel = RP.cargar(replica, RS)
    fraude = {i for i, x in gt.items() if x["es_fraude_real"]}
    real = {r["event_id"]: r for r in csv.DictReader(open(csv_real, encoding="utf-8"))}
    ctx = contextos_ideales(ev, por_rel)
    usado = {i for i, r in real.items() if r["desfase_ctx_2a_seg_sim"] not in ("", None)
             and r["ctx_2a_descartado"] in ("False", "false", False)}
    disponibles = {i for i, c in ctx.items() if c}
    p_uso = len(usado & disponibles) / len(disponibles)
    ideal = decidir(ev, ctx, lambda i: True)
    modelado = decidir(ev, ctx, lambda i: i in usado)
    sin = decidir(ev, ctx, lambda i: False)
    dec_real = {i: real[i]["decision"] for i in real}
    print(f"(A) corrida real: {len(ev)} eventos, fraude {len(fraude)}, umbral {UMBRAL}")
    print(f"  contexto ideal disponible (anterior y <= {RS.EDAD_MAX_CONTEXTO_H_SIM} h): {len(disponibles)}; "
          f"CADS uso contexto 2a en {len(usado)} ({len(usado & disponibles)} de los disponibles) "
          f"-> p_uso = {p_uso:.3f}")
    print(f"  validez del modelo: real modelado coincide con las decisiones reales en "
          f"{sum(modelado[i] == dec_real[i] for i in ev and dec_real) / len(dec_real):.1%}")
    print(f"  decisiones distintas ideal vs real modelado: {sum(ideal[i] != modelado[i] for i in ideal)} "
          f"({sum(ideal[i] != modelado[i] for i in ideal) / len(ideal):.1%}); "
          f"en fraude real: {sum(ideal[i] != modelado[i] for i in fraude)}")
    print(f"  decisiones distintas ideal vs decisiones REALES: {sum(ideal[i] != dec_real[i] for i in ideal)}")
    for n, r in (("ideal (version previa)", ideal), ("real modelado", modelado), ("sin contexto", sin),
                 ("REAL (Delta)", dec_real)):
        print(f"  {n:24s} {fmt(metricas(r, fraude))}")
    return p_uso


def parte_b(p_uso, replicas):
    filas = []
    for k, rep in enumerate(replicas):
        ev, gt, por_rel = RP.cargar(rep, RS)
        fraude = {i for i, x in gt.items() if x["es_fraude_real"]}
        ctx = contextos_ideales(ev, por_rel)
        rng = random.Random(1000 + k)
        conserva = {i for i, c in ctx.items() if c and rng.random() < p_uso}
        ideal = decidir(ev, ctx, lambda i: True)
        sim = decidir(ev, ctx, lambda i: i in conserva)
        mi, ms = metricas(ideal, fraude), metricas(sim, fraude)
        filas.append((sum(ideal[i] != sim[i] for i in ideal) / len(ev) * 100,
                      *[a - b for a, b in zip(mi, ms)]))
        print(f"  {os.path.basename(rep)}: {len(ev)} eventos; cambian {filas[-1][0]:.1f}%; "
              f"ideal - real sim: " + " | ".join(f"{x:+.2f}" for x in filas[-1][1:]))
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        wilcoxon = None
    print(f"(B) {len(replicas)} semillas x 182 dias, p_uso = {p_uso:.3f} (supuesto: al azar)")
    nombres = ["% decisiones que cambian", "d rec.bloq (pt)", "d rec.b+r (pt)", "d FPR bloq (pt)", "d FPR b+r (pt)"]
    for j, n in enumerate(nombres):
        v = [f[j] for f in filas]
        p = ""
        if j and wilcoxon and any(v):
            p = f"  Wilcoxon p {wilcoxon(v).pvalue:.3f}"
        print(f"  {n:26s} media {st.mean(v):+.2f} [{min(v):+.2f}, {max(v):+.2f}]{p}")


def parte_c(replica, csvs):
    ev, gt, por_rel = RP.cargar(replica, RS)
    fraude = {i for i, x in gt.items() if x["es_fraude_real"]}
    ctx = contextos_ideales(ev, por_rel)
    disponibles = {i for i, c in ctx.items() if c}
    ts_rel = {rel: sorted({e["_t"] for e in es}) for rel, es in por_rel.items()}
    por_id = {e["event_id"]: e for e in ev}
    ideal = decidir(ev, ctx, lambda i: True)
    print(f"(C) 5.11 sobre corridas reales: {len(ev)} eventos; contexto ideal disponible {len(disponibles)}")
    for ruta in csvs:
        real = {r["event_id"]: r for r in csv.DictReader(open(ruta, encoding="utf-8"))}
        usado = {i for i, r in real.items() if r["desfase_ctx_2a_seg_sim"] not in ("", None)
                 and r["ctx_2a_descartado"] in ("False", "false", False)}
        cuenta = {"propio": [0, 0], "futuro": [0, 0], "otro motivo / sin valor": [0, 0]}
        recuperado = set()
        for i in disponibles - usado:
            r, e = real[i], por_id[i]
            d = r["desfase_ctx_2a_seg_sim"]
            if r["ctx_2a_descartado"] not in ("True", "true", True) or d in ("", None) or float(d) < 0:
                cuenta["otro motivo / sin valor"][0] += 1
                continue
            t_a = e["_t"] + float(d)
            previas = [t for t in ts_rel[e["_rel"]] if t < t_a]
            ok = bool(previas) and previas[-1] < e["_t"] and e["_t"] - previas[-1] <= EDAD_MAX_S
            k = "propio" if float(d) == 0 else "futuro"
            cuenta[k][0] += 1
            cuenta[k][1] += ok
            if ok:
                recuperado.add(i)
        con_511 = decidir(ev, ctx, lambda i: i in usado or i in recuperado)
        actual = decidir(ev, ctx, lambda i: i in usado)
        n_u = len(usado & disponibles)
        print(f"  {ruta}")
        print(f"    usado {n_u} de {len(disponibles)} ({n_u / len(disponibles):.1%}); perdidos "
              f"{len(disponibles) - n_u}: " + "; ".join(f"{k} {a} (recupera {b})" for k, (a, b) in cuenta.items()))
        print(f"    con 5.11 (2 versiones): usado {n_u + len(recuperado)} "
              f"({(n_u + len(recuperado)) / len(disponibles):.1%} del disponible)")
        print(f"    decisiones que cambian vs sin 5.11: {sum(con_511[i] != actual[i] for i in ev and actual)}; "
              f"distintas del ideal: {sum(con_511[i] != ideal[i] for i in ideal)}")
        for n, r in (("ideal (todas las versiones)", ideal), ("con 5.11 (2 versiones)", con_511),
                     ("sin 5.11 (modelado)", actual)):
            print(f"    {n:28s} {fmt(metricas(r, fraude))}")


if __name__ == "__main__":
    if sys.argv[1] == "A":
        parte_a(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "C":
        parte_c(sys.argv[2], sys.argv[3:])
    else:
        parte_b(float(sys.argv[2]), sys.argv[3:])
