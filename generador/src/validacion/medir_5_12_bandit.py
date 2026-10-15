"""5.12: ¿puede aprender el bandit de CADS y vale la pena? Simulacion local del lazo CADS <-> 3b.

Por que no aprendio en vivo (medido, ver roadmap 5.12): las etiquetas llegan ~14 dias simulados
despues del evento (p10/p50/p90 8/14/23) y CADS recarga el bandit que escribe 3b solo cada
RECARGAR_BANDIT_CADA_N_BATCHES = 20 lotes (~20 min reales ~ 50 dias simulados a escala 3600).

Simulacion (en tiempo SIMULADO, eventos en orden):
  - score = modelo v3 (export portable, modelo_riesgo); contexto del bandit = RS.construir_contexto
    con el contexto 2a/2b "ideal" as-of (reconstruccion_pipeline; con 5.11 CADS usa ~93 % de el);
  - CADS decide en lotes de LOTE_DIAS_SIM (~60 s reales a escala 3600 = 2,5 dias) con el bandit de
    su ultima recarga; 3b aplica cada etiqueta al llegar (timestamp_etiqueta, etiqueta RUIDOSA
    es_fraude_etiquetado, como en 3b) con la MISMA recompensa de capa3b (calcular_reward, leida
    del archivo para no duplicarla);
  - la evaluacion usa la recompensa con la etiqueta REAL (reward_real de 3b) y recall/FPR.
Variantes:
  fijo_0.3 / fijo_0.5 / fijo_0.7  umbral fijo (referencias; 0.5 = lo que hizo la corrida de test)
  actual        LinUCB como hoy: solo el brazo jugado, recarga cada 20 lotes, empate -> brazo 1
  A_recarga     igual pero recarga en cada lote
  AB_completa   recarga en cada lote + 3b actualiza los TRES brazos (la etiqueta permite calcular la
                recompensa de cada umbral: "informacion completa"; supone que la etiqueta llega
                aunque se haya bloqueado, cierto en este simulador)
  ABC_previa    AB + arranque con el bandit entrenado (AB) sobre otra semilla (experiencia previa)
Supuestos declarados: lote fijo en tiempo simulado (el real varia con la carga); 3b sin atraso
real; contexto ideal. Una corrida por semilla; comparacion pareada contra fijo_0.5.

uso: python src/validacion/medir_5_12_bandit.py <dir_semilla_previa> <dir_semilla> [<dir_semilla> ...]
"""
import ast
import json
import os
import statistics as st
import sys
from datetime import datetime

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.abspath(os.path.join(AQUI, "..", ".."))
JOBS = os.path.join(RAIZ, "ReposDoc", "Jobs")
sys.path.insert(0, AQUI)
sys.path.insert(0, JOBS)
import modelo_riesgo as MR  # noqa: E402
import reconstruccion_pipeline as RP  # noqa: E402

RS = RP.importar_reglas("ReposDoc/Jobs")
from medir_costo_guardia import contextos_ideales  # noqa: E402

LOTE_DIAS_SIM = 60 * 3600 / 86400.0      # ~60 s reales por lote de CADS a RELOJ_ESCALA 3600
RECARGA_ACTUAL = 20                       # capa3_cads.RECARGAR_BANDIT_CADA_N_BATCHES
ALPHA = 1.0                               # capa3_cads.ALPHA


def _reward_de_3b():
    """calcular_reward de capa3b_aprendizaje_bandit.py, leida del archivo (sin Spark ni duplicarla)."""
    arbol = ast.parse(open(os.path.join(JOBS, "capa3b_aprendizaje_bandit.py"), encoding="utf-8").read())
    nombres = {"ESCALA_MONTO_REWARD", "TOPE_MONTO_REWARD", "COSTO_FRICCION_LEGITIMO",
               "MATRIZ_RECOMPENSA_FRAUDE", "MATRIZ_RECOMPENSA_LEGITIMO", "_valor_monto", "calcular_reward"}
    nodos = [n for n in arbol.body if (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in nombres)
             or (isinstance(n, ast.FunctionDef) and n.name in nombres)]
    ns = {}
    exec(compile(ast.Module(body=nodos, type_ignores=[]), "capa3b_reward", "exec"), ns)
    return ns["calcular_reward"]


calcular_reward = _reward_de_3b()


def _t(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def preparar(d, modelo):
    ev, gt, por_rel = RP.cargar(d, RS)
    ctx = contextos_ideales(ev, por_rel)
    p = MR.puntuar(ev, modelo)
    filas = []
    for k, e in enumerate(ev):
        f2a, f2b = ctx[e["event_id"]] or ({}, {})
        fac = RS.calcular_factores(e, f2a, f2b)
        x = np.array(RS.construir_contexto(f2a, f2b, float(e["monto"]), sum(fac.values()), float(p[k])))
        g = gt[e["event_id"]]
        filas.append((e["_t"], _t(g["timestamp_etiqueta"]), x, float(p[k]), float(e["monto"]),
                      bool(g["es_fraude_etiquetado"]), bool(g["es_fraude_real"])))
    filas.sort(key=lambda f: f[0])
    return filas


class Bandit:
    def __init__(self, A=None, b=None):
        n, dim = RS.N_BRAZOS, RS.DIM_CONTEXTO
        self.A = [a.copy() for a in A] if A else [np.identity(dim) for _ in range(n)]
        self.b = [v.copy() for v in b] if b else [np.zeros(dim) for _ in range(n)]

    def copia(self):
        return Bandit(self.A, self.b)

    def elegir(self, x):
        # mismo calculo que capa3_cads.elegir_umbral; inversas en cache (la "vista" de CADS no cambia
        # entre recargas)
        if getattr(self, "_inv", None) is None:
            self._inv = [np.linalg.inv(a) for a in self.A]
            self._theta = [ai @ bi for ai, bi in zip(self._inv, self.b)]
        puntajes = [float(self._theta[i] @ x + ALPHA * np.sqrt(x @ self._inv[i] @ x)) for i in range(RS.N_BRAZOS)]
        return RS.elegir_brazo(puntajes)

    def actualizar(self, brazo, x, r):
        self.A[brazo] += np.outer(x, x)
        self.b[brazo] += r * x
        self._inv = None


def simular(filas, variante, previo=None):
    """Devuelve (decisiones, brazos, bandit final)."""
    fijo = {"fijo_0.3": 0, "fijo_0.5": 1, "fijo_0.7": 2}.get(variante)
    completa = variante in ("AB_completa", "ABC_previa", "entrenar")
    cada = RECARGA_ACTUAL if variante == "actual" else 1
    aprendiz = previo.copia() if (variante == "ABC_previa" and previo) else Bandit()
    vista = aprendiz.copia()                       # lo que CADS tiene cargado
    lote_s = LOTE_DIAS_SIM * 86400
    pendientes = []                                # (t_etiqueta, brazo, x, score, monto, etiquetado)
    decisiones, brazos = [], []
    t0 = filas[0][0]
    lote_actual, lotes_desde_recarga = 0, 0
    for (t_ev, t_et, x, s, monto, etq, _real) in filas:
        lote = int((t_ev - t0) // lote_s)
        if lote != lote_actual:                    # cierre de lote(s): 3b aplica lo llegado, CADS recarga
            pendientes.sort(key=lambda q: q[0])
            limite = t0 + lote * lote_s
            while pendientes and pendientes[0][0] <= limite:
                _, br, xx, ss, mm, ee = pendientes.pop(0)
                if completa:
                    for i, u in enumerate(RS.UMBRALES):
                        aprendiz.actualizar(i, xx, calcular_reward(RS.decidir(ss, u), ee, mm))
                else:
                    aprendiz.actualizar(br, xx, calcular_reward(RS.decidir(ss, RS.UMBRALES[br]), ee, mm))
            lotes_desde_recarga += lote - lote_actual
            lote_actual = lote
            if lotes_desde_recarga >= cada:
                vista = aprendiz.copia()
                lotes_desde_recarga = 0
        br = fijo if fijo is not None else vista.elegir(x)
        brazos.append(br)
        decisiones.append(RS.decidir(s, RS.UMBRALES[br]))
        pendientes.append((t_et, br, x, s, monto, etq))
    if variante == "entrenar":                     # al final aplica todo lo pendiente
        for _, br, xx, ss, mm, ee in sorted(pendientes, key=lambda q: q[0]):
            for i, u in enumerate(RS.UMBRALES):
                aprendiz.actualizar(i, xx, calcular_reward(RS.decidir(ss, u), ee, mm))
    return decisiones, brazos, aprendiz


def metricas(filas, dec):
    real = np.array([f[6] for f in filas])
    d = np.array(dec)
    rw = sum(calcular_reward(dd, f[6], f[4]) for dd, f in zip(dec, filas))
    return {"reward_real": rw,
            "rec_bloq": 100 * np.mean(d[real] == "bloquear"), "fpr_bloq": 100 * np.mean(d[~real] == "bloquear"),
            "rec_br": 100 * np.mean(d[real] != "aprobar"), "fpr_br": 100 * np.mean(d[~real] != "aprobar"),
            "revision": 100 * np.mean(d == "revision_manual")}


VARIANTES = ["fijo_0.3", "fijo_0.5", "fijo_0.7", "actual", "A_recarga", "AB_completa", "ABC_previa"]


def main(dir_previo, dirs):
    modelo = MR.cargar(open(os.path.join(RAIZ, "docs", "modelo_fase4", RS.MODELO_BLOB_NAME), "rb").read(),
                       RS.MODELO_SHA256)
    print(f"experiencia previa: entrenando con {os.path.basename(dir_previo)} (informacion completa, horizonte completo)")
    _, _, previo = simular(preparar(dir_previo, modelo), "entrenar")
    res = {v: [] for v in VARIANTES}
    reparto = {v: [] for v in VARIANTES}
    for d in dirs:
        filas = preparar(d, modelo)
        linea = []
        for v in VARIANTES:
            dec, br, _ = simular(filas, v, previo)
            m = metricas(filas, dec)
            res[v].append(m)
            n = len(br)
            reparto[v].append([100 * br.count(i) / n for i in range(RS.N_BRAZOS)])
            linea.append(f"{v} {m['reward_real']:+.1f}")
        print(f"  {os.path.basename(d)}: {len(filas)} eventos | " + " | ".join(linea))
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        wilcoxon = None
    print(f"\n{len(dirs)} semillas x 182 dias. Media [min, max]; d = variante - fijo_0.5 pareado por semilla")
    base = [m["reward_real"] for m in res["fijo_0.5"]]
    for v in VARIANTES:
        rw = [m["reward_real"] for m in res[v]]
        dif = [a - b for a, b in zip(rw, base)]
        p = ""
        if wilcoxon and v != "fijo_0.5" and any(dif):
            p = f" p={wilcoxon(dif).pvalue:.3f}"
        brz = np.mean(reparto[v], axis=0)
        print(f"  {v:12s} reward {st.mean(rw):8.1f} [{min(rw):7.1f},{max(rw):7.1f}]  d {st.mean(dif):+7.1f}{p:9s}"
              f" | rec.bloq {st.mean(m['rec_bloq'] for m in res[v]):5.1f} FPR bloq {st.mean(m['fpr_bloq'] for m in res[v]):4.1f}"
              f" rec.b+r {st.mean(m['rec_br'] for m in res[v]):5.1f} FPR b+r {st.mean(m['fpr_br'] for m in res[v]):5.1f}"
              f" revision {st.mean(m['revision'] for m in res[v]):4.1f} | brazos % {brz[0]:.0f}/{brz[1]:.0f}/{brz[2]:.0f}")
    print("Comparaciones multiples: 6 contra fijo_0.5, sin correccion (informativo; Bonferroni: p < 0,008).")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
