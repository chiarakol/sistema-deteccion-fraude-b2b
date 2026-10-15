"""
reglas_score.py -- NUEVO. Logica compartida de la heuristica de riesgo (placeholder explicito
hasta que exista un modelo entrenado) y de la politica de decision del bandit.

Motivo: en v1 los pesos del score estaban escritos DOS veces (calcular_score_riesgo en
capa3_cads.py y PESOS en capa5_shap_lite.py) y las constantes del bandit (N_BRAZOS, UMBRALES,
DIM_CONTEXTO) TRES veces (CADS, aprendizaje 3b). Cualquier desincronizacion rompia en silencio la
descomposicion aditiva o la actualizacion LinUCB. Ahora CADS, 3b y SHAP-lite importan este modulo.

Se sube junto con los capa*.py (setup_databricks_job.sh importa el directorio plano completo).
Python puro: se puede probar sin Spark (ver pruebas_jobs.py).
"""
from typing import Any, Dict, Tuple

# ----------------------------------------------------------------------
# Bandit (deben coincidir en CADS y en el job de aprendizaje)
# ----------------------------------------------------------------------
N_BRAZOS = 3
UMBRALES = [0.3, 0.5, 0.7]
DIM_CONTEXTO = 8   # ver construir_contexto()
MARGEN_REVISION = 0.15

# Snapshots versionados: la dimension del contexto cambio (6 -> 8) y el mundo simulado es otro;
# un snapshot v1 haria fallar np.linalg o mezclaria aprendizaje de otro generador.
# v3 (4.1b): DIM_CONTEXTO sigue en 8, pero el score que entra al contexto y a la decision ahora es
# la probabilidad del modelo, no la heuristica: lo aprendido con v2 no aplica.
BLOB_BANDIT_NAME = "cads_bandit_v3.pkl"   # nombre BASE: CADS y 3b lo prefijan con ENV.blob() (entorno.py)

# 4.1b: con un bandit SIN informacion (prior neutro, o etiquetas que todavia no llegaron: en las
# corridas de Fase 5 la mayoria llega en la rafaga final) los tres brazos empatan exacto y
# np.argmax elegia SIEMPRE el brazo 0 (umbral 0,3) -- un efecto del desempate, no una decision.
# Con el score del modelo ese umbral bloquea ~21 % de los legitimos (seed 2026, 14 d, no vista;
# 0,5: 7 %; 0,7: 2 %). Decision del usuario (15 oct): sin informacion, el brazo del medio.
BRAZO_SIN_INFORMACION = 1


def elegir_brazo(puntajes) -> int:
    """argmax de LinUCB; en empate exacto gana BRAZO_SIN_INFORMACION si esta entre los empatados,
    si no el de menor indice (el comportamiento de argmax)."""
    mejor = max(puntajes)
    empatados = [i for i, p in enumerate(puntajes) if p == mejor]
    return BRAZO_SIN_INFORMACION if BRAZO_SIN_INFORMACION in empatados else empatados[0]


# ----------------------------------------------------------------------
# Modelo de riesgo (4.1b): el score de CADS es la probabilidad del modelo v3 (4.1a), evaluado con
# modelo_riesgo.py desde su export portable. La huella fija el artefacto exacto: CADS no arranca con
# otro. calcular_score (abajo) sigue existiendo: es la heuristica, que CADS guarda aparte
# (score_heuristica) para comparar en la misma corrida y que usan 3b/SHAP-lite/DTRO via factores.
# ----------------------------------------------------------------------
MODELO_VERSION = "v3"
MODELO_BLOB_NAME = "modelo_riesgo_v3_portable.json"   # nombre BASE (ENV.blob); lo sube setup_databricks_job.sh
MODELO_SHA256 = "39e4c05c9758dd3ad0f372eeb432bee96d3f73542bf077a42f43f8f2c9fe736f"


def decidir(score: float, umbral: float) -> str:
    return "bloquear" if score >= umbral else ("revision_manual" if score >= umbral - MARGEN_REVISION else "aprobar")


# ----------------------------------------------------------------------
# Factores del score: peso fijo, (nombre de columna en Delta, clave en features 2a / senal)
# El orden importa (se usa para las columnas de Delta y de explicaciones).
# ----------------------------------------------------------------------
FACTORES: Dict[str, float] = {
    "monto_anomalo_vs_historico": 0.15,
    "proveedor_poco_conectado": 0.10,
    "forma_parte_de_ciclo_2a": 0.10,
    "forma_parte_de_ciclo_2b": 0.10,
    "es_relacion_nueva": 0.05,
    "dispositivo_riesgo": 0.15,
    "fuera_horario": 0.05,
    "rafaga": 0.10,
    "documento_anomalo": 0.15,
    "cuenta_sospechosa": 0.20,
    "atributos_compartidos": 0.10,
    "paso_rapido": 0.15,
    "proveedor_nuevo": 0.05,
}
PESOS = FACTORES
# Factores que Capa 2a calcula (a nivel de RELACION, via CAL) y que CADS tambien puede calcular
# instantaneamente sobre el evento que esta decidiendo.
SENALES_DE_EVENTO = [
    "dispositivo_riesgo", "fuera_horario", "rafaga", "documento_anomalo",
    "cuenta_sospechosa", "atributos_compartidos", "paso_rapido", "proveedor_nuevo",
]


def _g(d: Any, *ruta, defecto=None):
    """Acceso seguro a dicts anidados (los bloques y campos pueden venir NULL)."""
    for k in ruta:
        if d is None:
            return defecto
        d = d.get(k) if isinstance(d, dict) else None
    return defecto if d is None else d


def senales_evento(e: Dict[str, Any]) -> Dict[str, bool]:
    """Las 8 senales calculadas sobre UN evento (misma definicion que capa1_cal.py)."""
    tipo = e.get("event_type")
    return {
        "dispositivo_riesgo": (_g(e, "dispositivo", "dispositivo_reconocido", defecto=True) is False)
        or _g(e, "dispositivo", "red_conexion") == "anonimizada",
        "fuera_horario": _g(e, "contexto_temporal", "es_horario_habitual", defecto=True) is False,
        "rafaga": _g(e, "comportamiento", "transacciones_recientes_comprador", defecto=0) >= 3,
        "documento_anomalo": (tipo == "compra" and _g(e, "documento", "tiene_oc_asociada", defecto=True) is False)
        or abs(_g(e, "documento", "diferencia_pct_factura_oc", defecto=0.0)) > 8.0
        or _g(e, "documento", "similitud_factura_max_30d", defecto=0.0) >= 0.9,
        "cuenta_sospechosa": _g(e, "proveedor", "dias_desde_cambio_cuenta_destino", defecto=1e9) <= 14.0
        or (_g(e, "geo", "pais_cuenta_destino") is not None
            and _g(e, "geo", "pais_cuenta_destino") != _g(e, "geo", "pais_proveedor"))
        or _g(e, "proveedor", "cuenta_compartida_n", defecto=0) >= 1,
        "atributos_compartidos": _g(e, "grafo", "atributos_compartidos_n", defecto=0) >= 1,
        "paso_rapido": _g(e, "comportamiento", "razon_salida_entrada_24h", defecto=0.0) >= 0.9
        and _g(e, "comportamiento", "horas_desde_ultima_entrada", defecto=1e9) <= 24.0,
        "proveedor_nuevo": _g(e, "proveedor", "antiguedad_dias", defecto=1e9) < 90.0,
    }


# ----------------------------------------------------------------------
# Contexto "as-of" (Fase 5, 5.2, hallazgo C2). CADS lee de Redis el contexto que 2a/2b dejaron
# para la relacion; cuando lo lee depende del ritmo REAL de cada stream, y con RELOJ_ESCALA=3600
# un minuto real son 2,5 dias simulados. Medido (docs/validacion_fase5/5_2_desfase_cal.txt): dos
# corridas del mismo dataset difirieron en 4,1 % de las decisiones, y nada impedia que CADS
# usara una ventana con eventos POSTERIORES al que decide. CAL publica ahora el tiempo simulado
# del evento mas reciente de la ventana (ts_max_ventana); 2a/2b lo guardan bajo CLAVE_TS_CONTEXTO
# (segundos epoch) y CADS solo usa el contexto si es ESTRICTAMENTE anterior al evento (ni
# futuro ni el propio evento). El atraso sigue existiendo (como en cualquier sistema real); la
# informacion del futuro, no.
# ----------------------------------------------------------------------
CLAVE_TS_CONTEXTO = "ts_contexto"

# 5.6 (C7): edad MAXIMA del contexto, en horas SIMULADAS. Las claves 2a/2b duran 24 h REALES en
# Redis (~10 anios simulados a escala 3600): dentro de una corrida nada expiraba y un evento podia
# heredar flags (rafaga, dispositivo...) de una ventana de hace meses (medido, 182 dias: edad p90
# 845 h, max 4236 h). La expiracion con sentido se hace aqui, en tiempo simulado (no depende de la
# escala ni del atraso real); el TTL de Redis queda solo como higiene de memoria.
# 300 h = la ventana mas larga de CAL (cal_ventanas.VENTANA_HORAS_SIM["alto"]; pruebas_jobs.py
# verifica que coincidan): un contexto mas viejo describe una ventana que el propio diseno ya no
# considera reciente. HIPOTESIS DE DISENO, no calibrada (CLAUDE.md #4.7); sensibilidad en
# docs/validacion_fase5/5_6_edad_contexto.txt (10 semillas x 182 dias, pareado contra "sin
# limite": FPR de bloquear -1,9 pt, recall de bloquear -1,3 pt, recall de bloquear+revision -0,2 pt).
EDAD_MAX_CONTEXTO_H_SIM = 300

# Motivos de descarte (columna ctx_2a/2b_motivo en Delta)
MOTIVO_FUTURO_O_PROPIO = "futuro_o_propio"
MOTIVO_SIN_MARCA = "sin_marca"
MOTIVO_VIEJO = "viejo"


def contexto_as_of(features: Dict[str, Any], ts_evento: Any) -> Tuple[Dict[str, Any], Any, bool, Any]:
    """(features utilizables, desfase en s simulados = ts_contexto - ts_evento, descartado, motivo).
    Sin valor en Redis: ({}, None, False, None). Se descarta (motivo):
      - MOTIVO_SIN_MARCA: valor sin marca de tiempo (formato anterior a 5.2) o evento sin
        timestamp -- no se puede probar que no venga del futuro;
      - MOTIVO_FUTURO_O_PROPIO: desfase >= 0, incluye el propio evento o posteriores (5.2);
      - MOTIVO_VIEJO: mas viejo que EDAD_MAX_CONTEXTO_H_SIM (5.6).
    Desfase < 0 y dentro de la edad maxima: se usa."""
    if not features:
        return {}, None, False, None
    ts_ctx = features.get(CLAVE_TS_CONTEXTO)
    if ts_ctx is None or ts_evento is None:
        return {}, None, True, MOTIVO_SIN_MARCA
    desfase = float(ts_ctx) - float(ts_evento)
    if desfase >= 0:
        return {}, desfase, True, MOTIVO_FUTURO_O_PROPIO
    if -desfase > EDAD_MAX_CONTEXTO_H_SIM * 3600.0:
        return {}, desfase, True, MOTIVO_VIEJO
    return features, desfase, False, None


# ----------------------------------------------------------------------
# Version previa del contexto (5.11). Redis guardaba solo la ULTIMA ventana de cada relacion; si
# CAL/2a iban por delante de CADS, esa ultima ya incluia el evento que se decide, la guardia la
# descartaba (bien) y CADS se quedaba SIN contexto aunque hubiera existido uno anterior valido.
# Cuanto pasaba eso dependia del ritmo de los streams: CADS uso el 74 % del contexto valido en 5.2
# y el 39 % en 5.6, mismo dataset (docs/validacion_fase5/costo_guardia_version_previa.txt).
# Ahora 2a/2b guardan en la MISMA clave las N_VERSIONES_CONTEXTO versiones mas recientes y CADS
# elige la mas reciente que pase contexto_as_of. CADS no espera nada (sigue con una lectura).
# Formato del valor: {CLAVE_VERSIONES: [mas_reciente, previa]}; cada version es el dict de
# siempre, con su CLAVE_TS_CONTEXTO. Un valor sin CLAVE_VERSIONES (formato anterior) se lee como
# una sola version.
# ----------------------------------------------------------------------
CLAVE_VERSIONES = "versiones"
N_VERSIONES_CONTEXTO = 2
VERSION_ACTUAL = "actual"     # columna ctx_2a/2b_version en Delta: que version se uso (NULL: ninguna)
VERSION_PREVIA = "previa"
_NOMBRES_VERSION = (VERSION_ACTUAL, VERSION_PREVIA)


def versiones_de_valor(valor: Any) -> list:
    """Versiones guardadas en un valor de Redis ya decodificado (mas reciente primero)."""
    if not valor:
        return []
    if CLAVE_VERSIONES in valor:
        return [v for v in valor[CLAVE_VERSIONES] if v]
    return [valor]   # formato anterior a 5.11: una sola version


def _orden_version(v: Dict[str, Any]):
    # Orden TOTAL que no depende del orden de llegada (como 5.3 en CAL): primero las versiones con
    # marca de tiempo, por ts_contexto; desempate por el contenido serializado (dos ventanas de
    # CAL de distinto largo pueden terminar en el mismo evento y tener el mismo ts_contexto).
    import json
    ts = v.get(CLAVE_TS_CONTEXTO)
    return (ts is not None, float(ts) if ts is not None else 0.0, json.dumps(v, sort_keys=True))


def combinar_versiones(valor_previo: Any, nuevas: list) -> Dict[str, Any]:
    """Valor nuevo para Redis: las N_VERSIONES_CONTEXTO versiones mas recientes entre lo guardado
    y las filas nuevas del lote, con a lo sumo UNA por ts_contexto (si no, la "previa" podria ser
    del mismo instante que la actual y caer siempre con ella en la guardia). El resultado no
    depende del orden de las filas en el lote, y re-aplicar el mismo lote (reintento de
    foreachBatch) deja el mismo valor."""
    candidatas = sorted(versiones_de_valor(valor_previo) + [v for v in nuevas if v],
                        key=_orden_version, reverse=True)
    elegidas, ts_vistos = [], set()
    for v in candidatas:
        ts = v.get(CLAVE_TS_CONTEXTO)
        clave_ts = float(ts) if ts is not None else None
        if clave_ts in ts_vistos:
            continue
        ts_vistos.add(clave_ts)
        elegidas.append(v)
        if len(elegidas) == N_VERSIONES_CONTEXTO:
            break
    return {CLAVE_VERSIONES: elegidas}


def escribir_versiones(r: Any, nuevas_por_clave: Dict[str, list], ttl_seg: int) -> None:
    """Escritura de 2a/2b (5.11): DOS idas a Redis por lote, sin importar cuantas claves -- un MGET
    de las claves del lote y un pipeline de SET. Cada clave tiene un solo escritor (el stream 2a o
    el 2b, cuyos lotes son secuenciales), asi que leer-y-escribir no compite con nadie. `r` es el
    cliente redis (se recibe para poder probarlo sin Redis)."""
    import json
    claves = list(nuevas_por_clave)
    if not claves:
        return
    previos = r.mget(claves)
    pipe = r.pipeline()
    for clave, previo in zip(claves, previos):
        valor = combinar_versiones(json.loads(previo) if previo else None, nuevas_por_clave[clave])
        pipe.set(clave, json.dumps(valor), ex=ttl_seg)
    pipe.execute()


def elegir_contexto(valor: Any, ts_evento: Any) -> Tuple[Dict[str, Any], Any, bool, Any, Any]:
    """contexto_as_of sobre la version mas reciente que pase la guardia (5.11).
    Devuelve (features, desfase, descartado, motivo, version): version = VERSION_ACTUAL/PREVIA
    si se uso alguna; si ninguna pasa, el resultado de la ACTUAL (su desfase y motivo, comparables
    con las corridas anteriores a 5.11) y version None. Sin valor: ({}, None, False, None, None)."""
    versiones = versiones_de_valor(valor)
    if not versiones:
        return {}, None, False, None, None
    resultados = [contexto_as_of(v, ts_evento) for v in versiones[:N_VERSIONES_CONTEXTO]]
    for nombre, (features, desfase, descartado, motivo) in zip(_NOMBRES_VERSION, resultados):
        if not descartado:
            return features, desfase, descartado, motivo, nombre
    return (*resultados[0], None)


def calcular_factores(evento: Dict[str, Any], features_2a: Dict[str, Any], features_2b: Dict[str, Any]) -> Dict[str, bool]:
    """Valor booleano de cada factor = senal del evento actual O contexto de la relacion (2a/2b).
    El evento actual esta disponible al instante; el contexto de CAL/2a/2b llega con el desfase
    de ventana (ver docstring de capa2a). Combinar ambos evita decidir 'a ciegas' en la primera
    transaccion de una relacion nueva."""
    f2a, f2b = features_2a or {}, features_2b or {}
    ev = senales_evento(evento or {})
    desv = _g(evento, "relacion_historica", "desviacion_monto_categoria", defecto=0.0)
    previas = _g(evento, "relacion_historica", "num_transacciones_previas", defecto=0)
    grado = _g(evento, "grafo", "grado_conectividad_proveedor", defecto=99)
    ciclo = _g(evento, "grafo", "forma_parte_de_ciclo", defecto=False)
    return {
        "monto_anomalo_vs_historico": bool(f2a.get("monto_anomalo_vs_historico")) or desv > 2.0,
        "proveedor_poco_conectado": bool(f2a.get("proveedor_poco_conectado")) or grado <= 1,
        "forma_parte_de_ciclo_2a": bool(f2a.get("forma_parte_de_ciclo")) or bool(ciclo),
        "forma_parte_de_ciclo_2b": bool(f2b.get("forma_parte_de_ciclo")),
        "es_relacion_nueva": bool(f2a.get("es_relacion_nueva")) or previas == 0,
        **{k: bool(ev[k]) or bool(f2a.get(k)) for k in SENALES_DE_EVENTO},
    }


def calcular_score(factores: Dict[str, bool]) -> float:
    # float() explicito: sin factores activos, sum() de nada es el ENTERO 0 y min(0, 1.0) lo
    # devuelve tal cual. En 5.1-E eso mezclo int y float en un mismo lote de CADS y Spark no pudo
    # inferir el tipo (CANNOT_MERGE_TYPE DoubleType/LongType): el stream de CADS murio.
    return float(min(sum(p for f, p in FACTORES.items() if factores.get(f)), 1.0))


def descomponer(factores: Dict[str, bool]) -> Tuple[Dict[str, float], float]:
    """Descomposicion aditiva EXACTA del score. Si la suma cruda excede 1.0 las contribuciones
    se reescalan proporcionalmente para seguir sumando el score final capado."""
    contrib = {f: (p if factores.get(f) else 0.0) for f, p in FACTORES.items()}
    crudo = sum(contrib.values())
    final = min(crudo, 1.0)
    if crudo > 1.0:
        k = final / crudo
        contrib = {f: c * k for f, c in contrib.items()}
    return contrib, final


def construir_contexto(features_2a: Dict[str, Any], features_2b: Dict[str, Any], monto: float,
                       n_factores_activos: int, score: float):
    """Vector de contexto del bandit (DIM_CONTEXTO = 8). Escalas comparables (log1p / [0,1]):
    en v1 el monto crudo (miles) dominaba la regresion lineal de LinUCB frente a flags 0/1."""
    import math
    f2a, f2b = features_2a or {}, features_2b or {}
    return [
        math.log1p(f2a.get("num_eventos_en_ventana") or 0),
        math.log1p(f2a.get("monto_promedio_ventana") or 0.0),
        min(float(f2a.get("riesgo_max_ventana") or 0), 15.0) / 15.0,
        math.log1p(max(monto, 0.0)),
        math.log1p(f2b.get("grado_conectividad_proveedor") or 0),
        float(bool(f2b.get("forma_parte_de_ciclo"))),
        n_factores_activos / float(len(FACTORES)),
        float(score),
    ]
