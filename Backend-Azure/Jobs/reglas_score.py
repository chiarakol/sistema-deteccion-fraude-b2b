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
BLOB_BANDIT_NAME = "cads_bandit_v2.pkl"   # nombre BASE: CADS y 3b lo prefijan con ENV.blob() (entorno.py)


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
