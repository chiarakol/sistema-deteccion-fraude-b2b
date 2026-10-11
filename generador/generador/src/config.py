"""Configuracion del generador v2 (por tipologias). Todo se controla por
variables de entorno (ver .env.example). Ningun parametro de las secciones
de tipologias esta calibrado con datos reales: son hipotesis de diseno
(ver documento de especificacion, seccion 7) y deben reportarse con
analisis de sensibilidad."""
import os
from dataclasses import dataclass, field
from typing import Dict

from dotenv import load_dotenv

load_dotenv()

SCHEMA_VERSION = "2.0"

TIPOLOGIAS = [
    "toma_de_cuenta",              # T1
    "proveedor_fantasma",          # T2
    "anillo_colusion",             # T3
    "fraccionamiento_ordenes",     # T4
    "bust_out",                    # T5
    "factura_inflada_duplicada",   # T6
    "bec_datos_bancarios",         # T7
    "cadena_fondos_paso",          # T8
]

CODIGO_TIPOLOGIA = {
    "toma_de_cuenta": "T1", "proveedor_fantasma": "T2", "anillo_colusion": "T3",
    "fraccionamiento_ordenes": "T4", "bust_out": "T5", "factura_inflada_duplicada": "T6",
    "bec_datos_bancarios": "T7", "cadena_fondos_paso": "T8",
}

MEZCLA_DEFECTO = "T1:25,T2:10,T3:10,T4:15,T5:10,T6:15,T7:5,T8:10"


def _bool(name: str, fallback: bool) -> bool:
    v = os.getenv(name)
    return fallback if v is None else v.strip().lower() in ("true", "1", "si", "yes")


def _int(name: str, fallback: int) -> int:
    v = os.getenv(name)
    try:
        return fallback if v is None or v == "" else int(v)
    except ValueError:
        return fallback


def _float(name: str, fallback: float) -> float:
    v = os.getenv(name)
    try:
        return fallback if v is None or v == "" else float(v)
    except ValueError:
        return fallback


def parse_mezcla(texto: str) -> Dict[str, float]:
    """'T1:25,T2:10,...' -> {'toma_de_cuenta': 0.25, ...} (normalizada a 1)."""
    por_codigo = {}
    for par in texto.split(","):
        par = par.strip()
        if not par:
            continue
        k, v = par.split(":")
        por_codigo[k.strip().upper()] = float(v)
    inv = {c: n for n, c in CODIGO_TIPOLOGIA.items()}
    mezcla = {n: 0.0 for n in TIPOLOGIAS}
    for c, v in por_codigo.items():
        if c not in inv:
            raise ValueError(f"Codigo de tipologia desconocido en MEZCLA_TIPOLOGIAS: {c}")
        mezcla[inv[c]] = v
    total = sum(mezcla.values())
    if total <= 0:
        raise ValueError("MEZCLA_TIPOLOGIAS suma 0")
    return {k: v / total for k, v in mezcla.items()}


@dataclass
class EventHubConfig:
    connection_string: str = os.getenv("EVENT_HUB_CONNECTION_STRING", "")
    fully_qualified_namespace: str = os.getenv("EVENT_HUB_NAMESPACE", "")
    use_managed_identity: bool = _bool("USE_MANAGED_IDENTITY", False)
    features_hub_name: str = os.getenv("EVENT_HUB_NAME_FEATURES", "eventos-features")
    ground_truth_hub_name: str = os.getenv("EVENT_HUB_NAME_GROUND_TRUTH", "eventos-ground-truth")


@dataclass
class RelojConfig:
    # Fecha de inicio del tiempo simulado
    inicio_iso: str = os.getenv("SIM_START", "2026-01-01T00:00:00Z")
    # Segundos simulados por segundo real. 3600 = 1 s real equivale a 1 h simulada
    # (6 meses simulados ~ 73 min reales). Los jobs de Databricks deben usar
    # el MISMO valor (ver ESCALA_RELOJ en capa1_cal.py).
    escala: float = _float("RELOJ_ESCALA", 3600.0)
    # Segundos reales entre lotes publicados (modo en vivo)
    intervalo_seg: float = _float("GENERATOR_INTERVAL_SECONDS", 2.0)
    # Horizonte simulado en dias (0 = sin limite, solo modo en vivo)
    horizonte_dias: float = _float("HORIZONTE_DIAS", 182.0)
    # Dias simulados de calentamiento previo (no se emiten eventos)
    warmup_dias: float = _float("WARMUP_DIAS", 60.0)


@dataclass
class MundoConfig:
    num_compradores: int = _int("NUM_COMPRADORES", 2000)
    num_proveedores: int = _int("NUM_PROVEEDORES", 400)
    # proporcion de entidades hibridas (comprador y proveedor a la vez)
    pct_hibridas: float = _float("PCT_HIBRIDAS", 0.05)
    # intermediarios legitimos (distribuidores/plataformas) entre las hibridas
    pct_intermediarios_de_hibridas: float = _float("PCT_INTERMEDIARIOS", 0.08)
    # fraccion de empresas que pertenecen a un grupo empresarial legitimo
    pct_grupos: float = _float("PCT_GRUPOS", 0.06)
    # sesgo de preferential attachment al elegir proveedor nuevo
    alpha_pa: float = _float("PREFERENTIAL_ATTACHMENT_ALPHA", 0.6)
    # altas de empresas nuevas por mes (fraccion de la poblacion)
    churn_mensual: float = _float("ENTITY_CHURN_MENSUAL", 0.02)
    # probabilidad de que una hibrida compre a otra hibrida (ciclos legitimos)
    p_hibrida_a_hibrida: float = _float("P_HIBRIDA_A_HIBRIDA", 0.08)
    cycle_detection_max_hops: int = _int("CYCLE_DETECTION_MAX_HOPS", 6)
    monto_mediana_base: float = _float("MONTO_MEDIANA_BASE", 4500.0)
    monto_sigma_log: float = _float("MONTO_SIGMA_LOG", 0.65)
    velocity_window_minutes: int = _int("VELOCITY_WINDOW_MINUTES", 120)


@dataclass
class FraudeConfig:
    # Prevalencia objetivo de EVENTOS fraudulentos (reales) sobre el total.
    prevalencia: float = _float("PREVALENCIA", 0.01)
    mezcla: Dict[str, float] = field(
        default_factory=lambda: parse_mezcla(os.getenv("MEZCLA_TIPOLOGIAS", MEZCLA_DEFECTO))
    )
    # Minimo de campanas por tipologia a lo largo del horizonte (0 = solo por prevalencia).
    # Con 1 % de prevalencia y ~26 mil eventos, T2/T3/T5 resultan en 1-2 campanas: para
    # metricas por tipologia use MIN_CAMPANAS_TIPOLOGIA >= 5 o PREVALENCIA >= 0.02.
    min_campanas_tipologia: int = _int("MIN_CAMPANAS_TIPOLOGIA", 0)
    # Etiquetas: ruido (ver seccion 6.2 del documento)
    ruido_fn: float = _float("RUIDO_ETIQUETA_FN", 0.05)    # fraude que nunca se etiqueta
    ruido_fp: float = _float("RUIDO_ETIQUETA_FP", 0.005)   # legitimo etiquetado como fraude
    # Deriva controlada: probabilidades de senal de las campañas decaen a lo largo del tiempo
    # (el defraudador se adapta). 0 = sin deriva. Reduccion total al final del horizonte.
    deriva_intensidad: float = _float("DERIVA_INTENSIDAD", 0.0)
    # T1
    t1_p_dispositivo_nuevo: float = _float("T1_P_DISPOSITIVO_NUEVO", 0.85)  # variante credencial_robada
    t1_p_cambio_contacto: float = _float("T1_P_CAMBIO_CONTACTO", 0.50)
    t1_p_fuera_horario: float = _float("T1_P_FUERA_HORARIO", 0.50)
    # T2
    t2_p_complicidad: float = _float("T2_P_COMPLICIDAD", 0.35)
    t2_p_cuenta_compartida: float = _float("T2_P_CUENTA_COMPARTIDA", 0.40)
    # T3
    t3_p_atributo_compartido: float = _float("T3_P_ATRIBUTO_COMPARTIDO", 0.45)
    # T7
    t7_p_pais_distinto: float = _float("T7_P_PAIS_DISTINTO", 0.60)
    t7_p_fuera_horario: float = _float("T7_P_FUERA_HORARIO", 0.50)
    t7_p_verificacion_alterna: float = _float("T7_P_VERIFICACION", 0.20)


@dataclass
class GeneradorConfig:
    seed: int = _int("SEED", 42)
    # tasa media de eventos totales por hora simulada (compras + pagos + otros)
    eventos_por_hora_sim: float = _float("EVENTOS_POR_HORA_SIM", 5.0)
    # 0 = sin limite
    max_eventos: int = _int("MAX_EVENTOS", 0)
    # porcentaje (0..1) de compras legitimas que son "negativos duros" generados
    # a proposito (rafagas de reposicion, reposiciones periodicas, etc.)
    negativos_duros: float = _float("NEGATIVOS_DUROS", 0.02)


@dataclass
class Config:
    dry_run: bool = _bool("DRY_RUN", True)
    output_dir: str = os.getenv("OUTPUT_DIR", "output")
    event_hub: EventHubConfig = field(default_factory=EventHubConfig)
    reloj: RelojConfig = field(default_factory=RelojConfig)
    mundo: MundoConfig = field(default_factory=MundoConfig)
    fraude: FraudeConfig = field(default_factory=FraudeConfig)
    generador: GeneradorConfig = field(default_factory=GeneradorConfig)


def cargar_config() -> Config:
    return Config()


config = cargar_config()
