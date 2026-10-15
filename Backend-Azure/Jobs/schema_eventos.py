"""
Schema compartido v2 -- replica features_event_schema.json / ground_truth_schema.json
del generador v2 por tipologias (b2b-event-generator-py, SCHEMA_VERSION 2.0).

Es la unica fuente de verdad del contrato de datos para todas las capas.

CAMBIOS RESPECTO A LA VERSION ANTERIOR (v1):
  - Un solo esquema para todos los eventos: se elimino `event_source` y los bloques que solo
    existian segun la fuente (ieee_cis / paysim / b2b_graph). Todos los bloques viajan en todos
    los eventos; los campos que no aplican a un tipo de evento vienen en NULL por razones del
    negocio (p. ej. `saldo` en una compra, `relacion_historica.*` en una relacion nueva).
  - `dispositivo` ahora coincide con lo que el generador emite (tipo_dispositivo,
    dispositivo_reconocido, red_conexion, autenticacion_reforzada, cambio_contacto_reciente).
    En v1 este bloque declaraba device_fingerprint/ip_address/es_dispositivo_nuevo/
    es_ip_alto_riesgo, campos que el generador nunca emitio: from_json los dejaba siempre en NULL.
  - `comportamiento` y `contexto_temporal` alineados con el generador (se quito
    velocidad_transacciones_1h; se agrego es_horario_habitual).
  - Bloques nuevos: `proveedor`; campos nuevos en documento/grafo/relacion_historica/
    comportamiento/geo (ver features_event_schema.json del generador).
  - `timestamp` es tiempo SIMULADO (no el instante de ingestion).
  - Ground truth con retraso y ruido: `es_fraude_etiquetado` (lo que el sistema llega a saber) vs
    `es_fraude_real` (solo analisis), mas tipologia/variante/campana/fase.

IMPORTANTE: todo objeto anidado puede venir NULL y todo campo puede venir NULL. Las capas deben
usar coalesce()/getField() con valor por defecto, nunca asumir presencia (ver riesgo_preliminar
en capa1_cal.py: sin coalesce, un NULL elimina el evento al filtrar por rango de riesgo).
"""

from pyspark.sql.types import (
    StructType, StructField, StringType, DoubleType,
    BooleanType, IntegerType, TimestampType,
)

SCHEMA_VERSION = "2.0"

relacion_historica_schema = StructType([
    StructField("fecha_primera_transaccion", TimestampType(), True),
    StructField("num_transacciones_previas", IntegerType(), True),
    StructField("dias_desde_ultima_transaccion", DoubleType(), True),
    StructField("monto_promedio_historico", DoubleType(), True),
    StructField("desviacion_monto_categoria", DoubleType(), True),
    StructField("limite_credito", DoubleType(), True),
    StructField("utilizacion_credito", DoubleType(), True),
    StructField("dias_atraso_acumulado", DoubleType(), True),
])

documento_schema = StructType([
    StructField("numero_orden_compra", StringType(), True),
    StructField("numero_factura", StringType(), True),
    StructField("tiene_oc_asociada", BooleanType(), True),
    StructField("monto_oc", DoubleType(), True),
    StructField("diferencia_pct_factura_oc", DoubleType(), True),
    StructField("similitud_factura_max_30d", DoubleType(), True),
    StructField("razon_monto_limite_aprobacion", DoubleType(), True),
])

grafo_schema = StructType([
    StructField("grado_conectividad_comprador", IntegerType(), True),
    StructField("grado_conectividad_proveedor", IntegerType(), True),
    StructField("forma_parte_de_ciclo", BooleanType(), True),
    StructField("longitud_ciclo_detectado", IntegerType(), True),
    StructField("reciprocidad", DoubleType(), True),
    StructField("atributos_compartidos_n", IntegerType(), True),
])

dispositivo_schema = StructType([
    StructField("tipo_dispositivo", StringType(), True),        # mobile | desktop | tablet | integracion
    StructField("dispositivo_reconocido", BooleanType(), True),
    StructField("red_conexion", StringType(), True),            # corporativa | vpn | residencial | movil | anonimizada
    StructField("autenticacion_reforzada", BooleanType(), True),
    StructField("cambio_contacto_reciente", BooleanType(), True),
])

comportamiento_schema = StructType([
    StructField("transacciones_recientes_comprador", IntegerType(), True),
    StructField("proveedores_distintos_30d", IntegerType(), True),
    StructField("ordenes_mismo_proveedor_72h", IntegerType(), True),
    StructField("suma_vs_limite_72h", DoubleType(), True),
    StructField("razon_salida_entrada_24h", DoubleType(), True),
    StructField("horas_desde_ultima_entrada", DoubleType(), True),
])

proveedor_schema = StructType([
    StructField("antiguedad_dias", DoubleType(), True),
    StructField("compradores_distintos", IntegerType(), True),
    StructField("cuenta_compartida_n", IntegerType(), True),
    StructField("dias_desde_cambio_cuenta_destino", DoubleType(), True),
])

contexto_temporal_schema = StructType([
    StructField("hora_del_dia", IntegerType(), True),
    StructField("es_fin_de_semana", BooleanType(), True),
    StructField("es_horario_habitual", BooleanType(), True),
])

geo_schema = StructType([
    StructField("pais_comprador", StringType(), True),
    StructField("pais_proveedor", StringType(), True),
    StructField("pais_cuenta_destino", StringType(), True),
])

saldo_schema = StructType([
    StructField("saldo_origen_antes", DoubleType(), True),
    StructField("saldo_origen_despues", DoubleType(), True),
    StructField("saldo_destino_antes", DoubleType(), True),
    StructField("saldo_destino_despues", DoubleType(), True),
])

# ---------------------------------------------------------------
# Evento de features (lo que llega por "eventos-features"; consumidores directos: CAL y CADS)
# ---------------------------------------------------------------

EVENTO_FEATURES_SCHEMA = StructType([
    StructField("event_id", StringType(), False),
    StructField("schema_version", StringType(), True),
    StructField("event_type", StringType(), False),    # compra | pago | transferencia | cambio_datos_bancarios
    StructField("timestamp", TimestampType(), False),  # tiempo SIMULADO
    StructField("comprador_id", StringType(), False),
    StructField("proveedor_id", StringType(), False),
    StructField("cuenta_origen_id", StringType(), True),
    StructField("cuenta_destino_id", StringType(), True),
    StructField("monto", DoubleType(), False),
    StructField("moneda", StringType(), True),
    StructField("categoria", StringType(), True),
    StructField("canal", StringType(), True),
    StructField("metodo_pago", StringType(), True),
    StructField("relacion_historica", relacion_historica_schema, True),
    StructField("documento", documento_schema, True),
    StructField("grafo", grafo_schema, True),
    StructField("dispositivo", dispositivo_schema, True),
    StructField("comportamiento", comportamiento_schema, True),
    StructField("proveedor", proveedor_schema, True),
    StructField("contexto_temporal", contexto_temporal_schema, True),
    StructField("geo", geo_schema, True),
    StructField("saldo", saldo_schema, True),
])

# ---------------------------------------------------------------
# Ground truth (retraso + ruido). Se une por event_id SOLO para entrenamiento/evaluacion offline y
# para el feedback del bandit de CADS -- nunca hacia adentro del pipeline online.
# ---------------------------------------------------------------

GROUND_TRUTH_SCHEMA = StructType([
    StructField("event_id", StringType(), False),
    StructField("schema_version", StringType(), True),
    StructField("timestamp_evento", TimestampType(), True),
    StructField("timestamp_etiqueta", TimestampType(), True),
    StructField("es_fraude_real", BooleanType(), True),
    StructField("es_fraude_etiquetado", BooleanType(), True),
    StructField("tipologia", StringType(), True),
    StructField("variante", StringType(), True),
    StructField("campana_id", StringType(), True),
    StructField("fase_campana", StringType(), True),
])

# ---------------------------------------------------------------
# Salida de CAL (eventos-contexto-cal): lo leen Capa 2a y Capa 2b. Un solo schema compartido
# (antes estaba duplicado en capa2a y capa2b).
# ---------------------------------------------------------------

SENALES_SCHEMA = StructType([
    StructField("s_dispositivo_riesgo", IntegerType(), True),
    StructField("s_fuera_horario", IntegerType(), True),
    StructField("s_rafaga", IntegerType(), True),
    StructField("s_documento_anomalo", IntegerType(), True),
    StructField("s_cuenta_sospechosa", IntegerType(), True),
    StructField("s_atributos_compartidos", IntegerType(), True),
    StructField("s_paso_rapido", IntegerType(), True),
    StructField("s_proveedor_nuevo", IntegerType(), True),
])

CONTEXTO_CAL_SCHEMA = StructType([
    StructField("event_id", StringType(), False),
    StructField("comprador_id", StringType(), False),
    StructField("proveedor_id", StringType(), False),
    StructField("categoria", StringType(), True),
    StructField("num_eventos_en_ventana", IntegerType(), True),
    StructField("monto_promedio_ventana", DoubleType(), True),
    StructField("monto_max_ventana", DoubleType(), True),
    StructField("riesgo_max_ventana", IntegerType(), True),
    StructField("grafo", grafo_schema, True),
    StructField("relacion_historica", relacion_historica_schema, True),
    StructField("senales", SENALES_SCHEMA, True),
    # 5.2: tiempo SIMULADO del evento mas reciente de la ventana. 2a/2b lo guardan en Redis y
    # CADS descarta el contexto si no es estrictamente anterior al evento que decide
    # (reglas_score.contexto_as_of). Nullable: un mensaje anterior a 5.2 llega sin el campo.
    StructField("ts_max_ventana", TimestampType(), True),
])
