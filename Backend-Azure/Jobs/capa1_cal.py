"""
Capa 1 - CAL (Context Assembly Layer) -- v3, adaptado al generador v2 por tipologias.

Cambios respecto a la version anterior (v2):
  1. BUG CORREGIDO: riesgo_preliminar_expr() no usaba coalesce. Con campos NULL (p. ej.
     grafo.* o relacion_historica.* ausentes) la suma daba NULL y el evento NO entraba en
     ninguno de los tres filtros por rango de riesgo (>=3, 1-2, 0): se descartaba en silencio.
     Ahora cada termino va envuelto en coalesce(..., 0/False).
  2. Ventanas y watermark alineados con el TIEMPO SIMULADO. El `timestamp` del evento es tiempo
     simulado (el generador v2 avanza RELOJ_ESCALA s simulados por s real; defecto 3600 = 1 s real
     equivale a 1 h simulada). Antes las ventanas de 30 s / 2 min / 5 min se aplicaban sobre ese
     eje y, con el reloj acelerado, casi nunca agrupaban mas de un evento. Las duraciones siguen
     definidas en segundos REALES y se convierten con ESCALA_RELOJ (variable de entorno
     RELOJ_ESCALA; DEBE coincidir con la del generador).
  3. Nuevas senales por familia (dispositivo, horario, rafaga, documento, cuenta, atributos
     compartidos, paso rapido de fondos, proveedor nuevo), todas con coalesce, agregadas con max
     por ventana y publicadas en `senales`. Capa 2a las convierte en flags.
  4. `grafo` de salida se reconstruye con agregados (max) en vez de first(): el primer evento de
     la ventana no necesariamente es el que cierra el ciclo.
  5. Checkpoint nuevo (cal-v3): el estado de agregacion cambio de esquema; reutilizar el
     checkpoint anterior hace fallar el stream.

Fase 5, items 5.2 y 5.3 (docs/roadmap_correccion.md, hallazgos C2 y C3):
  6. Las VENTANAS se definen en horas de TIEMPO SIMULADO (VENTANA_HORAS_SIM), ya no como
     "segundos reales x RELOJ_ESCALA": antes, cambiar la escala del reloj cambiaba lo que mide
     el detector. Valores = los que salian con escala 3600 (30 h / 120 h / 300 h): a 3600 nada
     cambia. El WATERMARK si sigue en segundos reales x escala: tolera atraso de ENTREGA (red,
     lotes), que se mide en tiempo real. RELOJ_ESCALA sigue siendo obligatoria por eso.
  7. Cada ventana publica ts_max_ventana (tiempo simulado de su evento mas reciente). CADS usa
     el contexto solo si es estrictamente anterior al evento que decide (reglas_score.
     contexto_as_of): sin esto, un desfase real entre streams podia meter eventos del futuro.
  8. first() (no determinista: depende del orden de llegada al micro-lote) se reemplaza por
     max_by(..., (timestamp, event_id)): relacion_historica, categoria y event_id salen del
     evento MAS RECIENTE de la ventana (la vista mas actual de la relacion), con desempate fijo.
  9. Checkpoint nuevo (cal-v4): la agregacion cambio de esquema.
 10. Metricas del stream en Delta (ENV.delta("metricas_cal")): filas de entrada, filas
     descartadas por el watermark y duracion de cada micro-lote (para decidir con datos si hace
     falta partition_key en el productor). Si escribirlas falla, se avisa y CAL sigue.

Fase 5, item 5.10: una sola lectura del hub. Antes habia tres ramas (una window() por nivel de
riesgo) unidas con unionByName y cada rama leia eventos-features por separado (12330 filas de
entrada para 4110 eventos en 5.2). Ahora la ventana se asigna por fila y la agregacion vive en
cal_ventanas.py (la prueba con Spark importa ese mismo codigo). Watermark sobre el fin de la
ventana; ver cal_ventanas.py. Checkpoint nuevo (cal-v5). Contrato de salida sin cambios.

Entra:  eventos-features        (Event Hub Basic, entrada unica del generador)
Sale:   eventos-contexto-cal    (Event Hub Basic, mismo namespace)

DECISION DE COSTO (Opcion A, sin cambios): un solo cluster por job, sin Stream Analytics, una
Authorization Rule por hub en el secret scope "fraude-b2b".
"""

import os
import sys

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, from_json, struct, to_json, coalesce, lit, abs as spark_abs,
)
from pyspark.sql.types import StructType, StructField, LongType, StringType

sys.path.append(os.environ["PIPELINE_SRC"])  # carpeta de codigo del entorno; la inyecta setup_databricks_job.sh
import entorno as ENV  # noqa: E402 -- falla si PIPELINE_ENTORNO falta (ver entorno.py)
from schema_eventos import EVENTO_FEATURES_SCHEMA  # noqa: E402
from delta_util import insertar_sin_duplicados  # noqa: E402
from metricas_stream import COLUMNAS as COLUMNAS_METRICAS, filas_de_progreso  # noqa: E402
from cal_ventanas import agregar_contexto, asignar_ventana, margen_watermark  # noqa: E402

spark = SparkSession.builder.appName("CAL-AdaptiveWindow-v3").getOrCreate()

# Segundos simulados por segundo real. DEBE ser igual a RELOJ_ESCALA del generador (CLAUDE.md §3):
# si no, las ventanas de CAL caen en otra escala de tiempo simulado sin que nada falle.
# setup_databricks_job.sh la inyecta en el cluster (spark_env_vars). Antes habia un default
# silencioso de 3600 aqui; ahora, sin la variable o con un valor invalido, CAL no arranca.
def _leer_escala_reloj() -> float:
    valor = os.environ.get("RELOJ_ESCALA")
    try:
        escala = float(valor)
    except (TypeError, ValueError):
        raise RuntimeError(f"RELOJ_ESCALA={valor!r} falta o no es numerica: la inyecta "
                           f"setup_databricks_job.sh y debe ser igual a la del generador.") from None
    if escala <= 0:
        raise RuntimeError(f"RELOJ_ESCALA={escala} debe ser > 0.")
    return escala


ESCALA_RELOJ = _leer_escala_reloj()


# Ventanas (horas simuladas) y watermark (atraso real tolerado): ver cal_ventanas.py.


# ------------------------------------------------------------------
# 1. Conexion -- credenciales aisladas por hub, mismo secret scope
# ------------------------------------------------------------------

CAL_INPUT_CONN_STR = dbutils.secrets.get(scope="fraude-b2b", key="cal-input-conn-str")   # Listen sobre eventos-features
CAL_OUTPUT_CONN_STR = dbutils.secrets.get(scope="fraude-b2b", key="cal-output-conn-str")  # Send sobre eventos-contexto-cal

eh_conf_input = {
    "eventhubs.connectionString": spark.sparkContext._jvm.org.apache.spark.eventhubs.EventHubsUtils.encrypt(
        CAL_INPUT_CONN_STR
    )
}
eh_conf_output = {
    "eventhubs.connectionString": spark.sparkContext._jvm.org.apache.spark.eventhubs.EventHubsUtils.encrypt(
        CAL_OUTPUT_CONN_STR
    )
}

# ------------------------------------------------------------------
# 2. Lectura y parseo contra el schema v2
# ------------------------------------------------------------------

raw_stream = (
    spark.readStream.format("eventhubs").options(**eh_conf_input).load()
)

eventos = (
    raw_stream
    .selectExpr("CAST(body AS STRING) as json", "enqueuedTime")
    .select(
        from_json(col("json"), EVENTO_FEATURES_SCHEMA).alias("e"),
        col("enqueuedTime"),
    )
    .select("e.*", "enqueuedTime")
)

# ------------------------------------------------------------------
# 3. Senales por evento (todas con coalesce: un NULL equivale a "senal ausente")
# ------------------------------------------------------------------


def _b(expr):
    """Booleano NULL-safe -> 0/1 entero."""
    return coalesce(expr, lit(False)).cast("int")


def senales_evento_cols():
    return {
        "s_dispositivo_riesgo": _b(
            (col("dispositivo.dispositivo_reconocido") == lit(False))
            | (col("dispositivo.red_conexion") == lit("anonimizada"))
        ),
        "s_fuera_horario": _b(col("contexto_temporal.es_horario_habitual") == lit(False)),
        "s_rafaga": _b(col("comportamiento.transacciones_recientes_comprador") >= 3),
        "s_documento_anomalo": _b(
            ((col("event_type") == lit("compra")) & (col("documento.tiene_oc_asociada") == lit(False)))
            | (spark_abs(col("documento.diferencia_pct_factura_oc")) > 8.0)
            | (col("documento.similitud_factura_max_30d") >= 0.9)
        ),
        "s_cuenta_sospechosa": _b(
            (col("proveedor.dias_desde_cambio_cuenta_destino") <= 14.0)
            | (col("geo.pais_cuenta_destino") != col("geo.pais_proveedor"))
            | (col("proveedor.cuenta_compartida_n") >= 1)
        ),
        "s_atributos_compartidos": _b(col("grafo.atributos_compartidos_n") >= 1),
        "s_paso_rapido": _b(
            (col("comportamiento.razon_salida_entrada_24h") >= 0.9)
            & (col("comportamiento.horas_desde_ultima_entrada") <= 24.0)
        ),
        "s_proveedor_nuevo": _b(col("proveedor.antiguedad_dias") < 90.0),
    }


# ------------------------------------------------------------------
# 4. Riesgo preliminar -- heuristica liviana, SIN UDF, NULL-safe
#    CAL solo decide el tamano de ventana; no duplica el trabajo de GESF ni del generador.
# ------------------------------------------------------------------

def riesgo_preliminar_expr():
    ciclo = coalesce(col("grafo.forma_parte_de_ciclo"), lit(False)).cast("int")
    monto_anomalo = coalesce(col("relacion_historica.desviacion_monto_categoria") > 2, lit(False)).cast("int")
    poco_conectado = coalesce(col("grafo.grado_conectividad_proveedor") <= 1, lit(False)).cast("int")
    return (
        ciclo * 3
        + monto_anomalo * 2
        + poco_conectado
        + col("s_cuenta_sospechosa") * 2
        + col("s_dispositivo_riesgo")
        + col("s_documento_anomalo")
        + col("s_paso_rapido")
        + col("s_atributos_compartidos")
    )


eventos_con_senales = eventos
for nombre, expr in senales_evento_cols().items():
    eventos_con_senales = eventos_con_senales.withColumn(nombre, expr)

eventos_con_riesgo = eventos_con_senales.withColumn("riesgo_preliminar", riesgo_preliminar_expr())

# Ventana adaptativa por fila: riesgo alto (>=3) -> ancha; medio (1-2) -> media; bajo (0) -> corta.
# 5.10: UNA sola rama (antes tres ramas unidas, cada una con su propia lectura del hub).
eventos_ventaneados = asignar_ventana(eventos_con_riesgo).withWatermark(
    "ventana_fin", margen_watermark(ESCALA_RELOJ))

# ------------------------------------------------------------------
# 5. Agregacion por (comprador_id, proveedor_id, ventana) -- correlaciona la RELACION
#    (cal_ventanas.agregar_contexto; 5.3: max_by en vez de first())
# ------------------------------------------------------------------

contexto = agregar_contexto(eventos_ventaneados)

# ------------------------------------------------------------------
# 6. Salida -- eventos-contexto-cal (schema = CONTEXTO_CAL_SCHEMA de schema_eventos.py)
# ------------------------------------------------------------------

salida = contexto.select(
    to_json(struct(
        col("event_id_representativo").alias("event_id"),
        col("comprador_id"),
        col("proveedor_id"),
        col("categoria"),
        col("num_eventos_en_ventana"),
        col("monto_promedio_ventana"),
        col("monto_max_ventana"),
        col("riesgo_max_ventana"),
        struct(
            col("g_grado_comprador").alias("grado_conectividad_comprador"),
            col("g_grado_proveedor").alias("grado_conectividad_proveedor"),
            (col("g_ciclo") > 0).alias("forma_parte_de_ciclo"),
            col("g_longitud_ciclo").alias("longitud_ciclo_detectado"),
            col("g_reciprocidad").alias("reciprocidad"),
            col("g_atributos").alias("atributos_compartidos_n"),
        ).alias("grafo"),
        col("relacion_historica"),
        struct(
            col("s_dispositivo_riesgo"), col("s_fuera_horario"), col("s_rafaga"),
            col("s_documento_anomalo"), col("s_cuenta_sospechosa"), col("s_atributos_compartidos"),
            col("s_paso_rapido"), col("s_proveedor_nuevo"),
        ).alias("senales"),
        col("ts_max_ventana"),
    )).alias("body")
)

query = (
    salida.writeStream
    .format("eventhubs")
    .options(**eh_conf_output)
    .option("checkpointLocation", ENV.checkpoint("cal-v5"))
    .outputMode("update")
    .trigger(processingTime="10 seconds")
    .start()
)

# ------------------------------------------------------------------
# 7. Metricas del stream (5.2) -- solo observacion, no cambian la salida
# ------------------------------------------------------------------

DELTA_METRICAS_CAL_PATH = ENV.delta("metricas_cal")
SCHEMA_METRICAS_CAL = StructType([
    StructField("batch_id", LongType()), StructField("momento_real", StringType()),
    StructField("filas_entrada", LongType()), StructField("filas_descartadas_watermark", LongType()),
    StructField("duracion_ms", LongType()), StructField("watermark", StringType()),
])
assert tuple(SCHEMA_METRICAS_CAL.fieldNames()) == COLUMNAS_METRICAS, "metricas_stream.COLUMNAS desincronizado"
_lotes_registrados = set()


def _volcar_metricas():
    """Pasa a Delta los micro-lotes de recentProgress todavia no registrados (MERGE por
    batch_id: repetir no duplica). Un fallo aqui se avisa y no detiene CAL."""
    filas = filas_de_progreso(query.recentProgress, _lotes_registrados)
    if not filas:
        return
    try:
        insertar_sin_duplicados(spark, spark.createDataFrame(filas, SCHEMA_METRICAS_CAL),
                                DELTA_METRICAS_CAL_PATH, clave="batch_id")
        _lotes_registrados.update(f[0] for f in filas)
    except Exception as err:  # noqa: BLE001 -- la metrica nunca debe tumbar el pipeline
        print(f"[CAL] aviso: no se pudieron guardar metricas del stream: {err}")


# awaitTermination(timeout) relanza la excepcion si el stream fallo: CAL sigue fallando igual que antes.
while not query.awaitTermination(60):
    _volcar_metricas()
_volcar_metricas()
