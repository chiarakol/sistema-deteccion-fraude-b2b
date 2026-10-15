"""
Capa 2a - Features tabulares -- v3, adaptado al generador v2 por tipologias.

CAMBIOS v3:
  - Lee CONTEXTO_CAL_SCHEMA desde schema_eventos.py (antes estaba duplicado aqui y en capa2b).
  - Convierte las `senales` que publica CAL (dispositivo, horario, rafaga, documento, cuenta,
    atributos compartidos, paso rapido, proveedor nuevo) en flags booleanos de la relacion y los
    escribe en Redis junto con los flags anteriores. Todo con coalesce: un NULL es "senal ausente"
    (antes monto_anomalo_vs_historico y proveedor_poco_conectado quedaban NULL).
  - Checkpoint nuevo (capa2a-v3).
  - Los flags de Redis se guardan por RELACION y se sobrescriben (SET): ver LIMITACION CONOCIDA.
  - 5.2 (C2): cada valor lleva ts_contexto (tiempo simulado, epoch, del evento mas reciente de la
    ventana). La LIMITACION CONOCIDA de abajo quedo DESMENTIDA por la medicion: el desfase no
    es "de segundos" sino de lotes de 45-80 s reales (dias simulados a escala 3600), y podia
    meter contexto del futuro. Ahora CADS descarta todo contexto que no sea estrictamente
    anterior al evento (reglas_score.contexto_as_of).

(El resto del docstring de la version anterior se conserva debajo.)

Capa 2a - Features tabulares -- REESCRITO contra la salida real de CAL.

Entra:  eventos-contexto-cal  (salida de capa1_cal.py, ya con
        comprador_id/proveedor_id/grafo.*/relacion_historica.* reales)
Sale:   Redis Basic C0 (feature store), UNA ENTRADA POR RELACION
        (comprador_id, proveedor_id) -- ver "CORREGIDO" abajo.

DECISION DE COSTO (Opcion B):
  - Redis Basic C0 (~250MB, sin SLA, ~13 USD/mes) en vez de Cosmos DB
    (facturacion por RU/s, mas cara e impredecible para este volumen
    de tesis: ~20,000 eventos). C0 alcanza sin problema: cada feature
    row pesa <1KB y se expira a las 24h (ver TTL abajo), no se acumula.
  - Reutiliza el MISMO Databricks Job Cluster que capa1_cal.py (job
    separado, cluster compartido vía pool de instancias con
    autotermination) -- no se levanta Azure Stream Analytics ni un
    cluster dedicado para esta capa.

CORREGIDO -- la clave de Redis pasó de "features:2a:{event_id}" a
"features:2a:{comprador_id}:{proveedor_id}". Motivo: CAL agrega por
ventana y solo propaga UN event_id "representativo" por ventana
(first("event_id")) -- con la clave anterior, solo esa transacción
puntual encontraba su feature row en Redis; cualquier otra transacción
de la MISMA relación que cayera en la misma ventana (lo normal cuando
num_eventos_en_ventana > 1, sobre todo en las ventanas anchas de
riesgo alto) llegaba a CADS con features_2a = {} -- es decir, sin
enriquecimiento, aunque CAL sí lo había calculado.

Como el contenido de esta fila es información sobre LA RELACION
(comprador,proveedor), no sobre una transacción puntual, indexar por
esa pareja es lo correcto: cualquier evento de esa relación que CADS
procese después encuentra el mismo contexto, y cada actualización de
Capa 2a sobrescribe (no acumula) la clave, así que CADS siempre lee el
estado más reciente conocido de la relación.

LIMITACION CONOCIDA (documentar en la tesis, no es gratis): como CAL,
Capa 2a y CADS consumen sus respectivos Event Hubs de forma
independiente y con sus propios triggers (10s aquí, procesamiento
directo en CADS), es posible que CADS lea, para una transacción en el
instante t, el contexto de una ventana de CAL que cerró ligeramente
DESPUÉS de t (desfase de segundos, acotado por los intervalos de
trigger de ambos streams, nunca de minutos). Es una fuga hacia
adelante leve del CONTEXTO agregado (no de la etiqueta de fraude,
que nunca llega a este topic) -- medible empíricamente comparando
timestamp del evento vs. timestamp de la escritura en Redis que
terminó usando, y preferible al hueco de disponibilidad de ~7 minutos
que tendría la alternativa "sin fuga" (event_id en outputMode append).
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json, when, lit, coalesce
import redis
import json
import os
import sys
sys.path.append(os.environ["PIPELINE_SRC"])  # carpeta de codigo del entorno; la inyecta setup_databricks_job.sh
import entorno as ENV  # noqa: E402 -- falla si PIPELINE_ENTORNO falta (ver entorno.py)
import reglas_score as RS  # noqa: E402
from schema_eventos import CONTEXTO_CAL_SCHEMA  # noqa: E402

spark = SparkSession.builder.appName("Capa2a-FeaturesTabulares-v3").getOrCreate()

CONTEXTO_CAL_CONN_STR = dbutils.secrets.get(scope="fraude-b2b", key="capa2a-input-conn-str")  # Listen sobre eventos-contexto-cal
REDIS_HOST = dbutils.secrets.get(scope="fraude-b2b", key="redis-host")
REDIS_PASSWORD = dbutils.secrets.get(scope="fraude-b2b", key="redis-password")

eh_conf = {
    "eventhubs.connectionString": spark.sparkContext._jvm.org.apache.spark.eventhubs.EventHubsUtils.encrypt(
        CONTEXTO_CAL_CONN_STR
    )
}

# Schema de lo que CAL publica: CONTEXTO_CAL_SCHEMA (schema_eventos.py)

raw_stream = spark.readStream.format("eventhubs").options(**eh_conf).load()

contexto = (
    raw_stream
    .selectExpr("CAST(body AS STRING) as json")
    .select(from_json(col("json"), CONTEXTO_CAL_SCHEMA).alias("c"))
    .select("c.*")
)

# ------------------------------------------------------------------
# Features tabulares derivadas -- todas calculables por fila, sin UDF
# ------------------------------------------------------------------

def _flag(expr):
    """Booleano NULL-safe: NULL (campo o bloque ausente) equivale a False."""
    return coalesce(expr, lit(False))


features = (
    contexto
    .withColumn(
        "es_relacion_nueva",
        _flag(coalesce(col("relacion_historica.num_transacciones_previas"), lit(0)) == 0),
    )
    .withColumn("monto_anomalo_vs_historico", _flag(col("relacion_historica.desviacion_monto_categoria") > 2.0))
    .withColumn("proveedor_poco_conectado", _flag(col("grafo.grado_conectividad_proveedor") <= 1))
    .withColumn("forma_parte_de_ciclo", _flag(col("grafo.forma_parte_de_ciclo")))
    # senales publicadas por CAL (enteros 0/1, max por ventana)
    .withColumn("dispositivo_riesgo", _flag(col("senales.s_dispositivo_riesgo") == 1))
    .withColumn("fuera_horario", _flag(col("senales.s_fuera_horario") == 1))
    .withColumn("rafaga", _flag(col("senales.s_rafaga") == 1))
    .withColumn("documento_anomalo", _flag(col("senales.s_documento_anomalo") == 1))
    .withColumn("cuenta_sospechosa", _flag(col("senales.s_cuenta_sospechosa") == 1))
    .withColumn("atributos_compartidos", _flag(col("senales.s_atributos_compartidos") == 1))
    .withColumn("paso_rapido", _flag(col("senales.s_paso_rapido") == 1))
    .withColumn("proveedor_nuevo", _flag(col("senales.s_proveedor_nuevo") == 1))
    # 5.2: tiempo simulado del evento mas reciente de la ventana, en segundos epoch (cast en
    # Spark: no depende de la zona horaria del driver). CADS lo usa para la guardia as-of.
    .withColumn("ts_contexto", col("ts_max_ventana").cast("double"))
)

FLAGS = [
    "es_relacion_nueva", "monto_anomalo_vs_historico", "proveedor_poco_conectado", "forma_parte_de_ciclo",
    "dispositivo_riesgo", "fuera_horario", "rafaga", "documento_anomalo", "cuenta_sospechosa",
    "atributos_compartidos", "paso_rapido", "proveedor_nuevo",
]


def escribir_a_redis(batch_df, batch_id):
    """foreachBatch: escribe cada fila del micro-batch a Redis con TTL
    de 24h (Opcion B no necesita persistencia mas alla de la ventana
    de decision de CADS + reentrenamiento diario).

    CORREGIDO: la clave es "features:2a:{comprador_id}:{proveedor_id}"
    -- una por RELACION, no por event_id. Cada nueva fila de esa misma
    relación sobrescribe la anterior (SET, no acumula), así que Redis
    siempre tiene el contexto más reciente conocido, y CUALQUIER
    transacción de esa relación que CADS procese después la encuentra,
    no solo la que CAL eligió como "representativa" de una ventana."""
    filas = batch_df.collect()
    if not filas:
        return
    r = redis.Redis(host=REDIS_HOST, port=6380, password=REDIS_PASSWORD, ssl=True)
    # 5.11: la clave guarda las 2 versiones mas recientes (RS.combinar_versiones), no solo la ultima;
    # una relacion puede venir varias veces en el lote (ventanas de distinto largo segun el riesgo)
    nuevas_por_clave = {}
    for fila in filas:
        clave = ENV.clave_redis("features", "2a", fila['comprador_id'], fila['proveedor_id'])
        valor = {
            "comprador_id": fila["comprador_id"],
            "proveedor_id": fila["proveedor_id"],
            "categoria": fila["categoria"],
            "num_eventos_en_ventana": fila["num_eventos_en_ventana"],
            "monto_promedio_ventana": fila["monto_promedio_ventana"],
            "monto_max_ventana": fila["monto_max_ventana"],
            "riesgo_max_ventana": fila["riesgo_max_ventana"],
            RS.CLAVE_TS_CONTEXTO: fila["ts_contexto"],
        }
        for flag in FLAGS:
            valor[flag] = bool(fila[flag])
        nuevas_por_clave.setdefault(clave, []).append(valor)
    RS.escribir_versiones(r, nuevas_por_clave, ttl_seg=86400)  # TTL 24h REALES: solo higiene de
    # memoria; la expiracion con sentido (edad maxima en tiempo SIMULADO) la aplica CADS (5.6, reglas_score)


query = (
    features.writeStream
    .foreachBatch(escribir_a_redis)
    .option("checkpointLocation", ENV.checkpoint("capa2a-v3"))
    .trigger(processingTime="10 seconds")
    .start()
)

query.awaitTermination()
