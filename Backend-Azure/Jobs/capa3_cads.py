"""
Capa 3 - CADS (Cost-Sensitive Adaptive Decision Service) -- v3, adaptado al generador v2.

CAMBIOS v3:
  - El score ya no depende SOLO del contexto de relacion que dejan 2a/2b en Redis (llega con el
    desfase de las ventanas de CAL y, en la PRIMERA transaccion de una relacion nueva, no existe
    todavia): ahora cada factor = senal del evento que se esta decidiendo (disponible al
    instante) O contexto de la relacion (2a/2b). La logica vive en reglas_score.py, compartida
    con el job de aprendizaje (3b) y con SHAP-lite, para que no se desincronicen.
  - 13 factores (v1: 5) que cubren las 8 tipologias: dispositivo/red, horario, rafaga,
    documento, cuenta destino, atributos compartidos, paso rapido de fondos, proveedor nuevo.
  - Contexto del bandit de dimension 8 con escalas comparables (log1p y [0,1]); v1 mezclaba el
    monto crudo (miles) con flags 0/1. Snapshot versionado: cads_bandit_v2.pkl.
  - La tabla Delta de decisiones guarda ahora timestamp_evento (TIEMPO SIMULADO) y una columna
    booleana por factor (la usa SHAP-lite y DTRO). Se escribe con mergeSchema.
  - 5.4 (C4): el sink Delta ya no es append puro: MERGE por event_id (delta_util.py), asi un
    lote reintentado no duplica filas. El hub eventos-decision-cads (sin consumidor) SI puede
    recibir duplicados en un reintento: declarado, no se corrige.
  - Checkpoint nuevo (capa3-cads-v3).

LIMITACION: `calcular_score` sigue siendo una heuristica con pesos fijos (placeholder explicito).
Reemplazarla por un modelo entrenado sigue siendo trabajo pendiente; solo cambia reglas_score.py.

(El resto del docstring de la version anterior se conserva debajo.)

Capa 3 - CADS (Cost-Sensitive Adaptive Decision Service) -- REESCRITO.

Fusiona por RELACION (comprador_id, proveedor_id) lo que Capa 2a y
Capa 2b ya dejaron en Redis (features:2a:{comprador_id}:{proveedor_id}
y features:2b:{comprador_id}:{proveedor_id} -- ver "CORREGIDO" abajo)
y decide con un bandit contextual (LinUCB) que umbral de corte usar
sobre el score de riesgo -- no es un `if score > 0.5` fijo.

Por que lee de eventos-features otra vez (con su propia
Authorization Rule, Listen-only) en vez de un tercer hub: para tener
el evento_id, monto y timestamp de disparo sin esperar a que CAL
termine de ventanear -- CADS necesita reaccionar rapido a CADA
transaccion individual, no al agregado de ventana.

CORREGIDO -- el lookup en Redis pasó de
"features:2a/2b:{event_id}" a "features:2a/2b:{comprador_id}:
{proveedor_id}". Motivo: Capa 2a/2b indexan por relación, no por
event_id individual (CAL solo propaga UN event_id "representativo" por
ventana agregada, así que indexar por event_id dejaba sin
enriquecimiento a la mayoría de eventos de una relación -- ver
capa2a_features_tabulares.py para el detalle completo). Con esta
clave, CUALQUIER evento de esa relación que llegue aquí encuentra el
contexto más reciente calculado por 2a/2b, no solo el evento que CAL
eligió como representativo.

LIMITACION CONOCIDA (documentar en la tesis): como CAL/2a/2b y CADS
consumen sus Event Hubs de forma independiente, es posible que el
contexto leído aquí para una transacción en el instante t provenga de
una ventana de CAL que cerró ligeramente DESPUÉS de t (desfase de
segundos, acotado por los intervalos de trigger de los streams
involucrados). No es fuga de la etiqueta de fraude (que nunca llega a
este topic, ver eventos-ground-truth), es un desfase leve del CONTEXTO
agregado -- medible empíricamente comparando el timestamp del evento
vs. el timestamp de la escritura en Redis que terminó usando.

ALCANCE: score de riesgo heuristico (placeholder explicito, ver
seccion 3) porque todavia no existe un modelo entrenado. Capa 4/DTRO
(capa4_dtro.py) YA EXISTE pero en su version minima viable solo mide
drift y alerta -- no reentrena ni reemplaza este score. Cuando exista
un modelo entrenado, solo se reemplaza la funcion
`calcular_score_riesgo`, el resto (fusion + bandit) no cambia.

SINK PERSISTENTE (completa el flujo, ver Cuarta/Segunda Observacion):
cada decision se escribe tambien en una tabla Delta
(`ENV.delta("decisiones_cads")`), ademas de publicarse en
eventos-decision-cads. Sin esto, la salida de CADS (y por extension,
todo lo que 2a/2b calcularon para llegar hasta aqui) desaparecia con
la retencion de 1 dia de Event Hub Basic y el TTL de 24h de Redis --
no quedaba ningun registro con el que reportar metricas de la tesis,
ni con el que Capa 4 (DTRO) o Capa 5 (SHAP-lite) pudieran trabajar.

DECISION DE COSTO (independiente de A/B):
  - Mismo Redis Basic C0 (un solo feature store para las 3 capas
    anteriores, cero costo adicional).
  - El bandit LinUCB mantiene sus matrices (A, b por brazo) en memoria
    del driver -- no se usa Azure ML Online Endpoint (facturado por
    hora) para algo que es una regresion lineal de pocas dimensiones.

PERSISTENCIA DE ESTADO Y APRENDIZAJE (actualizado -- el job de
aprendizaje del bandit YA EXISTE, ver capa3b_aprendizaje_bandit.py):
  _A/_b se restauran desde Blob Storage al arrancar (mismo patron que
  GESF, misma cuenta -- `snapshots/cads_bandit.pkl`) y se VUELVEN A
  RECARGAR cada RECARGAR_BANDIT_CADA_N_BATCHES micro-batches mientras
  el job corre, para ir incorporando lo que capa3b_aprendizaje_bandit.py
  vaya aprendiendo del ground truth real, sin tener que reiniciar CADS.

  IMPORTANTE -- CADS YA NO ESCRIBE el snapshot del bandit (a diferencia
  de una version anterior de este archivo): el UNICO escritor de
  `cads_bandit.pkl` es capa3b_aprendizaje_bandit.py. Si CADS tambien
  escribiera, sus corridas periodicas pisarian con la matriz identidad
  sin cambios cualquier actualizacion real que el job de aprendizaje
  hubiera guardado mientras tanto -- CADS es puramente LECTOR de este
  estado, el job de aprendizaje es el unico DUEÑO/escritor.
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json, to_json, struct, lit, current_timestamp
from pyspark.sql.types import (StructType, StructField, StringType, DoubleType, BooleanType,
                               IntegerType, TimestampType, ArrayType)
from azure.storage.blob import BlobServiceClient
from azure.core.exceptions import ResourceNotFoundError, ResourceExistsError
import numpy as np
import redis
import json
import pickle
import os
import sys
sys.path.append(os.environ["PIPELINE_SRC"])  # carpeta de codigo del entorno; la inyecta setup_databricks_job.sh
import entorno as ENV  # noqa: E402 -- falla si PIPELINE_ENTORNO falta (ver entorno.py)
from schema_eventos import EVENTO_FEATURES_SCHEMA  # noqa: E402
import reglas_score as RS  # noqa: E402
from delta_util import insertar_sin_duplicados  # noqa: E402 -- 5.4: sink idempotente por event_id

# Sink persistente en Delta -- ver "SINK PERSISTENTE" en el docstring
DELTA_DECISIONES_PATH = ENV.delta("decisiones_cads")

spark = SparkSession.builder.appName("Capa3-CADS-v3").getOrCreate()

CADS_INPUT_CONN_STR = dbutils.secrets.get(scope="fraude-b2b", key="cads-input-conn-str")   # Listen sobre eventos-features
CADS_OUTPUT_CONN_STR = dbutils.secrets.get(scope="fraude-b2b", key="cads-output-conn-str")  # Send sobre eventos-decision-cads
REDIS_HOST = dbutils.secrets.get(scope="fraude-b2b", key="redis-host")
REDIS_PASSWORD = dbutils.secrets.get(scope="fraude-b2b", key="redis-password")
# Misma cuenta de Blob Storage que usa capa2b_gesf.py -- unico componente
# de estado que sobrevive entre sesiones de prueba
BLOB_CONN_STR = dbutils.secrets.get(scope="fraude-b2b", key="blob-storage-conn-str")
BLOB_CONTAINER = ENV.BLOB_CONTAINER
BLOB_BANDIT_NAME = ENV.blob(RS.BLOB_BANDIT_NAME)   # {entorno}/cads_bandit_v2.pkl

eh_conf_input = {
    "eventhubs.connectionString": spark.sparkContext._jvm.org.apache.spark.eventhubs.EventHubsUtils.encrypt(
        CADS_INPUT_CONN_STR
    )
}
eh_conf_output = {
    "eventhubs.connectionString": spark.sparkContext._jvm.org.apache.spark.eventhubs.EventHubsUtils.encrypt(
        CADS_OUTPUT_CONN_STR
    )
}

raw_stream = spark.readStream.format("eventhubs").options(**eh_conf_input).load()

eventos = (
    raw_stream
    .selectExpr("CAST(body AS STRING) as json")
    .select(from_json(col("json"), EVENTO_FEATURES_SCHEMA).alias("e"))
    .select("e.*")   # evento completo: las senales del propio evento se evaluan en procesar_batch_cads
)

# ------------------------------------------------------------------
# 1. Bandit contextual LinUCB -- 3 brazos: umbral conservador (0.3),
#    medio (0.5), estricto (0.7). El contexto es un vector de las
#    features fusionadas (2a + 2b).
# ------------------------------------------------------------------

N_BRAZOS = RS.N_BRAZOS
UMBRALES = RS.UMBRALES
DIM_CONTEXTO = RS.DIM_CONTEXTO  # 8, ver reglas_score.construir_contexto
ALPHA = 1.0  # exploracion, LinUCB estandar


def _contenedor_snapshots():
    servicio = BlobServiceClient.from_connection_string(BLOB_CONN_STR)
    contenedor = servicio.get_container_client(BLOB_CONTAINER)
    try:
        contenedor.create_container()
    except ResourceExistsError:
        pass
    return contenedor


def _cargar_estado_bandit():
    """Restaura A/b desde Blob Storage. Se llama al arrancar el job Y
    periodicamente durante la corrida (ver RECARGAR_BANDIT_CADA_N_BATCHES)
    para incorporar lo que capa3b_aprendizaje_bandit.py haya actualizado.
    CADS NUNCA escribe este blob -- solo lo lee (ver docstring del modulo)."""
    try:
        datos = _contenedor_snapshots().download_blob(BLOB_BANDIT_NAME).readall()
        estado = pickle.loads(datos)
        return estado["A"], estado["b"]
    except ResourceNotFoundError:
        print("[CADS] Sin snapshot previo de bandit en Blob -- arrancando con prior neutro")
        return (
            [np.identity(DIM_CONTEXTO) for _ in range(N_BRAZOS)],
            [np.zeros(DIM_CONTEXTO) for _ in range(N_BRAZOS)],
        )


_A, _b = _cargar_estado_bandit()
print("[CADS] Bandit inicial cargado desde Blob (o prior neutro si no habia snapshot)")
_BATCHES_DESDE_ULTIMA_RECARGA = {"contador": 0}
RECARGAR_BANDIT_CADA_N_BATCHES = 20  # misma cadencia que el snapshot de capa2b_gesf.py


def elegir_umbral(contexto_vec):
    mejores_scores = []
    for i in range(N_BRAZOS):
        A_inv = np.linalg.inv(_A[i])
        theta = A_inv @ _b[i]
        media = theta @ contexto_vec
        incertidumbre = ALPHA * np.sqrt(contexto_vec @ A_inv @ contexto_vec)
        mejores_scores.append(media + incertidumbre)
    brazo_elegido = int(np.argmax(mejores_scores))
    return brazo_elegido, UMBRALES[brazo_elegido]


SCHEMA_DECISION = StructType([
    StructField("event_id", StringType()), StructField("comprador_id", StringType()),
    StructField("proveedor_id", StringType()), StructField("score_riesgo", DoubleType()),
    StructField("umbral_usado", DoubleType()), StructField("decision", StringType()),
])
SCHEMA_DELTA_DECISIONES = StructType([
    StructField("event_id", StringType()), StructField("comprador_id", StringType()),
    StructField("proveedor_id", StringType()), StructField("monto", DoubleType()),
    StructField("event_type", StringType()), StructField("timestamp_evento", TimestampType()),
    *[StructField(f, BooleanType()) for f in RS.FACTORES],
    StructField("score_riesgo", DoubleType()), StructField("umbral_usado", DoubleType()),
    StructField("brazo", IntegerType()), StructField("decision", StringType()),
    StructField("contexto", ArrayType(DoubleType())),
])


def procesar_batch_cads(batch_df, batch_id):
    global _A, _b
    filas = batch_df.collect()
    if not filas:
        return

    r = redis.Redis(host=REDIS_HOST, port=6380, password=REDIS_PASSWORD, ssl=True)
    decisiones = []
    filas_delta = []

    for fila in filas:
        evento = fila.asDict(recursive=True)
        # lookup por relacion (comprador_id, proveedor_id), no por event_id -- ver docstring
        raw_2a = r.get(ENV.clave_redis("features", "2a", fila['comprador_id'], fila['proveedor_id']))
        raw_2b = r.get(ENV.clave_redis("features", "2b", fila['comprador_id'], fila['proveedor_id']))
        features_2a = json.loads(raw_2a) if raw_2a else {}
        features_2b = json.loads(raw_2b) if raw_2b else {}

        factores = RS.calcular_factores(evento, features_2a, features_2b)
        score = RS.calcular_score(factores)
        n_activos = sum(1 for v in factores.values() if v)
        contexto_vec = np.array(RS.construir_contexto(features_2a, features_2b, float(fila["monto"]), n_activos, score))

        brazo, umbral = elegir_umbral(contexto_vec)
        decision = RS.decidir(score, umbral)

        # Decision pendiente para cuando llegue el ground truth (la lee y la borra capa3b). La clave
        # SIGUE siendo por event_id a proposito: el aprendizaje cruza ESTA transaccion con SU etiqueta.
        # Fase 4.2 (A3): se agrega 'monto' -- GROUND_TRUTH_SCHEMA no lo lleva (por diseno, es la
        # frontera anti-fuga: ground truth es solo etiqueta), asi que es la unica forma de que
        # capa3b_aprendizaje_bandit.py pueda calcular un reward cost-sensitive respecto al monto
        # sin inventar un segundo hub ni tocar el contrato de ground truth.
        r.set(
            ENV.clave_redis("pendiente", "cads", fila['event_id']),
            json.dumps({"brazo": brazo, "contexto": contexto_vec.tolist(), "score": score,
                       "monto": float(fila["monto"])}),
            ex=604800,  # 7 dias reales
        )

        decisiones.append((fila["event_id"], fila["comprador_id"], fila["proveedor_id"],
                           float(score), float(umbral), decision))

        # Fila para el sink Delta: senales de entrada + tiempo simulado del evento
        filas_delta.append((
            fila["event_id"], fila["comprador_id"], fila["proveedor_id"], float(fila["monto"]),
            fila["event_type"], fila["timestamp"],
            *[bool(factores[f]) for f in RS.FACTORES],
            float(score), float(umbral), int(brazo), decision, [float(x) for x in contexto_vec],
        ))

    if not decisiones:
        return

    # Schemas EXPLICITOS (como en capa3b): con inferencia, un lote que mezclaba score 0 (int) y
    # 0.15 (float) tumbo el stream en 5.1-E (CANNOT_MERGE_TYPE); un lote con una columna toda en
    # NULL tampoco se podria inferir.
    df_decision = spark.createDataFrame(decisiones, SCHEMA_DECISION)

    salida = df_decision.select(to_json(struct(*SCHEMA_DECISION.fieldNames())).alias("body"))
    (
        salida.write
        .format("eventhubs")
        .options(**eh_conf_output)
        .save()
    )

    # Sink persistente en Delta -- ver "SINK PERSISTENTE" en el docstring.
    # Sin esto, la salida de CADS (y de 2a/2b detras de ella) desaparecia
    # con la retencion de 1 dia de Event Hub Basic / TTL 24h de Redis.
    df_delta = (
        spark.createDataFrame(filas_delta, SCHEMA_DELTA_DECISIONES)
        .withColumn("timestamp_decision", current_timestamp())
    )
    insertar_sin_duplicados(spark, df_delta, DELTA_DECISIONES_PATH)

    # Recarga periodica de A/b desde Blob (CADS es solo LECTOR, ver
    # docstring del modulo) -- incorpora lo que capa3b_aprendizaje_bandit.py
    # haya actualizado con ground truth real desde la ultima recarga.
    _BATCHES_DESDE_ULTIMA_RECARGA["contador"] += 1
    if _BATCHES_DESDE_ULTIMA_RECARGA["contador"] >= RECARGAR_BANDIT_CADA_N_BATCHES:
        _A, _b = _cargar_estado_bandit()
        print("[CADS] Bandit recargado desde Blob (posible actualizacion del job de aprendizaje)")
        _BATCHES_DESDE_ULTIMA_RECARGA["contador"] = 0


query = (
    eventos.writeStream
    .foreachBatch(procesar_batch_cads)
    .option("checkpointLocation", ENV.checkpoint("capa3-cads-v3"))
    .trigger(processingTime="10 seconds")
    .start()
)

query.awaitTermination()
