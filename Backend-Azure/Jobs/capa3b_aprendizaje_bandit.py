"""
[v3 - generador por tipologias] CAMBIOS RESPECTO A v1:
  - El ground truth v2 trae DOS etiquetas: `es_fraude_etiquetado` (la que vería un analista,
    con retraso y ruido: ES LA UNICA QUE ALIMENTA EL APRENDIZAJE) y `es_fraude_real` (verdad
    oculta; solo se usa para evaluar, columna reward_real, nunca para actualizar A/b).
  - Se persisten tipologia, variante, campana_id, fase_campana y timestamps de evento/etiqueta
    para calcular recall por tipologia (capa4) y latencia de etiquetado.
  - Constantes del bandit importadas de reglas_score (antes duplicadas); blob cads_bandit_v2.pkl;
    contexto de 8 dimensiones; checkpoint nuevo.
  - La fase de construccion de T5 (bust-out) es NO fraude en es_fraude_real: es intencional.
  - 5.4 (C4): orden de cada lote = (1) MERGE en Delta por event_id (delta_util.py, idempotente),
    (2) guardar el bandit en Blob, (3) recien entonces borrar los `pendiente:cads` de Redis. Antes
    se borraban dentro del bucle, ANTES de escribir: si el lote fallaba y Spark lo reintentaba,
    esos eventos volvian como huerfanos falsos y su fila nunca llegaba a Delta. Residual
    declarado: si falla entre (2) y (3), el reintento hace que el bandit aprenda dos veces de
    los eventos de ESE lote (Delta no se duplica). Una etiqueta repetida dentro del mismo lote se
    procesa una sola vez.

Capa 3b - Aprendizaje del bandit de CADS -- CIERRA EL CICLO DE
RETROALIMENTACION que faltaba (Segunda Observacion de Avance, punto de
mitigacion #2: "Construir el job de aprendizaje del bandit... Sin esto,
la persistencia de _A/_b no tiene nada real que persistir aparte del
prior neutro").

Sin este job, `capa3_cads.py` explora con LinUCB pero nunca actualiza
sus matrices -- el bandit "decide" pero no "aprende". Este job es la
mitad que faltaba: lee el ground truth real que el generador YA publica
(b2b-event-generator-py/src/producer/eventhub_producer.py, destino
"ground_truth" -- esa mitad del generador ya estaba lista, lo que
faltaba era el consumidor) y lo cruza con la decision que CADS dejo
pendiente en Redis para actualizar el bandit con una recompensa
cost-sensitive real.

Entra:  eventos-ground-truth (Event Hub Basic, reactivado -- ver
        Tercera Observacion de Avance y Infra_1.sh
        seccion 2.4). Unico consumidor: el sistema de deteccion (CAL/
        2a/2b/CADS) NUNCA debe leer este hub (anti data-leakage).
Cruza:  `pendiente:cads:{event_id}` en Redis (lo escribe capa3_cads.py
        con brazo/contexto/score al momento de decidir).
Sale:   actualiza `_A`/`_b` de LinUCB y los sube a Blob Storage
        (`snapshots/cads_bandit.pkl`, MISMA cuenta/blob que lee
        capa3_cads.py) -- este job es el UNICO escritor de ese blob.
        Ademas escribe cada evaluacion a la tabla Delta
        `ENV.delta("decisiones_evaluadas")`, el dataset con el que se
        calculan las metricas de la tesis (precision/recall, regret
        acumulado del bandit -- indicador OE2-I3 del Acta).

DISEÑO DEL REWARD (cost-sensitive, ver MATRIZ_RECOMPENSA abajo): no es
un simple 1/0 de acierto -- penaliza distinto un falso negativo (fraude
aprobado, el peor caso) que un falso positivo (cliente legitimo
bloqueado, tambien costoso pero menos), y da credito parcial a
"revision_manual" en ambos sentidos. Esta es una decision de diseño
citable en el capitulo de metodologia: el nombre "Cost-Sensitive
Adaptive Decision Service" (CADS) exige precisamente esto -- un reward
simetrico (1 si acierta, 0 si no) no seria "cost-sensitive".

POR QUE ESTE JOB ES EL UNICO ESCRITOR DEL BANDIT: capa3_cads.py y este
job corren como Jobs de Spark separados (no comparten memoria). Si
ambos escribieran `cads_bandit.pkl`, el snapshot periodico de CADS
(que nunca cambia _A/_b por si solo) pisaria cualquier actualizacion
real que este job hubiera guardado. Por eso capa3_cads.py solo LEE
(y recarga periodicamente para ir incorporando lo que este job aprende
sin tener que reiniciarse).

DECISION DE COSTO (igual que el resto del pipeline, Opcion A):
  - Mismo Redis Basic C0 y misma cuenta de Blob Storage que ya usan
    GESF y CADS -- cero infraestructura nueva mas alla del hub de
    ground truth (marginal, ver Tercera Observacion de Avance).
  - Streaming continuo sobre el mismo patron de job cluster efimero
    que las otras 5 capas.
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json, current_timestamp
from pyspark.sql.types import (StructType, StructField, StringType, BooleanType, TimestampType,
                               IntegerType, DoubleType)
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
from schema_eventos import GROUND_TRUTH_SCHEMA  # noqa: E402
import reglas_score as RS  # noqa: E402
from delta_util import insertar_sin_duplicados  # noqa: E402 -- 5.4: sink idempotente por event_id

spark = SparkSession.builder.appName("Capa3b-AprendizajeBandit").getOrCreate()

APRENDIZAJE_INPUT_CONN_STR = dbutils.secrets.get(scope="fraude-b2b", key="aprendizaje-input-conn-str")  # Listen sobre eventos-ground-truth
REDIS_HOST = dbutils.secrets.get(scope="fraude-b2b", key="redis-host")
REDIS_PASSWORD = dbutils.secrets.get(scope="fraude-b2b", key="redis-password")
BLOB_CONN_STR = dbutils.secrets.get(scope="fraude-b2b", key="blob-storage-conn-str")
BLOB_CONTAINER = ENV.BLOB_CONTAINER
BLOB_BANDIT_NAME = ENV.blob(RS.BLOB_BANDIT_NAME)
DELTA_EVALUADAS_PATH = ENV.delta("decisiones_evaluadas")

eh_conf = {
    "eventhubs.connectionString": spark.sparkContext._jvm.org.apache.spark.eventhubs.EventHubsUtils.encrypt(
        APRENDIZAJE_INPUT_CONN_STR
    )
}

# Mismos brazos/umbrales/dimension que capa3_cads.py -- deben coincidir
# exactamente, porque este job reinterpreta el `brazo` que CADS guardo
# en Redis para poder recalcular que decision tomo
N_BRAZOS = RS.N_BRAZOS
UMBRALES = RS.UMBRALES
DIM_CONTEXTO = RS.DIM_CONTEXTO

# ------------------------------------------------------------------
# Matriz de recompensa cost-sensitive -- ver "DISEÑO DEL REWARD" arriba
#
# Fase 4.2 (docs/roadmap_correccion.md, hallazgo A3): ANTES el reward de un fraude no
# detectado era -1.0 fijo, el mismo para un fraude de $500 y uno de $50.000 -- eso no es
# "cost-sensitive" respecto al monto, el nombre del servicio lo exige y la matriz no lo
# cumplia. Ahora el lado del fraude se escala con el monto en riesgo (normalizado y acotado,
# ver _valor_monto) y el lado legitimo usa un costo de friccion FIJO, pequeno frente al monto
# tipico -- a proposito, porque son unidades distintas: el monto del fraude es dinero en
# riesgo; el costo de aprobar/bloquear a un cliente legitimo es friccion operativa/reputacional,
# no "el valor de la venta" (CADS no genera esa venta, solo decide si hay friccion o no).
#
# IMPORTANTE -- esto NO logra que "bloquear todo" supere a "aprobar todo" en una comparacion
# GLOBAL/incondicional: con ~98% de trafico legitimo, cualquier costo de friccion no
# despreciable sobre ese volumen sigue superando al valor de capturar un ~1-2% de fraude, sin
# importar cuanto escale el monto -- y esta bien que asi sea (un sistema que bloquea todo el
# trafico para evitar una perdida minoritaria no tiene sentido economico). Lo que el bandit
# CONTEXTUAL debe aprender es a bloquear CONDICIONADO a un score de riesgo alto, no en el
# agregado. Esa es la prueba real, validada empiricamente (no solo con aritmetica) en
# docs/validacion_fase4/validacion_4.2_reward_por_score.json -- la comparacion simple de
# politicas globales que motivo el diagnostico original de A3 era una simplificacion util para
# detectar el problema, no la prueba de que el bandit converge bien.
ESCALA_MONTO_REWARD = 10000.0  # normaliza el monto a una escala comparable al resto de la
                                # matriz (antes +-1); hipotesis de diseno, no un valor monetario
                                # real -- no existe un dataset B2B propio para calibrarlo
                                # (ver CLAUDE.md #4.7)
TOPE_MONTO_REWARD = 5.0        # evita que un monto extremo (cola larga lognormal, ej. bust_out)
                                # desestabilice la actualizacion lineal (A, b) de LinUCB
COSTO_FRICCION_LEGITIMO = 0.05  # costo/beneficio fijo de friccionar o no a un cliente legitimo,
                                # en la MISMA escala normalizada que el monto. Valor ajustado
                                # empiricamente (ver docs/validacion_fase4/) para que el brazo
                                # estricto del bandit gane en los deciles de score alto: con 0.3,
                                # ni el decil 9 (prevalencia local 9%, ~14x la tasa base) alcanzaba
                                # a voltear la cuenta -- el costo de friccion sobre el ~91%
                                # legitimo de ese mismo decil seguia pesando mas que el monto del
                                # fraude. Sigue siendo hipotesis de diseno, no calibrada contra
                                # datos reales (no existen, ver CLAUDE.md #4.7); el numero se
                                # eligio para cumplir la propiedad necesaria (estricto gana en
                                # riesgo alto), no por una fuente externa.

MATRIZ_RECOMPENSA_FRAUDE = {"bloquear": 1.0, "revision_manual": 0.5, "aprobar": -1.0}  # multiplica _valor_monto
MATRIZ_RECOMPENSA_LEGITIMO = {"bloquear": -1.0, "revision_manual": -0.25, "aprobar": 1.0}  # multiplica COSTO_FRICCION_LEGITIMO


def _valor_monto(monto: float) -> float:
    return min(max(monto, 0.0) / ESCALA_MONTO_REWARD, TOPE_MONTO_REWARD)


def calcular_reward(decision: str, es_fraude: bool, monto: float) -> float:
    if es_fraude:
        return MATRIZ_RECOMPENSA_FRAUDE[decision] * _valor_monto(monto)
    return MATRIZ_RECOMPENSA_LEGITIMO[decision] * COSTO_FRICCION_LEGITIMO


def _contenedor_snapshots():
    servicio = BlobServiceClient.from_connection_string(BLOB_CONN_STR)
    contenedor = servicio.get_container_client(BLOB_CONTAINER)
    try:
        contenedor.create_container()
    except ResourceExistsError:
        pass
    return contenedor


def _cargar_estado_bandit():
    """Restaura A/b desde Blob al arrancar. Debe coincidir con el mismo
    prior neutro que usa capa3_cads.py si todavia no hay snapshot."""
    try:
        datos = _contenedor_snapshots().download_blob(BLOB_BANDIT_NAME).readall()
        estado = pickle.loads(datos)
        print("[Aprendizaje] Bandit restaurado desde Blob")
        return estado["A"], estado["b"]
    except ResourceNotFoundError:
        print("[Aprendizaje] Sin snapshot previo -- arrancando con prior neutro (igual que CADS)")
        return (
            [np.identity(DIM_CONTEXTO) for _ in range(N_BRAZOS)],
            [np.zeros(DIM_CONTEXTO) for _ in range(N_BRAZOS)],
        )


def _guardar_estado_bandit(A, b):
    """Unico punto de escritura de cads_bandit.pkl en todo el pipeline
    -- ver "POR QUE ESTE JOB ES EL UNICO ESCRITOR" en el docstring."""
    _contenedor_snapshots().upload_blob(
        BLOB_BANDIT_NAME, pickle.dumps({"A": A, "b": b}), overwrite=True
    )


_A, _b = _cargar_estado_bandit()

raw_stream = spark.readStream.format("eventhubs").options(**eh_conf).load()

eventos_ground_truth = (
    raw_stream
    .selectExpr("CAST(body AS STRING) as json")
    .select(from_json(col("json"), GROUND_TRUTH_SCHEMA).alias("g"))
    .select("g.*")
)


def procesar_batch_aprendizaje(batch_df, batch_id):
    global _A, _b
    filas = batch_df.collect()
    if not filas:
        return

    r = redis.Redis(host=REDIS_HOST, port=6380, password=REDIS_PASSWORD, ssl=True)
    filas_evaluadas = []
    claves_a_borrar = []  # se borran DESPUES de persistir (5.4), no dentro del bucle
    vistos = set()        # una etiqueta repetida en el lote no se aprende dos veces
    huerfanos = 0

    for fila in filas:
        if fila["event_id"] in vistos:
            continue
        vistos.add(fila["event_id"])
        clave_pendiente = ENV.clave_redis("pendiente", "cads", fila['event_id'])
        raw_pendiente = r.get(clave_pendiente)
        if not raw_pendiente:
            # El ground truth llego pero CADS nunca decidio sobre este
            # event_id (o el TTL de 7 dias ya lo habia borrado) -- no
            # hay nada que aprender de este evento, se descarta
            huerfanos += 1
            continue

        pendiente = json.loads(raw_pendiente)
        brazo = pendiente["brazo"]
        contexto_vec = np.array(pendiente["contexto"])
        score = pendiente["score"]
        # Fase 4.2 (A3): monto en el payload pendiente desde capa3_cads.py (ver ese archivo).
        # get() con default 0.0 por compatibilidad retroactiva si quedara una decision pendiente
        # escrita por una version anterior de CADS sin este campo.
        monto = float(pendiente.get("monto", 0.0))
        umbral = UMBRALES[brazo]
        decision = RS.decidir(score, umbral)

        # Aprendizaje SOLO con la etiqueta observable (retrasada y ruidosa)
        etiquetado = bool(fila["es_fraude_etiquetado"])
        real = bool(fila["es_fraude_real"])
        reward = calcular_reward(decision, etiquetado, monto)
        reward_real = calcular_reward(decision, real, monto)  # solo evaluacion

        # Actualizacion LinUCB estandar del brazo jugado
        _A[brazo] = _A[brazo] + np.outer(contexto_vec, contexto_vec)
        _b[brazo] = _b[brazo] + reward * contexto_vec

        claves_a_borrar.append(clave_pendiente)

        filas_evaluadas.append((
            fila["event_id"], etiquetado, real, fila["tipologia"], fila["variante"],
            fila["campana_id"], fila["fase_campana"],
            fila["timestamp_evento"], fila["timestamp_etiqueta"],
            int(brazo), float(score), float(umbral), decision, float(reward), float(reward_real),
        ))

    if filas_evaluadas:
        # Schema explicito: tipologia/variante/campana son NULL en eventos legitimos y un lote
        # entero de NULLs rompe la inferencia de tipos de createDataFrame
        columnas = StructType([
            StructField("event_id", StringType()), StructField("es_fraude", BooleanType()),
            StructField("es_fraude_real", BooleanType()), StructField("tipo_fraude_simulado", StringType()),
            StructField("variante", StringType()), StructField("campana_id", StringType()),
            StructField("fase_campana", StringType()), StructField("timestamp_evento", TimestampType()),
            StructField("timestamp_etiqueta", TimestampType()), StructField("brazo", IntegerType()),
            StructField("score_riesgo", DoubleType()), StructField("umbral_usado", DoubleType()),
            StructField("decision", StringType()), StructField("reward", DoubleType()),
            StructField("reward_real", DoubleType()),
        ])
        insertar_sin_duplicados(
            spark,
            spark.createDataFrame(filas_evaluadas, columnas).withColumn("timestamp_evaluacion", current_timestamp()),
            DELTA_EVALUADAS_PATH,
        )
        _guardar_estado_bandit(_A, _b)
        # Solo ahora, con la fila en Delta y el bandit guardado, se sueltan las pendientes
        r.delete(*claves_a_borrar)
        print(f"[Aprendizaje] Batch {batch_id}: {len(filas_evaluadas)} eventos aprendidos, "
              f"{huerfanos} sin decision previa de CADS (descartados)")


query = (
    eventos_ground_truth.writeStream
    .foreachBatch(procesar_batch_aprendizaje)
    .option("checkpointLocation", ENV.checkpoint("capa3b-aprendizaje-bandit-v3"))
    .trigger(processingTime="20 seconds")  # sin apuro -- el ground truth ya llega con latencia propia
    .start()
)

query.awaitTermination()
