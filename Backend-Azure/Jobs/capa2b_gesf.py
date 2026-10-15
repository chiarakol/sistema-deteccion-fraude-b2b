"""
Capa 2b - GESF (Graph-Enhanced Streaming Features) -- v3, adaptado al generador v2.

CAMBIOS v3:
  - Schema de entrada compartido (CONTEXTO_CAL_SCHEMA en schema_eventos.py).
  - Reproducibilidad: los random walks usaban hash((actual, len(walk))), que en Python cambia en
    cada proceso (PYTHONHASHSEED) para tuplas con str: dos corridas con el mismo grafo daban
    embeddings distintos. Ahora usan random.Random(SEMILLA_WALKS).
  - (Retirado en 5.9, ver abajo) Los pesos de aristas se "acumulaban" (antes add_edge
    sobrescribia el peso con el ultimo monto).
  - Se propagan a Redis las features de grafo nuevas del generador v2 (reciprocidad,
    atributos_compartidos_n, longitud_ciclo_detectado).
  - Snapshots versionados (gesf_grafo_v2.pkl / gesf_w2v_v2.model): un grafo del generador v1 no
    debe mezclarse con el mundo simulado v2. Checkpoint nuevo (capa2b-gesf-v3).
  - El mundo v2 tiene ~3,000 empresas (v1: ~260): el reentrenamiento cada
    REENTRENAR_CADA_N_BATCHES sigue siendo barato (random walks 5x10 por nodo).

Fase 5, item 5.9 (docs/roadmap_correccion.md): el grafo ya NO tiene peso en las aristas. El
"acumulado" sumaba monto_promedio_ventana por cada fila de eventos-contexto-cal, pero CAL publica en
modo update y reemite la misma ventana con cada evento nuevo: el peso crecia con la cantidad de
actualizaciones, no con los montos. Y nadie lo leia (los random walks eligen vecino sin ponderar;
lo que va a Redis sale de grafo.* de CAL). Se quito en vez de corregirlo (decision del usuario,
14 oct). Snapshots v3 (gesf_grafo_v3.pkl / gesf_w2v_v3.model): el grafo guardado cambia de
contenido y el par grafo/modelo debe ser de la misma version.

(El resto del docstring de la version anterior se conserva debajo.)

Capa 2b - GESF (Graph-Enhanced Streaming Features) -- OPCION A CONFIRMADA.

Cambio de decision respecto a la version anterior (Opcion B, descartada):
  GESF ya NO lee un feed crudo propio. Lee "eventos-contexto-cal", la
  MISMA salida que consume Capa 2a, publicada por capa1_cal.py. Esto ya
  es viable sin perder informacion porque el CAL reescrito SI propaga
  comprador_id/proveedor_id/grafo.*/relacion_historica.* -- la razon por
  la que antes se habia descartado A ("CAL no propaga lo que GESF
  necesita") ya no aplica.

Por que esto es MAS BARATO que la Opcion B anterior:
  - Solo 2 Event Hubs Basic en todo el pipeline ("eventos-features" y
    "eventos-contexto-cal"), no 3 -- el generador ya NO necesita hacer
    fan-out a un segundo hub "features-gesf" solo para GESF.
  - Basic tier permite hasta 5 lectores concurrentes por particion
    dentro del mismo consumer group ($Default) -- Capa 2a y GESF leen
    el mismo hub "eventos-contexto-cal" en paralelo sin necesitar
    Standard ni un segundo consumer group.
  - Consecuencia arquitectonica: coincide con el diagrama original de
    la tesis (generador -> CAL -> Capa 2a / Capa 2b), sin la excepcion
    documentada que exigia la Opcion B.

Que hace GESF que el generador NO hace:
  El generador ya entrega features DISCRETAS de grafo (grado_conectividad,
  forma_parte_de_ciclo) -- eso NO se recalcula aqui, seria trabajo
  duplicado. El aporte real de GESF es un EMBEDDING CONTINUO (vector
  denso) que captura cercania estructural entre comprador y proveedor,
  algo que un par de enteros no puede representar.

DECISION DE COSTO (se mantiene igual que antes, independiente de A/B):
  - CERO Cosmos DB con API Gremlin. Un grafo de tesis (~200-600
    entidades) cabe completo en memoria del driver de Spark; se
    mantiene como grafo networkx actualizado dentro de foreachBatch
    (estado in-process).
  - El embedding se calcula con random walks cortos + Word2Vec
    incremental, no recalculo del grafo completo.

PERSISTENCIA DE ESTADO (Sexta Observacion de Avance, 2026-09-05):
  _grafo y _modelo_embeddings YA NO se checkpointean en Redis. Redis
  se destruye junto con el namespace de Event Hubs al final de CADA
  sesion de prueba (ver DECISIONES_COSTO_OPCION_A.md, "Regla operativa
  para no perder el credito"), asi que un snapshot en Redis solo
  sobrevive el autoapagado del cluster (15-20 min) dentro de UNA
  sesion, pero se pierde igual entre sesiones -- que es el caso mas
  frecuente al trabajar la tesis, y es justo lo que "incremental"
  (OE2, GESF) no puede permitirse.
  Se persiste en su lugar en Azure Blob Storage (cuenta separada, NO
  se destruye entre sesiones -- cobra por GB almacenado, no por hora
  de existencia, ver Infra_1.sh seccion 5): al iniciar
  el job se restaura `snapshots/gesf_grafo.pkl` y
  `snapshots/gesf_w2v.model` si existen; se vuelven a subir cada
  REENTRENAR_CADA_N_BATCHES (mismo cadencia que el reentrenamiento,
  para no generar I/O de mas).

CORREGIDO -- la clave de Redis para los embeddings pasó de
"features:2b:{event_id}" a "features:2b:{comprador_id}:{proveedor_id}",
por el mismo motivo que en capa2a_features_tabulares.py: CAL solo
propaga UN event_id representativo por ventana, así que indexar por
event_id dejaba sin enriquecimiento a la mayoría de eventos de una
misma relación cuando num_eventos_en_ventana > 1. Ver ese archivo para
el detalle completo, incluida la limitación conocida de desfase
temporal acotado a segundos entre streams asíncronos.

NOTA DE LATENCIA: al depender de eventos-contexto-cal, GESF hereda el
retraso de la ventana adaptativa de CAL (hasta 5 min si el riesgo
preliminar es alto, ver capa1_cal.py) y se cae si el job de CAL se
cae. Es el trade-off explicito de elegir A: se acepta a cambio de
simplicidad y menor costo de Event Hubs.
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json
import networkx as nx
from gensim.models import Word2Vec
from azure.storage.blob import BlobServiceClient
from azure.core.exceptions import ResourceNotFoundError, ResourceExistsError
import redis
import json
import os
import random
import pickle
import tempfile
import sys
sys.path.append(os.environ["PIPELINE_SRC"])  # carpeta de codigo del entorno; la inyecta setup_databricks_job.sh
import entorno as ENV  # noqa: E402 -- falla si PIPELINE_ENTORNO falta (ver entorno.py)
import reglas_score as RS  # noqa: E402
from schema_eventos import CONTEXTO_CAL_SCHEMA  # noqa: E402

spark = SparkSession.builder.appName("Capa2b-GESF-v3-OpcionA").getOrCreate()

# Lee "eventos-contexto-cal" -- MISMO hub que Capa 2a, con su propia
# Authorization Rule Listen-only (independiente de la de Capa 2a,
# ambas dentro del mismo consumer group $Default de Basic)
GESF_INPUT_CONN_STR = dbutils.secrets.get(scope="fraude-b2b", key="gesf-input-conn-str")
REDIS_HOST = dbutils.secrets.get(scope="fraude-b2b", key="redis-host")
REDIS_PASSWORD = dbutils.secrets.get(scope="fraude-b2b", key="redis-password")
# Cuenta de Blob Storage aparte -- unico componente de estado que se
# mantiene vivo entre sesiones de prueba (Sexta Observacion de Avance)
BLOB_CONN_STR = dbutils.secrets.get(scope="fraude-b2b", key="blob-storage-conn-str")

eh_conf = {
    "eventhubs.connectionString": spark.sparkContext._jvm.org.apache.spark.eventhubs.EventHubsUtils.encrypt(
        GESF_INPUT_CONN_STR
    )
}

# Schema de salida de CAL: CONTEXTO_CAL_SCHEMA (schema_eventos.py)

raw_stream = spark.readStream.format("eventhubs").options(**eh_conf).load()

eventos = (
    raw_stream
    .selectExpr("CAST(body AS STRING) as json")
    .select(from_json(col("json"), CONTEXTO_CAL_SCHEMA).alias("c"))
    .select(
        "c.event_id", "c.comprador_id", "c.proveedor_id",
        "c.grafo.forma_parte_de_ciclo", "c.grafo.grado_conectividad_comprador",
        "c.grafo.grado_conectividad_proveedor", "c.grafo.reciprocidad",
        "c.grafo.atributos_compartidos_n", "c.grafo.longitud_ciclo_detectado",
        # 5.2: para la guardia as-of de CADS (segundos epoch, ver capa2a)
        col("c.ts_max_ventana").cast("double").alias("ts_contexto"),
    )
)

# ------------------------------------------------------------------
# Persistencia de estado en Azure Blob Storage -- ver docstring del
# modulo ("PERSISTENCIA DE ESTADO"). Contenedor y blobs pequenos (unos
# pocos MB), pensados para sobrevivir la destruccion de Event
# Hubs/Redis entre sesiones, a diferencia de un checkpoint en Redis.
# ------------------------------------------------------------------

BLOB_CONTAINER = ENV.BLOB_CONTAINER
BLOB_GRAFO_NAME = ENV.blob("gesf_grafo_v3.pkl")   # 5.9: sin peso en las aristas
BLOB_W2V_NAME = ENV.blob("gesf_w2v_v3.model")


def _contenedor_snapshots():
    servicio = BlobServiceClient.from_connection_string(BLOB_CONN_STR)
    contenedor = servicio.get_container_client(BLOB_CONTAINER)
    try:
        contenedor.create_container()
    except ResourceExistsError:
        pass
    return contenedor


def _cargar_estado_gesf():
    """Restaura _grafo y _modelo_embeddings desde Blob Storage al
    arrancar el job. Si no hay snapshot previo (primera corrida, o
    blob nunca escrito todavia), arranca vacio como antes."""
    contenedor = _contenedor_snapshots()
    grafo = nx.DiGraph()
    modelo = None

    try:
        datos_grafo = contenedor.download_blob(BLOB_GRAFO_NAME).readall()
        grafo = pickle.loads(datos_grafo)
        print(f"[GESF] Grafo restaurado desde Blob: {grafo.number_of_nodes()} nodos, "
              f"{grafo.number_of_edges()} aristas")
    except ResourceNotFoundError:
        print("[GESF] Sin snapshot previo de grafo en Blob -- arrancando vacio")

    try:
        datos_modelo = contenedor.download_blob(BLOB_W2V_NAME).readall()
        with tempfile.NamedTemporaryFile(suffix=".model", delete=False) as tmp:
            tmp.write(datos_modelo)
            tmp_path = tmp.name
        modelo = Word2Vec.load(tmp_path)
        os.remove(tmp_path)
        print("[GESF] Modelo Word2Vec restaurado desde Blob")
    except ResourceNotFoundError:
        print("[GESF] Sin snapshot previo de embeddings en Blob -- se entrenara desde cero")

    return grafo, modelo


def _guardar_estado_gesf(grafo, modelo):
    """Sube el grafo y el modelo actuales a Blob Storage. Se llama cada
    REENTRENAR_CADA_N_BATCHES, junto con el reentrenamiento, para no
    generar mas I/O del necesario."""
    contenedor = _contenedor_snapshots()
    contenedor.upload_blob(BLOB_GRAFO_NAME, pickle.dumps(grafo), overwrite=True)
    if modelo is not None:
        with tempfile.NamedTemporaryFile(suffix=".model", delete=False) as tmp:
            tmp_path = tmp.name
        modelo.save(tmp_path)
        with open(tmp_path, "rb") as f:
            contenedor.upload_blob(BLOB_W2V_NAME, f.read(), overwrite=True)
        os.remove(tmp_path)
    print(f"[GESF] Snapshot guardado en Blob ({grafo.number_of_nodes()} nodos)")


# ------------------------------------------------------------------
# Estado del grafo en memoria del driver -- suficiente para escala de
# tesis. Se reconstruye desde Blob Storage al iniciar el job (recovery
# barato, sin Cosmos DB) y se vuelve a guardar cada K micro-batches.
# ------------------------------------------------------------------

_grafo, _modelo_embeddings = _cargar_estado_gesf()
_BATCHES_DESDE_ULTIMO_ENTRENAMIENTO = {"contador": 0}
REENTRENAR_CADA_N_BATCHES = 20
DIMENSION_EMBEDDING = 16  # deliberadamente pequeno: mas dimension = mas costo de storage sin ganancia real a esta escala


SEMILLA_WALKS = 42


def _random_walks(grafo, num_walks=5, longitud=10):
    rng = random.Random(SEMILLA_WALKS)   # reproducible (hash() de tuplas con str no lo es)
    walks = []
    nodos = list(grafo.nodes())
    for nodo in nodos:
        for _ in range(num_walks):
            walk = [nodo]
            actual = nodo
            for _ in range(longitud - 1):
                vecinos = list(grafo.successors(actual)) + list(grafo.predecessors(actual))
                if not vecinos:
                    break
                actual = rng.choice(vecinos)
                walk.append(actual)
            walks.append([str(n) for n in walk])
    return walks


def procesar_batch_gesf(batch_df, batch_id):
    global _modelo_embeddings
    filas = batch_df.collect()
    if not filas:
        return

    # 1. Actualizar el grafo en memoria (incremental, no recalculo total). Solo la existencia de
    #    la relacion: sin peso (5.9). add_edge sobre una arista existente no hace nada.
    for fila in filas:
        _grafo.add_edge(fila["comprador_id"], fila["proveedor_id"])

    # 2. Reentrenar embeddings solo cada N batches (control de costo de
    #    CPU -- entrenar Word2Vec en cada evento seria carisimo y
    #    tampoco aporta, el embedding no cambia tanto evento a evento)
    _BATCHES_DESDE_ULTIMO_ENTRENAMIENTO["contador"] += 1
    debe_reentrenar = (
        _modelo_embeddings is None
        or _BATCHES_DESDE_ULTIMO_ENTRENAMIENTO["contador"] >= REENTRENAR_CADA_N_BATCHES
    )
    if debe_reentrenar and _grafo.number_of_nodes() >= 4:
        walks = _random_walks(_grafo)
        _modelo_embeddings = Word2Vec(
            walks, vector_size=DIMENSION_EMBEDDING, window=3,
            min_count=1, sg=1, workers=1, epochs=3,
        )
        _BATCHES_DESDE_ULTIMO_ENTRENAMIENTO["contador"] = 0
        # Snapshot a Blob Storage en el mismo momento en que cambia el
        # modelo -- sobrevive a la destruccion de Redis/Event Hubs entre
        # sesiones de prueba (ver docstring del modulo).
        _guardar_estado_gesf(_grafo, _modelo_embeddings)

    # 3. Publicar embedding actual de comprador/proveedor de cada evento
    #    de este batch al feature store (mismo Redis que Capa 2a).
    #    CORREGIDO: clave por RELACION ("features:2b:{comprador_id}:
    #    {proveedor_id}"), no por event_id -- ver docstring del modulo
    #    y capa2a_features_tabulares.py para el detalle completo.
    r = redis.Redis(host=REDIS_HOST, port=6380, password=REDIS_PASSWORD, ssl=True)
    # 5.11: version actual + previa en la misma clave (RS.escribir_versiones; ver capa2a)
    nuevas_por_clave = {}
    for fila in filas:
        emb_comprador = (
            _modelo_embeddings.wv[str(fila["comprador_id"])].tolist()
            if _modelo_embeddings and str(fila["comprador_id"]) in _modelo_embeddings.wv
            else [0.0] * DIMENSION_EMBEDDING
        )
        emb_proveedor = (
            _modelo_embeddings.wv[str(fila["proveedor_id"])].tolist()
            if _modelo_embeddings and str(fila["proveedor_id"]) in _modelo_embeddings.wv
            else [0.0] * DIMENSION_EMBEDDING
        )
        clave = ENV.clave_redis("features", "2b", fila['comprador_id'], fila['proveedor_id'])
        valor = {
            "embedding_comprador": emb_comprador,
            "embedding_proveedor": emb_proveedor,
            "grado_conectividad_comprador": fila["grado_conectividad_comprador"],
            "grado_conectividad_proveedor": fila["grado_conectividad_proveedor"],
            "forma_parte_de_ciclo": bool(fila["forma_parte_de_ciclo"]),
            "reciprocidad": fila["reciprocidad"],
            "atributos_compartidos_n": fila["atributos_compartidos_n"],
            "longitud_ciclo_detectado": fila["longitud_ciclo_detectado"],
            RS.CLAVE_TS_CONTEXTO: fila["ts_contexto"],
        }
        nuevas_por_clave.setdefault(clave, []).append(valor)
    RS.escribir_versiones(r, nuevas_por_clave, ttl_seg=86400)  # mismo TTL 24h que Capa 2a (higiene; edad maxima: 5.6)


query = (
    eventos.writeStream
    .foreachBatch(procesar_batch_gesf)
    .option("checkpointLocation", ENV.checkpoint("capa2b-gesf-v3"))
    .trigger(processingTime="15 seconds")  # un poco mas espaciado que CAL: el embedding no necesita la misma frescura que el contexto
    .start()
)

query.awaitTermination()
