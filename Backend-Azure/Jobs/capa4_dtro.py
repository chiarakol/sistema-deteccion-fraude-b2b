"""
[v3 - generador por tipologias] CAMBIOS RESPECTO A v1:
  - TIEMPO SIMULADO: el generador corre con reloj acelerado (RELOJ_ESCALA). Las ventanas se miden
    sobre `timestamp_evento` relativo al maximo observado (dias SIMULADOS), no contra now():
    con now() los 6 meses simulados (~73 min reales) caerian todos dentro de "los ultimos 7 dias".
  - La linea base se construye con decisiones ANTERIORES a la ventana reciente (antes incluia todo
    el historico, incluida la ventana a comparar) y se versiona: dtro_baseline_v2.pkl.
  - Recall de desempeno contra `es_fraude_real` (verdad oculta), no la etiqueta ruidosa.
  - NUEVO: recall por tipologia (T1..T8) en ENV.delta("recall_por_tipologia"), con n_fraudes por
    tipologia; es la evidencia para el analisis de la tesis (que tipologia evade al sistema).
  - Las alertas llevan ventana_hasta_sim (fecha simulada de corte).
  - Nota: la fase de construccion de T5 no cuenta como fraude (es_fraude_real = False).

Capa 4 - DTRO (Deteccion y orquestacion de reentrenamiento por deriva)
-- VERSION MINIMA VIABLE, tal como la acoto explicitamente la Segunda
Observacion de Avance: "aunque sea un job semanal que solo mida drift
y registre una alerta, sin reentrenamiento automatico todavia. Cierra
la brecha conceptual mas grande de las cinco etapas [OE2]."

ALCANCE HONESTO (leer antes de citar esto como "DTRO" sin matices en
la tesis): esto NO es deteccion de concept drift en el sentido estricto
de ML (cambio en la relacion P(y|X) de un modelo entrenado), porque
todavia no existe un modelo entrenado que monitorear (calcular_score_riesgo
en capa3_cads.py sigue siendo un placeholder heuristico). Lo que SI
hace, de forma honesta y verificable:
  1. Deriva de DISTRIBUCION de entrada/salida (feature drift / label
     shift proxy): compara, via PSI (Population Stability Index), la
     distribucion reciente de `score_riesgo`, `brazo` elegido y
     `decision` contra una linea base congelada la primera vez que
     corrio este job.
  2. Deriva de DESEMPEÑO (cuando hay suficiente ground truto evaluado):
     compara el recall reciente (fraude capturado por bloquear O
     revision_manual, sobre `decisiones_evaluadas` que escribe
     capa3b_aprendizaje_bandit.py) contra el recall de la linea base.
Ninguna de las dos cosas dispara un reentrenamiento automatico -- solo
deja una alerta registrada en Delta. El reentrenamiento (y el
reemplazo real de calcular_score_riesgo por un modelo entrenado)
sigue siendo trabajo futuro, fuera de este MVP.

Entra:  ENV.delta("decisiones_cads") (escribe capa3_cads.py)
        ENV.delta("decisiones_evaluadas") (escribe capa3b_aprendizaje_bandit.py, opcional)
Sale:   ENV.delta("alertas_drift") (una fila por alerta detectada)
        snapshots/dtro_baseline.pkl en Blob Storage (linea base, se
        crea una sola vez la primera corrida y no se sobrescribe sola
        -- ver "REBASELINE MANUAL" abajo)

DECISION DE COSTO (Opcion A): job BATCH programado (semanal, ver
setup_databricks_job.sh), no streaming continuo -- drift no necesita
mirarse cada 10 segundos como el resto del pipeline. Reutiliza la
misma cuenta de Blob Storage que GESF/CADS, cero infraestructura
nueva.

REBASELINE MANUAL: si el equipo cambia deliberadamente el generador
(nueva tasa de fraude, nuevos parametros de red) y el drift resultante
es esperado, borrar `snapshots/dtro_baseline.pkl` de Blob para forzar
que la proxima corrida capture una nueva linea base.
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, current_timestamp, lit
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType
from azure.storage.blob import BlobServiceClient
from azure.core.exceptions import ResourceNotFoundError, ResourceExistsError
from datetime import datetime, timedelta, timezone
import os
import sys
import numpy as np
import pickle
sys.path.append(os.environ["PIPELINE_SRC"])  # carpeta de codigo del entorno; la inyecta setup_databricks_job.sh
import entorno as ENV  # noqa: E402 -- falla si PIPELINE_ENTORNO falta (ver entorno.py)

spark = SparkSession.builder.appName("Capa4-DTRO-MinimoViable").getOrCreate()

BLOB_CONN_STR = dbutils.secrets.get(scope="fraude-b2b", key="blob-storage-conn-str")
BLOB_CONTAINER = ENV.BLOB_CONTAINER
BLOB_BASELINE_NAME = ENV.blob("dtro_baseline_v3.pkl")  # v3 (4.1b): score_riesgo pasa a ser la probabilidad del modelo

DELTA_DECISIONES_PATH = ENV.delta("decisiones_cads")
DELTA_EVALUADAS_PATH = ENV.delta("decisiones_evaluadas")
DELTA_ALERTAS_PATH = ENV.delta("alertas_drift")
DELTA_RECALL_TIPOLOGIA_PATH = ENV.delta("recall_por_tipologia")

VENTANA_RECIENTE_DIAS = int(os.getenv("DTRO_VENTANA_DIAS_SIM", "7"))  # DIAS SIMULADOS (no reales)
UMBRAL_PSI_ALERTA = 0.25  # regla de bolsillo estandar en la industria: PSI > 0.25 = deriva significativa
UMBRAL_CAIDA_RECALL = 0.15  # caida absoluta de recall que se considera alarmante
MIN_FILAS_VENTANA = 30  # por debajo de esto, cualquier estadistico es ruido, no drift real


def _contenedor_snapshots():
    servicio = BlobServiceClient.from_connection_string(BLOB_CONN_STR)
    contenedor = servicio.get_container_client(BLOB_CONTAINER)
    try:
        contenedor.create_container()
    except ResourceExistsError:
        pass
    return contenedor


def _cargar_baseline():
    try:
        datos = _contenedor_snapshots().download_blob(BLOB_BASELINE_NAME).readall()
        return pickle.loads(datos)
    except ResourceNotFoundError:
        return None


def _guardar_baseline(baseline: dict):
    _contenedor_snapshots().upload_blob(
        BLOB_BASELINE_NAME, pickle.dumps(baseline), overwrite=True
    )


def _psi(bins_baseline, proporciones_baseline, valores_actuales, minimo=1e-4):
    """Population Stability Index de `valores_actuales` contra los bins
    y proporciones de la linea base. minimo evita log(0)/division por 0
    en bins con pocas o cero observaciones."""
    total = len(valores_actuales)
    if total == 0:
        return 0.0
    conteos_actuales, _ = np.histogram(valores_actuales, bins=bins_baseline)
    proporciones_actuales = np.maximum(conteos_actuales / total, minimo)
    proporciones_baseline = np.maximum(proporciones_baseline, minimo)
    return float(np.sum((proporciones_actuales - proporciones_baseline)
                         * np.log(proporciones_actuales / proporciones_baseline)))


def _distribucion_categorica(valores, categorias):
    total = len(valores)
    if total == 0:
        return np.array([0.0] * len(categorias))
    conteos = np.array([sum(1 for v in valores if v == c) for c in categorias])
    return conteos / total


def _construir_baseline(df_historico):
    """Se llama UNA sola vez (primera corrida sin baseline en Blob).
    Usa TODO el historico disponible hasta ahora como linea base."""
    scores = np.array([r["score_riesgo"] for r in df_historico.select("score_riesgo").collect()])
    brazos = [r["brazo"] for r in df_historico.select("brazo").collect()]
    decisiones = [r["decision"] for r in df_historico.select("decision").collect()]

    bins_score = np.linspace(0.0, 1.0, 11)  # 10 bins uniformes en [0,1], score_riesgo ya esta acotado ahi
    conteos_score, _ = np.histogram(scores, bins=bins_score)
    proporciones_score = conteos_score / max(len(scores), 1)

    categorias_brazo = [0, 1, 2]
    categorias_decision = ["bloquear", "revision_manual", "aprobar"]

    return {
        "creado_en": datetime.now(timezone.utc).isoformat(),
        "n_filas": len(scores),
        "bins_score": bins_score,
        "proporciones_score": proporciones_score,
        "categorias_brazo": categorias_brazo,
        "proporciones_brazo": _distribucion_categorica(brazos, categorias_brazo),
        "categorias_decision": categorias_decision,
        "proporciones_decision": _distribucion_categorica(decisiones, categorias_decision),
        "recall_baseline": None,  # se completa la primera vez que haya suficientes filas evaluadas
    }


def main():
    try:
        df_decisiones = spark.read.format("delta").load(DELTA_DECISIONES_PATH)
    except Exception as e:
        print(f"[DTRO] No se pudo leer {DELTA_DECISIONES_PATH} todavia (¿CADS ya corrio al menos un batch?): {e}")
        return

    # Referencia temporal = fin de los datos en tiempo SIMULADO
    ref = df_decisiones.agg({"timestamp_evento": "max"}).collect()[0][0]
    if ref is None:
        print("[DTRO] Sin timestamp_evento todavia -- se omite.")
        return
    desde = ref - timedelta(days=VENTANA_RECIENTE_DIAS)

    baseline = _cargar_baseline()
    if baseline is None:
        df_base = df_decisiones.filter(col("timestamp_evento") < desde)
        n_base = df_base.count()
        if n_base < MIN_FILAS_VENTANA:
            print(f"[DTRO] Aun no hay {MIN_FILAS_VENTANA} decisiones anteriores a la ventana reciente ({n_base}) -- sin linea base.")
            return
        baseline = _construir_baseline(df_base)
        baseline["corte_sim"] = desde.isoformat()
        _guardar_baseline(baseline)
        print(f"[DTRO] Linea base guardada ({baseline['n_filas']} filas anteriores a {desde}). "
              "No se evalua drift en esta corrida.")
        return

    df_reciente = df_decisiones.filter(col("timestamp_evento") >= desde)
    n_reciente = df_reciente.count()
    if n_reciente < MIN_FILAS_VENTANA:
        print(f"[DTRO] Solo {n_reciente} decisiones en {VENTANA_RECIENTE_DIAS} dias simulados "
              f"(< {MIN_FILAS_VENTANA}) -- insuficiente para evaluar drift esta vez, se omite.")
        return

    alertas = []
    detalle_ventana = f"en los {VENTANA_RECIENTE_DIAS} dias simulados hasta {ref}"

    scores_recientes = np.array([r["score_riesgo"] for r in df_reciente.select("score_riesgo").collect()])
    psi_score = _psi(baseline["bins_score"], baseline["proporciones_score"], scores_recientes)
    if psi_score > UMBRAL_PSI_ALERTA:
        alertas.append(("drift_distribucion", "score_riesgo", None, psi_score,
                         f"PSI={psi_score:.3f} > umbral {UMBRAL_PSI_ALERTA} {detalle_ventana}"))

    brazos_recientes = [r["brazo"] for r in df_reciente.select("brazo").collect()]
    prop_brazo_actual = _distribucion_categorica(brazos_recientes, baseline["categorias_brazo"])
    psi_brazo = float(np.sum((np.maximum(prop_brazo_actual, 1e-4) - np.maximum(baseline["proporciones_brazo"], 1e-4))
                              * np.log(np.maximum(prop_brazo_actual, 1e-4) / np.maximum(baseline["proporciones_brazo"], 1e-4))))
    if psi_brazo > UMBRAL_PSI_ALERTA:
        alertas.append(("drift_distribucion", "brazo_bandit", None, psi_brazo,
                         f"PSI={psi_brazo:.3f} > umbral {UMBRAL_PSI_ALERTA} -- el bandit esta explorando/explotando "
                         "distinto que en la linea base (podria ser aprendizaje real, revisar antes de alarmarse)"))

    # Desempeno contra la verdad oculta (es_fraude_real) + recall por tipologia
    try:
        df_ev = spark.read.format("delta").load(DELTA_EVALUADAS_PATH)
        # Las evaluaciones llegan con retraso (latencia de etiquetado): se filtra por fecha del EVENTO
        df_ev_rec = df_ev.filter(col("timestamp_evento") >= desde)
        fraudes = df_ev_rec.filter(col("es_fraude_real") == True)  # noqa: E712
        n_fraudes = fraudes.count()

        filas_tip = []
        for r in (fraudes.groupBy("tipo_fraude_simulado")
                  .agg(F.count("*").alias("n"),
                       F.sum(F.when(col("decision") != "aprobar", 1).otherwise(0)).alias("capt"),
                       F.sum(F.when(col("decision") == "bloquear", 1).otherwise(0)).alias("bloq"))
                  .collect()):
            filas_tip.append((str(ref), r["tipo_fraude_simulado"], int(r["n"]), int(r["capt"]),
                              float(r["capt"]) / r["n"], float(r["bloq"]) / r["n"]))
        if filas_tip:
            esquema = StructType([
                StructField("ventana_hasta_sim", StringType()), StructField("tipologia", StringType()),
                StructField("n_fraudes", IntegerType()), StructField("n_capturados", IntegerType()),
                StructField("recall_revision_o_bloqueo", DoubleType()), StructField("recall_bloqueo", DoubleType()),
            ])
            (spark.createDataFrame(filas_tip, esquema)
             .withColumn("timestamp_calculo", current_timestamp())
             .write.format("delta").mode("append").option("mergeSchema", "true").save(DELTA_RECALL_TIPOLOGIA_PATH))
            for f in sorted(filas_tip, key=lambda x: str(x[1])):
                print(f"[DTRO] recall {f[1]}: {f[4]:.2f} (n={f[2]})")

        if n_fraudes >= MIN_FILAS_VENTANA:
            capturados = fraudes.filter(col("decision") != "aprobar").count()
            recall_actual = capturados / n_fraudes
            if baseline.get("recall_baseline") is None:
                baseline["recall_baseline"] = recall_actual
                _guardar_baseline(baseline)
                print(f"[DTRO] Recall baseline fijado en {recall_actual:.3f} (primera vez con suficiente ground truth)")
            else:
                caida = baseline["recall_baseline"] - recall_actual
                if caida > UMBRAL_CAIDA_RECALL:
                    alertas.append(("drift_desempeno", "recall_fraude", baseline["recall_baseline"], recall_actual,
                                     f"Recall cayo de {baseline['recall_baseline']:.3f} a {recall_actual:.3f} "
                                     f"(caida de {caida:.3f} > umbral {UMBRAL_CAIDA_RECALL}) sobre {n_fraudes} fraudes reales"))
        else:
            print(f"[DTRO] Solo {n_fraudes} fraudes evaluados en la ventana -- insuficiente para drift de desempeño")
    except Exception as e:
        print(f"[DTRO] Sin {DELTA_EVALUADAS_PATH} todavia (¿capa3b_aprendizaje_bandit.py ya proceso ground truth?): {e}")

    if alertas:
        esquema_al = StructType([
            StructField("tipo_alerta", StringType()), StructField("metrica", StringType()),
            StructField("valor_baseline", DoubleType()), StructField("valor_actual", DoubleType()),
            StructField("detalle", StringType()),
        ])
        (
            spark.createDataFrame(alertas, esquema_al)
            .withColumn("ventana_hasta_sim", lit(str(ref)))
            .withColumn("timestamp_alerta", current_timestamp())
            .write.format("delta").mode("append").option("mergeSchema", "true").save(DELTA_ALERTAS_PATH)
        )
        print(f"[DTRO] {len(alertas)} alerta(s) de drift registrada(s) en {DELTA_ALERTAS_PATH}:")
        for a in alertas:
            print(f"  - {a[0]} / {a[1]}: {a[4]}")
    else:
        print(f"[DTRO] Sin drift significativo {detalle_ventana} ({n_reciente} decisiones).")


if __name__ == "__main__":
    main()
