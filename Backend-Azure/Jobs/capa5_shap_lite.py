"""
[v3 - generador por tipologias] CAMBIOS RESPECTO A v1:
  - Los 13 factores y pesos vienen de reglas_score (misma fuente que CADS): antes PESOS estaba
    duplicado y se desincronizaba en silencio.
  - Una columna contrib_<factor> por factor (13), mas timestamp_evento.
  - Solo se explican decisiones aun NO explicadas (left_anti por event_id): antes la ventana de
    1 dia (tiempo real) re-explicaba y duplicaba filas en cada corrida y, con el reloj acelerado,
    cubria todo el historico.
  - Sigue siendo descomposicion aditiva exacta del heuristico, NO SHAP (ver advertencia).

Capa 5 - "SHAP-lite" / XAI -- VERSION MINIMA HONESTA. LEER ESTA
ADVERTENCIA ANTES DE CITAR ESTO EN LA TESIS COMO "SHAP":

    ESTO NO ES SHAP. No se usa la libreria `shap`, no se calculan
    valores de Shapley (teoria de juegos cooperativos), y no hay un
    modelo entrenado (LightGBM u otro) que explicar -- porque ese
    modelo TODAVIA NO EXISTE (`calcular_score_riesgo` en
    capa3_cads.py sigue siendo un placeholder heuristico explicito,
    y Capa 4/DTRO en su version minima viable NO entrena nada, solo
    mide drift).

    Lo que SI hace este archivo: como `calcular_score_riesgo` es una
    SUMA PONDERADA explicita y conocida (no una caja negra), su
    "explicacion" es una DESCOMPOSICION ADITIVA EXACTA -- cada factor
    de entrada (monto_anomalo_vs_historico, proveedor_poco_conectado,
    forma_parte_de_ciclo, es_relacion_nueva) ya tiene un peso fijo en
    el codigo; este job simplemente lo hace explicito por evento, en
    vez de dejarlo implicito dentro de una funcion. Es exacto (las
    contribuciones suman el score final, la propiedad de "eficiencia"
    que SHAP tambien exige), pero es trivial de calcular precisamente
    PORQUE el heuristico ya es transparente -- no hay ninguna caja
    negra que abrir todavia.

    LA SEGUNDA OBSERVACION DE AVANCE (mitigacion #4) define "SHAP-lite
    minimo" como "computo barato sobre el modelo LightGBM una vez este
    entrenado". Ese modelo no existe aun, asi que ESTE archivo NO
    cumple esa definicion todavia -- es un peldano intermedio honesto,
    no el reemplazo. Cuando exista un modelo entrenado real, este
    archivo debe reemplazarse por algo del tipo:

        import shap
        explainer = shap.TreeExplainer(modelo_entrenado)
        valores_shap = explainer.shap_values(X_batch)

    Mientras eso no exista, en el capitulo de metodologia/resultados
    de la tesis esto debe describirse como "descomposicion aditiva del
    score heuristico", NUNCA como "explicabilidad SHAP" a secas -- un
    revisor familiarizado con XAI (relevante para Q1/Q2 y para el
    cumplimiento declarado de la Ley N.o 31814 citado en el Acta)
    detectaria esa imprecision de inmediato.

Entra:  ENV.delta("decisiones_cads") (escribe capa3_cads.py)
Sale:   ENV.delta("explicaciones_shap_lite") (una fila por evento con la
        contribucion de cada factor)

DECISION DE COSTO (Opcion A): job BATCH programado (diario), no
streaming -- explicar decisiones no necesita hacerse en tiempo real
para los fines de este MVP. Sin infraestructura nueva.
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, current_timestamp
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, TimestampType
import os
import sys
sys.path.append(os.environ["PIPELINE_SRC"])  # carpeta de codigo del entorno; la inyecta setup_databricks_job.sh
import entorno as ENV  # noqa: E402 -- falla si PIPELINE_ENTORNO falta (ver entorno.py)
import reglas_score as RS  # noqa: E402

spark = SparkSession.builder.appName("Capa5-SHAPLite-Honesto").getOrCreate()

DELTA_DECISIONES_PATH = ENV.delta("decisiones_cads")
DELTA_EXPLICACIONES_PATH = ENV.delta("explicaciones_shap_lite")

PESOS = RS.PESOS
MAX_FILAS_POR_CORRIDA = 200000  # tope de seguridad para collect() en el driver


def _descomponer(fila) -> tuple:
    """Descomposicion aditiva exacta (ver RS.descomponer). Los factores son las columnas
    booleanas que CADS escribio en decisiones_cads."""
    return RS.descomponer({f: bool(fila[f]) for f in PESOS})


def main():
    try:
        df = spark.read.format("delta").load(DELTA_DECISIONES_PATH)
    except Exception as e:
        print(f"[SHAP-lite] No se pudo leer {DELTA_DECISIONES_PATH} todavia: {e}")
        return

    # Solo decisiones sin explicacion previa (idempotente)
    try:
        ya = spark.read.format("delta").load(DELTA_EXPLICACIONES_PATH).select("event_id")
        df = df.join(ya, "event_id", "left_anti")
    except Exception:
        pass  # primera corrida: la tabla de explicaciones aun no existe

    filas = df.limit(MAX_FILAS_POR_CORRIDA).collect()
    if not filas:
        print("[SHAP-lite] Sin decisiones nuevas -- nada que explicar.")
        return

    filas_explicadas = []
    acumulador_importancia = {factor: 0.0 for factor in PESOS}
    desajustes = 0

    for fila in filas:
        contribuciones, score_recalculado = _descomponer(fila)
        for factor, c in contribuciones.items():
            acumulador_importancia[factor] += abs(c)
        filas_explicadas.append((
            fila["event_id"], fila["comprador_id"], fila["proveedor_id"], fila["timestamp_evento"],
            float(fila["score_riesgo"]), fila["decision"],
            *[float(contribuciones[f]) for f in PESOS],
        ))
        # Sanity check: la descomposicion debe reproducir el score que CADS ya calculo
        if abs(score_recalculado - fila["score_riesgo"]) > 1e-6:
            desajustes += 1
            if desajustes <= 5:
                print(f"[SHAP-lite] ADVERTENCIA: descomposicion no coincide con score original "
                      f"para {fila['event_id']} ({score_recalculado} vs {fila['score_riesgo']}) "
                      "-- reglas_score.py cambio despues de que CADS decidio")

    esquema = StructType(
        [StructField("event_id", StringType()), StructField("comprador_id", StringType()),
         StructField("proveedor_id", StringType()), StructField("timestamp_evento", TimestampType()),
         StructField("score_riesgo", DoubleType()), StructField("decision", StringType())]
        + [StructField(f"contrib_{f}", DoubleType()) for f in PESOS]
    )
    (
        spark.createDataFrame(filas_explicadas, esquema)
        .withColumn("timestamp_explicacion", current_timestamp())
        .write.format("delta").mode("append").option("mergeSchema", "true").save(DELTA_EXPLICACIONES_PATH)
    )

    n = len(filas_explicadas)
    print(f"[SHAP-lite] {n} eventos explicados (descomposicion aditiva, NO SHAP real -- ver docstring). "
          f"Desajustes con el score original: {desajustes}.")
    print("[SHAP-lite] Importancia 'lite' agregada (promedio de |contribucion|):")
    for factor, total in sorted(acumulador_importancia.items(), key=lambda kv: -kv[1]):
        print(f"  - {factor}: {total / n:.4f}")


if __name__ == "__main__":
    main()
