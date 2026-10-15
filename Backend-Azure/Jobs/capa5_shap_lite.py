"""
Capa 5 - explicabilidad. [4.1c] AHORA SI CALCULA SHAP DEL MODELO QUE DECIDE.

Desde 4.1b, CADS decide con la probabilidad del modelo v3 (score_riesgo) y guarda al lado la
heuristica (score_heuristica). Este job explica las dos, cada una contra SU score:

  1. SHAP del modelo: valores de Shapley por TreeSHAP "path-dependent" (Lundberg et al. 2018,
     algoritmo 2), en LOG-ODDS, sobre los mismos arboles que usa CADS (modelo_riesgo.explicar_matriz)
     y sobre la entrada EXACTA con la que se decidio (columna x_modelo de decisiones_cads).
     Cobertura de cada nodo = su conteo de muestras de entrenamiento. Propiedad de eficiencia:
     shap_valor_base + sum(shap_modelo) = logit(score_riesgo); se verifica por fila (desajustes).
     Validado en local contra Shapley EXACTO por enumeracion de subconjuntos (2,6e-15,
     src/validacion/validar_treeshap.py). NO se usa la libreria `shap`: (a) el runtime del cluster
     no puede abrir el .joblib (numpy 2 vs 1.23, ver modelo_riesgo.py) y (b) medido en local,
     shap 0.51 no reproduce la salida de este modelo (error de eficiencia 5,5 en log-odds: no
     maneja las divisiones categoricas internas del HistGradientBoosting). Para la tesis: "valores
     SHAP (TreeSHAP path-dependent) del modelo de riesgo, implementacion propia validada contra
     Shapley exacto".
  2. Descomposicion aditiva de la HEURISTICA (lo que hacia antes este job, con la advertencia de
     siempre: NO es SHAP, es la suma ponderada explicita de reglas_score), ahora verificada contra
     score_heuristica -- contra score_riesgo dejaria de cuadrar en todas las filas desde 4.1b.

Entra:  ENV.delta("decisiones_cads") (escribe capa3_cads.py) + el modelo de Blob (mismo archivo y
        misma huella que CADS: reglas_score.MODELO_BLOB_NAME / MODELO_SHA256).
Sale:   ENV.delta("explicaciones_shap_lite"): por evento, shap_modelo (array en el orden de
        columnas del modelo), shap_valor_base, shap_top (las 5 de mayor |phi|) y contrib_<factor>.

Costo: ~30 ms por fila en el driver (medido en local): 14 dias ~2 min, 182 dias ~30 min, dentro
del timeout de 1 h del job batch. Sin infraestructura nueva ni librerias nuevas.

Historico (v3 previo a 4.1c): una columna contrib_<factor> por factor; solo se explican
decisiones aun NO explicadas (left_anti por event_id), para no duplicar filas entre corridas.
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import current_timestamp
from pyspark.sql.types import (StructType, StructField, StringType, DoubleType, TimestampType,
                               ArrayType)
from azure.storage.blob import BlobServiceClient
import numpy as np
import os
import sys
sys.path.append(os.environ["PIPELINE_SRC"])  # carpeta de codigo del entorno; la inyecta setup_databricks_job.sh
import entorno as ENV  # noqa: E402 -- falla si PIPELINE_ENTORNO falta (ver entorno.py)
import reglas_score as RS  # noqa: E402
import modelo_riesgo as MR  # noqa: E402

spark = SparkSession.builder.appName("Capa5-SHAP-modelo").getOrCreate()

DELTA_DECISIONES_PATH = ENV.delta("decisiones_cads")
DELTA_EXPLICACIONES_PATH = ENV.delta("explicaciones_shap_lite")
BLOB_CONN_STR = dbutils.secrets.get(scope="fraude-b2b", key="blob-storage-conn-str")
BLOB_MODELO_NAME = ENV.blob(RS.MODELO_BLOB_NAME)

PESOS = RS.PESOS
MAX_FILAS_POR_CORRIDA = 200000  # tope de seguridad para collect() en el driver
N_TOP = 5
TOL_EFICIENCIA = 1e-9


def _cargar_modelo():
    contenedor = BlobServiceClient.from_connection_string(BLOB_CONN_STR).get_container_client(ENV.BLOB_CONTAINER)
    return MR.cargar(contenedor.download_blob(BLOB_MODELO_NAME).readall(), RS.MODELO_SHA256)


def _top(phi, columnas):
    orden = np.argsort(-np.abs(phi))[:N_TOP]
    return ";".join(f"{columnas[i]}:{phi[i]:+.4f}" for i in orden)


def main():
    try:
        df = spark.read.format("delta").load(DELTA_DECISIONES_PATH)
    except Exception as e:
        print(f"[SHAP] No se pudo leer {DELTA_DECISIONES_PATH} todavia: {e}")
        return

    # Solo decisiones sin explicacion previa (idempotente)
    try:
        ya = spark.read.format("delta").load(DELTA_EXPLICACIONES_PATH).select("event_id")
        df = df.join(ya, "event_id", "left_anti")
    except Exception:
        pass  # primera corrida: la tabla de explicaciones aun no existe

    filas = df.limit(MAX_FILAS_POR_CORRIDA).collect()
    if not filas:
        print("[SHAP] Sin decisiones nuevas -- nada que explicar.")
        return

    modelo = _cargar_modelo()
    columnas = modelo["columnas"]
    base = MR.valor_base(modelo)
    tiene_x = [("x_modelo" in f.asDict() and f["x_modelo"] is not None
                and f["modelo_version"] == RS.MODELO_VERSION) for f in filas]
    con_x = [f for f, t in zip(filas, tiene_x) if t]
    X = np.array([[np.nan if v is None else v for v in f["x_modelo"]] for f in con_x], dtype=float)
    phi = MR.explicar_matriz(X, modelo) if len(con_x) else np.zeros((0, len(columnas)))
    phi_por_id = {f["event_id"]: phi[i] for i, f in enumerate(con_x)}

    filas_explicadas = []
    imp_modelo = np.zeros(len(columnas))
    imp_heuristica = {factor: 0.0 for factor in PESOS}
    desajustes_modelo = desajustes_heuristica = 0
    for fila in filas:
        contribuciones, score_recalculado = RS.descomponer({f: bool(fila[f]) for f in PESOS})
        for factor, c in contribuciones.items():
            imp_heuristica[factor] += abs(c)
        score_h = fila["score_heuristica"] if "score_heuristica" in fila.asDict() else None
        if score_h is not None and abs(score_recalculado - score_h) > 1e-6:
            desajustes_heuristica += 1
        p = phi_por_id.get(fila["event_id"])
        shap_modelo = shap_top = None
        if p is not None:
            imp_modelo += np.abs(p)
            s = min(max(float(fila["score_riesgo"]), 1e-15), 1 - 1e-15)
            if abs(base + p.sum() - np.log(s / (1 - s))) > TOL_EFICIENCIA:
                desajustes_modelo += 1
                if desajustes_modelo <= 5:
                    print(f"[SHAP] ADVERTENCIA: base + sum(phi) != logit(score_riesgo) en {fila['event_id']}")
            shap_modelo, shap_top = [float(v) for v in p], _top(p, columnas)
        filas_explicadas.append((
            fila["event_id"], fila["comprador_id"], fila["proveedor_id"], fila["timestamp_evento"],
            float(fila["score_riesgo"]), fila["decision"],
            *[float(contribuciones[f]) for f in PESOS],
            None if score_h is None else float(score_h),
            float(base) if p is not None else None, shap_modelo, shap_top,
            RS.MODELO_VERSION if p is not None else None,
        ))

    esquema = StructType(
        [StructField("event_id", StringType()), StructField("comprador_id", StringType()),
         StructField("proveedor_id", StringType()), StructField("timestamp_evento", TimestampType()),
         StructField("score_riesgo", DoubleType()), StructField("decision", StringType())]
        + [StructField(f"contrib_{f}", DoubleType()) for f in PESOS]
        + [StructField("score_heuristica", DoubleType()), StructField("shap_valor_base", DoubleType()),
           StructField("shap_modelo", ArrayType(DoubleType())), StructField("shap_top", StringType()),
           StructField("modelo_version", StringType())]
    )
    (
        spark.createDataFrame(filas_explicadas, esquema)
        .withColumn("timestamp_explicacion", current_timestamp())
        .write.format("delta").mode("append").option("mergeSchema", "true").save(DELTA_EXPLICACIONES_PATH)
    )

    n, n_m = len(filas_explicadas), len(con_x)
    print(f"[SHAP] {n} eventos; SHAP del modelo {RS.MODELO_VERSION} en {n_m} (sin x_modelo: {n - n_m}). "
          f"Desajustes de eficiencia del modelo: {desajustes_modelo}; de la heuristica: {desajustes_heuristica}.")
    if n_m:
        print(f"[SHAP] Importancia global del modelo (promedio de |SHAP|, log-odds; valor base {base:.4f}):")
        for i in np.argsort(-imp_modelo)[:15]:
            print(f"  - {columnas[i]}: {imp_modelo[i] / n_m:.4f}")
    print("[SHAP] Heuristica (descomposicion aditiva, NO SHAP), promedio de |contribucion|:")
    for factor, total in sorted(imp_heuristica.items(), key=lambda kv: -kv[1]):
        print(f"  - {factor}: {total / n:.4f}")


if __name__ == "__main__":
    main()
