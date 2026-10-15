"""prueba_delta_util.py -- prueba CON Spark (local, sin cluster) de delta_util.py (5.4).

Spark 3.5 + Delta 3.1 = las versiones de DBR 14.3. No corre en Windows sin winutils.exe; se corre
en Azure Cloud Shell (Linux, trae Java), en ~/fase5/ReposDoc/Jobs:
    pip install --user pyspark==3.5.0 delta-spark==3.1.0     # una vez (~300 MB)
    python3 prueba_delta_util.py
La primera vez descarga de Maven los jars de Delta. Usa una tabla en /tmp que borra al empezar.
Verifica: crea la tabla si no existe, deduplica dentro del lote, un reintento del mismo lote no
agrega nada, solo inserta lo nuevo, no sobrescribe filas existentes, y acepta una columna nueva.
"""
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from delta import configure_spark_with_delta_pip  # noqa: E402
from pyspark.sql import SparkSession  # noqa: E402
from pyspark.sql.types import StructType, StructField, StringType, DoubleType  # noqa: E402

from delta_util import insertar_sin_duplicados  # noqa: E402

ruta = "/tmp/prueba_delta_util_tabla"
shutil.rmtree(ruta, ignore_errors=True)
spark = configure_spark_with_delta_pip(
    SparkSession.builder.master("local[1]").appName("prueba")
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
    .config("spark.ui.enabled", "false")
).getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

S1 = StructType([StructField("event_id", StringType()), StructField("score", DoubleType())])
S2 = StructType(S1.fields + [StructField("factor_nuevo", StringType())])
fallas = []


def contar():
    df = spark.read.format("delta").load(ruta)
    return df.count(), df.select("event_id").distinct().count(), df.columns


def chk(nombre, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + nombre + (f"  {extra}" if extra else ""))
    if not cond:
        fallas.append(nombre)


lote1 = spark.createDataFrame([("e1", 0.1), ("e2", 0.2), ("e2", 0.2)], S1)
insertar_sin_duplicados(spark, lote1, ruta)
n, d, _ = contar()
chk("tabla nueva: crea y deduplica dentro del lote", (n, d) == (2, 2), f"{n} filas / {d} distintos")

insertar_sin_duplicados(spark, lote1, ruta)
n, d, _ = contar()
chk("reintento del mismo lote: no agrega nada", (n, d) == (2, 2), f"{n} filas / {d} distintos")

lote2 = spark.createDataFrame([("e2", 0.9, "x"), ("e3", 0.3, "y")], S2)
insertar_sin_duplicados(spark, lote2, ruta)
n, d, cols = contar()
chk("lote con solapamiento: inserta solo lo nuevo", (n, d) == (3, 3), f"{n} filas / {d} distintos")
chk("evolucion de esquema: columna nueva agregada", "factor_nuevo" in cols, str(cols))
e2 = spark.read.format("delta").load(ruta).where("event_id = 'e2'").first()
chk("una fila existente no se sobrescribe", e2["score"] == 0.2, str(e2))

spark.stop()
print("\nRESULTADO:", "TODO OK" if not fallas else "HAY FALLAS")
sys.exit(1 if fallas else 0)
