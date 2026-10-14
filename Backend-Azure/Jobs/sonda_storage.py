"""
sonda_storage.py -- PRUEBA DESECHABLE (Fase 5.1-D). No forma parte del pipeline.

Motivo: en el workspace nuevo (dbw-fraude-b2b-wus3) mount_delta.py fallo con
"FeatureDisabledException: DBFS mounts are not available on this workspace". Antes de cambiar
entorno.py (RAIZ_DELTA = "/mnt/delta") hay que saber si el cluster puede escribir Delta DIRECTO en
el contenedor "delta" de la Storage Account con la clave de la cuenta, y con que esquema:

    abfss://delta@{cuenta}.dfs.core.windows.net/...    (driver ABFS)
    wasbs://delta@{cuenta}.blob.core.windows.net/...   (driver WASB, heredado)

La clave llega en la configuracion del cluster como referencia a secret (la arma sonda_storage.sh);
si con eso falla, se reintenta fijandola en la sesion (spark.conf.set) para distinguir "bloqueado
por el modo de acceso" de "la conf del cluster no se aplico".

Escribe una tabla Delta de 1 fila bajo delta/_sonda/{esquema} (fuera de los prefijos test/tesis),
la lee y la borra. Imprime un resumen; termina con error si ningun esquema funciono.
"""
import os
import sys

from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("sonda-storage").getOrCreate()
try:
    dbutils  # noqa: F821 -- builtin en tareas de Databricks (lo que usan los capa*.py)
    DBUTILS_BUILTIN = True
except NameError:
    from pyspark.dbutils import DBUtils
    dbutils = DBUtils(spark)
    DBUTILS_BUILTIN = False

SECRET_SCOPE = "fraude-b2b"
CONTENEDOR = "delta"

cuenta = os.environ.get("STORAGE_ACCOUNT")
if not cuenta:
    sys.exit("STORAGE_ACCOUNT no esta definida en el cluster (la inyecta sonda_storage.sh).")

print(f"dbutils como builtin (lo que asumen los capa*.py): {DBUTILS_BUILTIN}")
for k in ("spark.databricks.clusterUsageTags.dataSecurityMode",
          "spark.databricks.unityCatalog.enabled",
          "spark.databricks.clusterUsageTags.sparkVersion"):
    try:  # informativo: una conf booleana rechaza un default de texto, asi que se lee sin default
        valor = spark.conf.get(k)
    except Exception:  # noqa: BLE001 -- no definida o no legible; no debe impedir la prueba
        valor = "(no definida)"
    print(f"{k} = {valor}")

ESQUEMAS = {
    "abfss": (f"abfss://{CONTENEDOR}@{cuenta}.dfs.core.windows.net",
              f"fs.azure.account.key.{cuenta}.dfs.core.windows.net"),
    "wasbs": (f"wasbs://{CONTENEDOR}@{cuenta}.blob.core.windows.net",
              f"fs.azure.account.key.{cuenta}.blob.core.windows.net"),
}


def probar(raiz):
    """Escribe, lee y borra una tabla Delta de 1 fila. Devuelve None si todo funciono, o el error."""
    ruta = f"{raiz}/_sonda/tabla"
    try:
        spark.range(1).write.format("delta").mode("overwrite").save(ruta)
        n = spark.read.format("delta").load(ruta).count()
        if n != 1:
            return f"se escribio 1 fila pero se leyeron {n}"
    except Exception as e:  # noqa: BLE001 -- se reporta el error tal cual
        return f"{type(e).__name__}: {str(e).splitlines()[0][:300]}"
    try:
        dbutils.fs.rm(f"{raiz}/_sonda", True)
    except Exception as e:  # noqa: BLE001
        print(f"  (aviso: escritura OK pero no se pudo borrar {raiz}/_sonda: {e})")
    return None


resultados = {}
clave = None
for nombre, (raiz, conf_clave) in ESQUEMAS.items():
    error = probar(raiz)
    modo = "conf del cluster"
    if error:
        print(f"[{nombre}] con conf del cluster: FALLO -> {error}")
        if clave is None:
            clave = dbutils.secrets.get(scope=SECRET_SCOPE, key="blob-storage-account-key")
        spark.conf.set(conf_clave, clave)
        error = probar(raiz)
        modo = "spark.conf.set en la sesion"
    resultados[nombre] = (error, modo)
    print(f"[{nombre}] {'OK (' + modo + ')' if error is None else 'FALLO -> ' + error}")

print("\n=== RESUMEN ===")
for nombre, (error, modo) in resultados.items():
    print(f"  {nombre}: {'OK via ' + modo if error is None else 'NO'}")
if all(error for error, _ in resultados.values()):
    sys.exit("Ningun esquema permitio escribir Delta directo: queda el camino de volumenes de Unity Catalog.")
