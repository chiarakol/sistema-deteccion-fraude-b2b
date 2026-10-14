"""
delta_util.py -- escritura idempotente por event_id en los sinks Delta (5.4, hallazgo C4).

Antes CADS y 3b hacian `mode("append")`: si Spark reintentaba un lote de foreachBatch, o si el
productor reenviaba un evento (5.5 agrega reintentos), la tabla quedaba con filas duplicadas y
las metricas se inflaban sin aviso. Ahora cada lote:
  1. se deduplica por event_id dentro del propio lote, y
  2. se inserta con MERGE "solo si el event_id no existe" (whenNotMatchedInsertAll).
Re-ejecutar el mismo lote no agrega nada. La primera escritura (tabla inexistente) la crea.

Evolucion de esquema: el append usaba mergeSchema=true (p. ej. si reglas_score.FACTORES suma un
factor, aparece una columna nueva). MERGE no acepta esa opcion; en DBR 14.3 el equivalente es
spark.databricks.delta.schema.autoMerge.enabled, que se activa aqui para la sesion del job.

Cada tabla tiene UN solo escritor (decisiones_cads: CADS; decisiones_evaluadas: 3b), asi que no
hay conflictos de concurrencia entre MERGEs.
"""
from delta.tables import DeltaTable


def insertar_sin_duplicados(spark, df, ruta, clave="event_id"):
    """Inserta en la tabla Delta de `ruta` solo las filas cuyo `clave` todavia no existe."""
    df = df.dropDuplicates([clave])
    if not DeltaTable.isDeltaTable(spark, ruta):
        df.write.format("delta").mode("append").option("mergeSchema", "true").save(ruta)
        return
    spark.conf.set("spark.databricks.delta.schema.autoMerge.enabled", "true")
    (
        DeltaTable.forPath(spark, ruta).alias("t")
        .merge(df.alias("s"), f"t.{clave} = s.{clave}")
        .whenNotMatchedInsertAll()
        .execute()
    )
