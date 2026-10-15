"""prueba_cal_spark.py -- prueba CON Spark (local, sin cluster) de lo que 5.2/5.3 cambiaron en CAL.

Spark 3.5 = la version de DBR 14.3. Como prueba_delta_util.py, no corre en Windows: se corre en
Azure Cloud Shell, en ~/fase5/ReposDoc/Jobs:
    pip install --user pyspark==3.5.0        # una vez (ya instalado si se corrio prueba_delta_util.py)
    python3 prueba_cal_spark.py
Verifica, con las MISMAS expresiones que usa capa1_cal.py:
  1. max_by(..., struct(timestamp, event_id)) toma el evento mas reciente y desempata por event_id
     sin depender del orden de las filas (5.3), tambien en una agregacion de streaming en modo update.
  2. ts_max_ventana sobrevive to_json -> from_json(CONTEXTO_CAL_SCHEMA) y su cast a double es el
     epoch del evento (lo que 2a/2b guardan y CADS compara, 5.2).
  3. Un evento tardio respecto del watermark aparece en numRowsDroppedByWatermark y
     metricas_stream.filas_de_progreso lo cuenta (metricas de CAL, 5.2).
  4-6. (5.10) Con el codigo REAL de cal_ventanas.py: la ventana asignada por fila da la MISMA
     salida que las tres ramas con window() (bordes incluidos); en streaming el origen se cuenta UNA
     vez; el watermark sobre ventana_fin conserva un evento 10 h tarde, descarta (y cuenta) uno 900 h
     tarde, decide igual que el CAL anterior para ambos y nunca descarta mas que el.
No reemplaza la corrida en el entorno test: no hay Event Hubs ni Redis aqui.
"""
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pyspark.sql import SparkSession  # noqa: E402
from pyspark.sql.functions import col, from_json, max as spark_max, max_by, struct, to_json, window  # noqa: E402
from pyspark.sql.types import DoubleType, StringType, StructField, StructType, TimestampType  # noqa: E402

from metricas_stream import filas_de_progreso  # noqa: E402
from schema_eventos import CONTEXTO_CAL_SCHEMA  # noqa: E402

spark = (SparkSession.builder.master("local[1]").appName("prueba-cal")
         .config("spark.ui.enabled", "false").config("spark.sql.session.timeZone", "UTC")
         .config("spark.sql.shuffle.partitions", "1").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")
fallas = []


def chk(nombre, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + nombre + (f"  {extra}" if extra else ""))
    if not cond:
        fallas.append(nombre)


ESQ = StructType([StructField("event_id", StringType()), StructField("comprador_id", StringType()),
                  StructField("proveedor_id", StringType()), StructField("timestamp", TimestampType()),
                  StructField("categoria", StringType()), StructField("monto", DoubleType())])
ORDEN_RECIENTE = struct(col("timestamp"), col("event_id"))   # = capa1_cal.py


def t(h):
    return datetime(2026, 1, 1, h, tzinfo=timezone.utc)


def agregar(df):
    return (df.groupBy("comprador_id", "proveedor_id")
            .agg(max_by("categoria", ORDEN_RECIENTE).alias("categoria"),
                 max_by("event_id", ORDEN_RECIENTE).alias("event_id"),
                 spark_max("timestamp").alias("ts_max_ventana")))


# 1. batch: el mas reciente gana; empate de timestamp -> mayor event_id; el orden de entrada no importa
filas = [("e1", "C", "P", t(1), "vieja", 1.0), ("e3", "C", "P", t(5), "nueva_b", 1.0),
         ("e2", "C", "P", t(5), "nueva_a", 1.0)]
r1 = agregar(spark.createDataFrame(filas, ESQ)).first()
r2 = agregar(spark.createDataFrame(list(reversed(filas)), ESQ)).first()
chk("max_by: evento mas reciente, desempate por event_id",
    (r1["event_id"], r1["categoria"]) == ("e3", "nueva_b"), str(r1))
chk("max_by: mismo resultado con las filas en otro orden", r1 == r2, f"{r1} vs {r2}")

# 2. ts_max_ventana -> JSON -> CONTEXTO_CAL_SCHEMA -> epoch
js = agregar(spark.createDataFrame(filas, ESQ)).select(
    to_json(struct("event_id", "comprador_id", "proveedor_id", "ts_max_ventana")).alias("body"))
leido = js.select(from_json(col("body"), CONTEXTO_CAL_SCHEMA).alias("c")).select(
    col("c.ts_max_ventana").cast("double").alias("ts_contexto")).first()
chk("ts_max_ventana sobrevive el viaje JSON y su cast es el epoch del evento",
    leido["ts_contexto"] == t(5).timestamp(), f"{leido['ts_contexto']} vs {t(5).timestamp()}")

# 3. streaming: update + watermark + ventana + max_by; un evento tardio se descarta y se cuenta
base = tempfile.mkdtemp(prefix="prueba_cal_")
entrada = os.path.join(base, "in")
os.makedirs(entrada)
lotes_salida = []


def escribir(nombre, evs):
    with open(os.path.join(entrada, nombre), "w") as fh:
        for e in evs:
            fh.write(json.dumps(e) + "\n")


def ev(eid, h):
    return {"event_id": eid, "comprador_id": "C", "proveedor_id": "P",
            "timestamp": t(h).isoformat(), "categoria": eid, "monto": 1.0}


q = (spark.readStream.schema(ESQ).option("maxFilesPerTrigger", 1).json(entrada)
     .withWatermark("timestamp", "1 hour")
     .groupBy("comprador_id", "proveedor_id", window(col("timestamp"), "2 hours"))
     .agg(max_by("event_id", ORDEN_RECIENTE).alias("event_id"), spark_max("timestamp").alias("ts_max_ventana"))
     .writeStream.outputMode("update")
     .foreachBatch(lambda df, bid: lotes_salida.append([r.asDict() for r in df.collect()]))
     .option("checkpointLocation", os.path.join(base, "chk")).start())
escribir("1.json", [ev("a2", 0), ev("a1", 0)])   # ventana [0,2): empate de ts -> a2
q.processAllAvailable()
escribir("2.json", [ev("b1", 10)])               # watermark pasa a 9 h
q.processAllAvailable()
escribir("3.json", [ev("tarde", 1)])             # 1 h < watermark 9 h -> se descarta
q.processAllAvailable()
progreso = q.recentProgress
q.stop()
salida = [r for lote in lotes_salida for r in lote]
chk("streaming update: max_by desempata por event_id dentro de la ventana",
    any(r["event_id"] == "a2" for r in salida) and not any(r["event_id"] == "a1" for r in salida), str(salida))
chk("streaming: el evento tardio no llega a la salida", not any(r["event_id"] == "tarde" for r in salida), str(salida))
met = filas_de_progreso(progreso, set())
chk("metricas: el evento tardio cuenta en filas_descartadas_watermark", sum(m[3] for m in met) == 1, str(met))
chk("metricas: un registro por micro-lote con datos", len(met) == 3 and len({m[0] for m in met}) == 3, str(met))

shutil.rmtree(base, ignore_errors=True)

# ---------------------------------------------------------------------------------------------
# 4-6. 5.10 -- el codigo REAL de CAL (cal_ventanas.py): una sola rama y una sola lectura del hub
# ---------------------------------------------------------------------------------------------
import random  # noqa: E402

from pyspark.sql.functions import window as spark_window  # noqa: E402
from pyspark.sql.types import BooleanType, IntegerType  # noqa: E402

import cal_ventanas as CV  # noqa: E402

GRAFO = StructType([StructField("grado_conectividad_comprador", IntegerType()),
                    StructField("grado_conectividad_proveedor", IntegerType()),
                    StructField("forma_parte_de_ciclo", BooleanType()),
                    StructField("longitud_ciclo_detectado", IntegerType()),
                    StructField("reciprocidad", DoubleType()),
                    StructField("atributos_compartidos_n", IntegerType())])
SENALES = ["s_dispositivo_riesgo", "s_fuera_horario", "s_rafaga", "s_documento_anomalo",
           "s_cuenta_sospechosa", "s_atributos_compartidos", "s_paso_rapido", "s_proveedor_nuevo"]
ESQ_CAL = StructType([StructField("event_id", StringType()), StructField("comprador_id", StringType()),
                      StructField("proveedor_id", StringType()), StructField("timestamp", TimestampType()),
                      StructField("monto", DoubleType()), StructField("categoria", StringType()),
                      StructField("riesgo_preliminar", IntegerType()), StructField("grafo", GRAFO),
                      StructField("relacion_historica", StructType([StructField("num_transacciones_previas", IntegerType())])),
                      *[StructField(s, IntegerType()) for s in SENALES]])
rng = random.Random(7)
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp()


def evento_cal(i, seg, riesgo=None):
    return (f"x{i:05d}", f"C{rng.randrange(6)}", f"P{rng.randrange(4)}",
            datetime.fromtimestamp(T0 + seg, tz=timezone.utc), round(rng.uniform(10, 5000), 2),
            rng.choice(["a", "b"]), riesgo if riesgo is not None else rng.choice([0, 0, 1, 2, 3, 5]),
            (rng.randrange(5), rng.randrange(5), rng.random() < 0.1, rng.randrange(6), rng.random(), rng.randrange(3)),
            (rng.randrange(10),), *[int(rng.random() < 0.2) for _ in SENALES])


# 3000 eventos en 60 dias simulados + eventos justo en el borde de cada tipo de ventana
filas_cal = [evento_cal(i, rng.uniform(0, 60 * 86400)) for i in range(3000)]
for k, (h, r) in enumerate([(30, 0), (120, 1), (300, 3)]):
    filas_cal += [evento_cal(9000 + 10 * k + j, h * 3600 * m, r) for j, m in enumerate((1, 2, 3))]
df_cal = spark.createDataFrame(filas_cal, ESQ_CAL)


def tres_ramas(df):
    """El diseno ANTERIOR (5.2): una window() por nivel de riesgo y union de las tres ramas."""
    def rama(lo, hi, horas):
        return (df.filter((col("riesgo_preliminar") >= lo) & (col("riesgo_preliminar") <= hi))
                .withColumn("v", spark_window(col("timestamp"), f"{int(horas * 3600)} seconds"))
                .withColumn("ventana_inicio", col("v.start")).withColumn("ventana_fin", col("v.end")).drop("v"))
    h = CV.VENTANA_HORAS_SIM
    return rama(3, 99, h["alto"]).unionByName(rama(1, 2, h["medio"])).unionByName(rama(0, 0, h["bajo"]))


from pyspark.sql.functions import round as spark_round  # noqa: E402


def comparable(df):
    # el promedio de doubles puede diferir en el ultimo bit segun el orden de suma de cada plan
    return df.withColumn("monto_promedio_ventana", spark_round("monto_promedio_ventana", 6))


viejo = comparable(CV.agregar_contexto(tres_ramas(df_cal)))
nuevo = comparable(CV.agregar_contexto(CV.asignar_ventana(df_cal)))
dif1, dif2 = viejo.exceptAll(nuevo).count(), nuevo.exceptAll(viejo).count()
chk("5.10 batch: misma salida que las tres ramas (3009 eventos, bordes de ventana incluidos)",
    dif1 == 0 and dif2 == 0 and nuevo.count() == viejo.count() > 0,
    f"solo en viejo {dif1}, solo en nuevo {dif2}, filas {nuevo.count()}/{viejo.count()}")

# streaming: filas de ENTRADA por diseno (una sola lectura vs tres) y descartes por watermark
base2 = tempfile.mkdtemp(prefix="prueba_cal_510_")


def correr_stream(nombre, construir, lotes_eventos):
    entrada2 = os.path.join(base2, nombre, "in")
    os.makedirs(entrada2)
    salida2 = []
    df_in = spark.readStream.schema(ESQ_CAL).option("maxFilesPerTrigger", 1).json(entrada2)
    q2 = (construir(df_in).writeStream.outputMode("update")
          .foreachBatch(lambda d, b: salida2.extend(r.asDict() for r in d.collect()))
          .option("checkpointLocation", os.path.join(base2, nombre, "chk")).start())
    for n, lote in enumerate(lotes_eventos):
        spark.createDataFrame(lote, ESQ_CAL).write.mode("overwrite").json(os.path.join(base2, "tmp"))
        for f in os.listdir(os.path.join(base2, "tmp")):
            if f.endswith(".json"):
                shutil.move(os.path.join(base2, "tmp", f), os.path.join(entrada2, f"{n}-{f}"))
        q2.processAllAvailable()
    prog = q2.recentProgress
    q2.stop()
    return salida2, filas_de_progreso(prog, set())


ESCALA_PRUEBA = 1.0   # margen = 300 h + 120 s reales x 1
lote_a = [evento_cal(20000 + i, rng.uniform(0, 10 * 86400)) for i in range(200)]
lote_b = [evento_cal(20500, 1000 * 3600, 0)]                     # avanza el reloj a ~1000 h
def en_relacion(ev, c, p):
    return (ev[0], c, p) + ev[3:]


# relaciones propias: que ningun otro evento les gane como "mas reciente" de la ventana
lote_c = [en_relacion(evento_cal(20600, 990 * 3600, 0), "C_tarde", "P1"),   # 10 h tarde: el nuevo lo conserva
          en_relacion(evento_cal(20601, 100 * 3600, 0), "C_tarde", "P2")]   # 900 h tarde: se descarta
sal_n, met_n = correr_stream("nuevo", lambda d: CV.agregar_contexto(
    CV.asignar_ventana(d).withWatermark("ventana_fin", CV.margen_watermark(ESCALA_PRUEBA))),
    [lote_a, lote_b, lote_c])
def tres_ramas_stream(d):
    """Referencia FIEL del CAL anterior en streaming: agrupa por la estructura window() completa.
    (Un primer intento separaba window.start/end en columnas sueltas: Spark pierde la marca de
    tiempo de evento y esa referencia quedaba SIN watermark -- no descartaba ni liberaba estado.)"""
    d = d.withWatermark("timestamp", f"{int(CV.WATERMARK_SEG_REALES * ESCALA_PRUEBA)} seconds")

    def rama(lo, hi, horas):
        return (d.filter((col("riesgo_preliminar") >= lo) & (col("riesgo_preliminar") <= hi))
                .withColumn("ventana", spark_window(col("timestamp"), f"{int(horas * 3600)} seconds")))
    h = CV.VENTANA_HORAS_SIM
    u = rama(3, 99, h["alto"]).unionByName(rama(1, 2, h["medio"])).unionByName(rama(0, 0, h["bajo"]))
    return (u.groupBy("comprador_id", "proveedor_id", "ventana")
            .agg(max_by("event_id", struct(col("timestamp"), col("event_id"))).alias("event_id_representativo")))


sal_v, met_v = correr_stream("viejo", tres_ramas_stream, [lote_a, lote_b, lote_c])
entrada_n, entrada_v = sum(m[2] for m in met_n), sum(m[2] for m in met_v)
chk("5.10 streaming: una sola lectura (filas de entrada = eventos publicados)", entrada_n == 203,
    f"nuevo {entrada_n} (esperado 203)")
# Informativo, no PASS/FAIL: con la fuente de archivos local la metrica del diseno de tres ramas
# cuenta una sola vez; en Databricks con Event Hubs midio 3x (12330 para 4110 en 5.2). La
# confirmacion de 5.10 es metricas_cal = 4110 en la corrida de test.
print(f"INFO filas de entrada del diseno anterior con fuente local: {entrada_v} "
      f"(en Databricks/Event Hubs se midio 3x; no se reproduce con archivos)")
ids_n = {r["event_id_representativo"] for r in sal_n}
ids_v = {r["event_id_representativo"] for r in sal_v}
chk("5.10 watermark: evento 10 h tarde se conserva; 900 h tarde se descarta y se cuenta",
    "x20600" in ids_n and "x20601" not in ids_n and sum(m[3] for m in met_n) == 1,
    f"en salida: {sorted(i for i in ids_n if i.startswith('x206'))}, descartes {sum(m[3] for m in met_n)}")
chk("5.10 watermark: misma suerte que el CAL anterior para los dos eventos tardios",
    ("x20600" in ids_n, "x20601" in ids_n) == ("x20600" in ids_v, "x20601" in ids_v),
    f"nuevo {sorted(i for i in ids_n if i.startswith('x206'))} / viejo {sorted(i for i in ids_v if i.startswith('x206'))}")
chk("5.10 watermark: nunca descarta mas que el diseno anterior",
    sum(m[3] for m in met_n) <= sum(m[3] for m in met_v),
    f"nuevo {sum(m[3] for m in met_n)} / viejo {sum(m[3] for m in met_v)}")
shutil.rmtree(base2, ignore_errors=True)

spark.stop()
print("\nRESULTADO:", "TODO OK" if not fallas else "HAY FALLAS")
sys.exit(1 if fallas else 0)
