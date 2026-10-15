"""
cal_ventanas.py -- ventanas y agregacion de CAL (capa1_cal.py), separadas para probarlas con Spark
sin Event Hubs (prueba_cal_spark.py importa ESTE codigo, no una copia).

Fase 5, item 5.10 (docs/roadmap_correccion.md): antes CAL tenia tres ramas (una por nivel de
riesgo, cada una con su window()) unidas con unionByName, y cada rama leia el hub por separado:
metricas_cal sumo 12330 filas de entrada para 4110 eventos en la corrida de 5.2. Spark no admite
una duracion de ventana distinta por fila ni varias window() en una misma proyeccion, asi que la
ventana se calcula a mano: tumbling alineada a epoch, en microsegundos enteros (la misma
aritmetica que window(): inicio = ts - (ts mod duracion)). Una sola rama, una sola lectura.

Watermark: va sobre el FIN de la ventana (columna de agrupacion, necesaria para que Spark libere
el estado) con margen = ventana mas larga + atraso real tolerado. Con eso el umbral de descarte
nunca supera al de antes (max(fin) - margen <= max(timestamp) - atraso): no se descarta ningun
evento que antes no se descartara. Costo: el estado de cada ventana se libera mas tarde (minutos
reales a escala 3600; memoria minima). La salida en modo update no espera al cierre: no cambia la
latencia.
"""
from pyspark.sql.functions import avg, coalesce, col, count, expr, lit, max as spark_max, max_by, struct

# Duracion de las ventanas por nivel de riesgo preliminar, en horas SIMULADAS (5.2: no dependen de
# RELOJ_ESCALA). HIPOTESIS DE DISENO, no calibradas con datos reales (CLAUDE.md #4.7).
VENTANA_HORAS_SIM = {"alto": 300, "medio": 120, "bajo": 30}
# Atraso de ENTREGA tolerado (segundos REALES): se convierte a tiempo simulado con RELOJ_ESCALA.
WATERMARK_SEG_REALES = 120


def _micros(horas):
    return int(horas * 3600 * 1_000_000)


def asignar_ventana(df):
    """Agrega ventana_inicio / ventana_fin (TimestampType) segun riesgo_preliminar:
    >= 3 alto, 1-2 medio, 0 bajo (los mismos cortes que las tres ramas anteriores)."""
    # Funciones SQL (unix_micros / timestamp_micros existen desde Spark 3.1), enteros de 64 bits:
    # sin redondeo de punto flotante en el borde de una ventana.
    dur = (f"CASE WHEN riesgo_preliminar >= 3 THEN {_micros(VENTANA_HORAS_SIM['alto'])}L "
           f"WHEN riesgo_preliminar >= 1 THEN {_micros(VENTANA_HORAS_SIM['medio'])}L "
           f"ELSE {_micros(VENTANA_HORAS_SIM['bajo'])}L END")
    inicio = f"(unix_micros(timestamp) - pmod(unix_micros(timestamp), {dur}))"
    return (df.withColumn("ventana_inicio", expr(f"timestamp_micros({inicio})"))
              .withColumn("ventana_fin", expr(f"timestamp_micros({inicio} + {dur})")))


def margen_watermark(escala_reloj):
    """Margen del watermark sobre ventana_fin, en segundos simulados (texto para withWatermark)."""
    seg = max(VENTANA_HORAS_SIM.values()) * 3600 + WATERMARK_SEG_REALES * escala_reloj
    return f"{int(seg)} seconds"


# 5.3: orden total para elegir "el evento mas reciente" de la ventana sin depender del orden de
# llegada (event_id desempata dos eventos con el mismo timestamp simulado).
def _orden_reciente():
    return struct(col("timestamp"), col("event_id"))


def agregar_contexto(df):
    """Agregacion por (comprador_id, proveedor_id, ventana) -- correlaciona la RELACION."""
    orden = _orden_reciente()
    return (
        df.groupBy("comprador_id", "proveedor_id", "ventana_inicio", "ventana_fin")
        .agg(
            count("event_id").alias("num_eventos_en_ventana"),
            avg("monto").alias("monto_promedio_ventana"),
            spark_max("monto").alias("monto_max_ventana"),
            spark_max("riesgo_preliminar").alias("riesgo_max_ventana"),
            # grafo: agregados por maximo (el evento que cierra un ciclo no es necesariamente el primero)
            spark_max("grafo.grado_conectividad_comprador").alias("g_grado_comprador"),
            spark_max("grafo.grado_conectividad_proveedor").alias("g_grado_proveedor"),
            spark_max(coalesce(col("grafo.forma_parte_de_ciclo"), lit(False)).cast("int")).alias("g_ciclo"),
            spark_max("grafo.longitud_ciclo_detectado").alias("g_longitud_ciclo"),
            spark_max("grafo.reciprocidad").alias("g_reciprocidad"),
            spark_max("grafo.atributos_compartidos_n").alias("g_atributos"),
            max_by("relacion_historica", orden).alias("relacion_historica"),
            max_by("categoria", orden).alias("categoria"),
            max_by("event_id", orden).alias("event_id_representativo"),
            spark_max("timestamp").alias("ts_max_ventana"),
            spark_max("s_dispositivo_riesgo").alias("s_dispositivo_riesgo"),
            spark_max("s_fuera_horario").alias("s_fuera_horario"),
            spark_max("s_rafaga").alias("s_rafaga"),
            spark_max("s_documento_anomalo").alias("s_documento_anomalo"),
            spark_max("s_cuenta_sospechosa").alias("s_cuenta_sospechosa"),
            spark_max("s_atributos_compartidos").alias("s_atributos_compartidos"),
            spark_max("s_paso_rapido").alias("s_paso_rapido"),
            spark_max("s_proveedor_nuevo").alias("s_proveedor_nuevo"),
        )
    )
