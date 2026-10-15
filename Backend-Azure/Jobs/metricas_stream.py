"""
metricas_stream.py -- Python puro (sin Spark). Convierte los reportes de progreso de un
StreamingQuery (query.recentProgress, lista de dicts) en filas para la tabla Delta de metricas
de CAL (5.2). Separado de capa1_cal.py para poder probarlo sin cluster (pruebas_jobs.py) y con
reportes reales de Spark (prueba_cal_spark.py).
"""
from typing import Any, Dict, Iterable, List, Set, Tuple

# Orden de columnas = SCHEMA_METRICAS_CAL de capa1_cal.py
COLUMNAS = ("batch_id", "momento_real", "filas_entrada", "filas_descartadas_watermark", "duracion_ms", "watermark")


def filas_de_progreso(progresos: Iterable[Dict[str, Any]], registrados: Set[int]) -> List[Tuple]:
    """Una fila por micro-lote no registrado todavia. Se saltan los reportes "en reposo" (sin
    filas de entrada ni descartes): pueden repetir el batchId del proximo lote real, y
    registrarlos primero haria saltar ese lote."""
    filas, vistos = [], set(registrados)
    for p in progresos:
        bid = int(p["batchId"])
        if bid in vistos:
            continue
        descartadas = sum(int(op.get("numRowsDroppedByWatermark") or 0) for op in p.get("stateOperators") or [])
        entrada = int(p.get("numInputRows") or 0)
        if not (entrada or descartadas):
            continue
        vistos.add(bid)
        filas.append((bid, p.get("timestamp"), entrada, descartadas,
                      int((p.get("durationMs") or {}).get("triggerExecution") or 0),
                      (p.get("eventTime") or {}).get("watermark")))
    return filas
