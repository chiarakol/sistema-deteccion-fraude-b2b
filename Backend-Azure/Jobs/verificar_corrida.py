#!/usr/bin/env python3
"""
verificar_corrida.py -- SOLO LECTURA. Criterios de exito de 5.1-G (docs/roadmap_correccion.md) sobre
el estado que deja una corrida del pipeline, SIN Spark y sin cluster (la cuota no admite un segundo
cluster, y asi se puede medir con el streaming ya detenido).

Uso (Azure Cloud Shell, con `az` con sesion iniciada):
    pip install --user redis azure-storage-blob      # una vez
    python3 verificar_corrida.py test --features 4110 --ground-truth 4110
    # detalle por event_id (descarga los parquet; necesita `pip install --user pyarrow`):
    python3 verificar_corrida.py test --ground-truth 4110 --exportar ~/fase5/detalle_5_1

CUANDO correrlo: con el streaming TODAVIA vivo (no necesita cluster), dos veces separadas por ~2 min,
y pausar solo cuando decisiones_evaluadas deje de crecer. El generador publica la mayoria de las
etiquetas en una rafaga al detenerse (seed 42 / 14 dias: 3549 de 4110) y 3b tarda varios minutos
en drenarla; medir antes da huerfanos falsos (5.1: 2483 evaluadas al medir, 4100 al final).

Los conteos esperados salen de repetir la corrida en local con DRY_RUN=true (misma semilla y
horizonte: el generador es determinista, P9). Sin ellos solo se reporta lo observado.

Mide:
  1. Redis: claves {entorno}:features:2a:*, :2b:* (deben existir) y {entorno}:pendiente:cads:*
     (decisiones de CADS cuya etiqueta 3b todavia no proceso; tras drenar todo deberian ser ~0).
  2. Delta (contenedor "delta", prefijo {entorno}/): filas de decisiones_cads (CADS decide TODOS
     los eventos de eventos-features, transferencias incluidas: la base es --features) y
     decisiones_evaluadas, leidas del _delta_log (stats.numRecords de los archivos vivos =
     add - remove), sin abrir los parquet.
  3. Huerfanos de 3b: etiquetas publicadas - filas evaluadas (etiqueta que llego cuando CADS
     todavia no habia escrito su `pendiente`; carrera esperada, se reporta su proporcion).
  4. Aislamiento: nada con el prefijo del OTRO entorno en Storage (delta, snapshots) ni en Redis.
  5. (--exportar DIR) Detalle por event_id: lee los parquet vivos de las dos tablas, cuenta filas
     vs event_id distintos (duplicados), filas por event_type, decididos sin evaluar y evaluados
     sin decision, y deja dos CSV en DIR para cruzarlos en local con el dataset de referencia.
     Si Redis existe, guarda tambien pendientes_cads.txt (event_id de cada pendiente:cads):
     correrlo ASI antes de borrar Redis.
Si Redis no existe (se borra entre sesiones, CLAUDE.md 10.4) sus mediciones se omiten con aviso y
el resultado se declara PARCIAL: Delta y el aislamiento de Storage se miden igual.
El estado de las tareas del job (ninguna FAILED) se mira aparte con `databricks jobs get-run`.
Termina con codigo 1 si algun criterio falla.
"""
import argparse
import csv
import io
import json
import os
import subprocess
import sys

RESOURCE_GROUP = "rg-fraude-b2b"        # deben coincidir con deploy_infra.sh / setup_databricks_job.sh
STORAGE_ACCOUNT = "stfraudeb2bsnap"
REDIS_NAME = "redis-fraude-b2b"
CONTENEDORES = ("delta", "snapshots")
UMBRAL_DECISIONES = 0.95                # criterio fijado antes de correr (roadmap, 5.1)

try:
    import redis
    from azure.storage.blob import ContainerClient
except ImportError as e:
    sys.exit(f"Falta un paquete de Python ({e.name}): pip install --user redis azure-storage-blob")


def az(*args):
    return subprocess.check_output(["az", *args, "-o", "tsv"], text=True).strip()


def archivos_vivos(cont, tabla):
    """{ruta parquet: numRecords} de los archivos vivos segun el _delta_log (add - remove).
    Devuelve None si la tabla no existe."""
    vivos = {}
    commits = sorted(b.name for b in cont.list_blobs(name_starts_with=f"{tabla}/_delta_log/")
                     if b.name.endswith(".json"))
    if not commits:
        return None
    if any(b.name.endswith(".checkpoint.parquet")
           for b in cont.list_blobs(name_starts_with=f"{tabla}/_delta_log/")):
        # Los JSON siguen ahi (retencion de 30 dias), asi que sumar todos los commits alcanza; se
        # avisa por si algun dia se limpian los logs viejos.
        print(f"  (aviso: {tabla} tiene checkpoint parquet; se suman todos los commits JSON)")
    for nombre in commits:
        for linea in cont.download_blob(nombre).readall().decode("utf-8").splitlines():
            accion = json.loads(linea)
            if "add" in accion:
                stats = json.loads(accion["add"].get("stats") or "{}")
                vivos[accion["add"]["path"]] = stats.get("numRecords")
            elif "remove" in accion:
                vivos.pop(accion["remove"]["path"], None)
    if any(n is None for n in vivos.values()):
        print(f"  (aviso: {tabla} tiene archivos sin stats.numRecords; el conteo es un minimo)")
    return vivos


def filas_delta(vivos):
    return None if vivos is None else sum(n or 0 for n in vivos.values())


def leer_tabla(cont, tabla, vivos, columnas):
    """Lee las columnas pedidas de los parquet vivos (tablas chicas: se descargan a memoria)."""
    import pyarrow.parquet as pq
    from urllib.parse import unquote
    filas = []
    for ruta in sorted(vivos):
        datos = cont.download_blob(f"{tabla}/{unquote(ruta)}").readall()
        t = pq.read_table(io.BytesIO(datos))
        presentes = [c for c in columnas if c in t.column_names]
        for f in t.select(presentes).to_pylist():
            filas.append({c: (f.get(c).isoformat() if hasattr(f.get(c), "isoformat") else f.get(c))
                          for c in columnas})
    return filas


def escribir_csv(ruta, filas, columnas):
    with open(ruta, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=columnas)
        w.writeheader()
        w.writerows(filas)


def detalle(delta, entorno, vivos_dec, vivos_eval, salida):
    """Punto 5 del docstring: solo informativo, no cambia PASS/FAIL."""
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        sys.exit("--exportar necesita pyarrow: pip install --user pyarrow")
    os.makedirs(salida, exist_ok=True)
    col_dec = ["event_id", "event_type", "timestamp_evento", "timestamp_decision", "decision", "brazo"]
    col_eval = ["event_id", "tipo_fraude_simulado", "es_fraude_real", "timestamp_evento",
                "timestamp_etiqueta", "timestamp_evaluacion", "decision"]
    dec = leer_tabla(delta, f"{entorno}/decisiones_cads", vivos_dec or {}, col_dec)
    ev = leer_tabla(delta, f"{entorno}/decisiones_evaluadas", vivos_eval or {}, col_eval)
    escribir_csv(os.path.join(salida, "decisiones_cads.csv"), dec, col_dec)
    escribir_csv(os.path.join(salida, "decisiones_evaluadas.csv"), ev, col_eval)

    ids_dec = {f["event_id"] for f in dec}
    ids_eval = {f["event_id"] for f in ev}
    por_tipo = {}
    for f in dec:
        por_tipo[f["event_type"]] = por_tipo.get(f["event_type"], 0) + 1
    print(f"== Detalle por event_id (CSV en {salida}) ==")
    print(f"  decisiones_cads:      {len(dec)} filas, {len(ids_dec)} event_id distintos "
          f"({len(dec) - len(ids_dec)} duplicados)")
    print(f"    filas por event_type: {json.dumps(por_tipo, sort_keys=True)}")
    print(f"  decisiones_evaluadas: {len(ev)} filas, {len(ids_eval)} event_id distintos "
          f"({len(ev) - len(ids_eval)} duplicados)")
    print(f"  decididos y nunca evaluados: {len(ids_dec - ids_eval)}  "
          f"(= las 'pendiente:cads' que deberian haber quedado en Redis)")
    print(f"  evaluados sin fila en decisiones_cads: {len(ids_eval - ids_dec)}  (deberia ser 0)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("entorno", choices=("test", "tesis"))
    p.add_argument("--features", type=int, help="eventos publicados a eventos-features")
    p.add_argument("--ground-truth", type=int, help="etiquetas publicadas a eventos-ground-truth")
    p.add_argument("--exportar", metavar="DIR", help="detalle por event_id + CSV en DIR (pyarrow)")
    a = p.parse_args()
    otro = "tesis" if a.entorno == "test" else "test"
    resultados = []

    def chk(nombre, ok, detalle=""):
        resultados.append(ok)
        print(f"{'PASS' if ok else 'FAIL'} {nombre}  {detalle}")

    # --- Redis ---------------------------------------------------------------------------------
    # Si no existe (se borra entre sesiones) se omite con aviso: no es PASS ni FAIL, y el
    # resultado final se declara PARCIAL.
    try:
        host = az("redis", "show", "-g", RESOURCE_GROUP, "-n", REDIS_NAME, "--query", "hostName")
    except subprocess.CalledProcessError:
        host = None
    n_pend = n_otro_redis = None
    if host:
        clave = az("redis", "list-keys", "-g", RESOURCE_GROUP, "-n", REDIS_NAME, "--query", "primaryKey")
        r = redis.Redis(host=host, port=6380, password=clave, ssl=True)

        def contar(patron):
            return sum(1 for _ in r.scan_iter(match=patron, count=1000))

        n2a, n2b = contar(f"{a.entorno}:features:2a:*"), contar(f"{a.entorno}:features:2b:*")
        n_pend = contar(f"{a.entorno}:pendiente:cads:*")
        n_otro_redis = contar(f"{otro}:*")
        if a.exportar:  # respaldo antes de borrar Redis (CLAUDE.md 10.4): solo los event_id
            os.makedirs(os.path.expanduser(a.exportar), exist_ok=True)
            with open(os.path.join(os.path.expanduser(a.exportar), "pendientes_cads.txt"), "w") as fh:
                for k in r.scan_iter(match=f"{a.entorno}:pendiente:cads:*", count=1000):
                    fh.write(k.decode().rsplit(":", 1)[-1] + "\n")
        print(f"== Redis ({a.entorno}) ==\n  features:2a={n2a}  features:2b={n2b}  pendiente:cads={n_pend}")
        chk("claves features:2a en Redis", n2a > 0, f"({n2a})")
        chk("claves features:2b en Redis", n2b > 0, f"({n2b})")
    else:
        print(f"== Redis: {REDIS_NAME} no existe -- se omiten sus mediciones (resultado PARCIAL) ==")

    # --- Delta ---------------------------------------------------------------------------------
    conn = az("storage", "account", "show-connection-string", "-g", RESOURCE_GROUP,
              "-n", STORAGE_ACCOUNT, "--query", "connectionString")
    delta = ContainerClient.from_connection_string(conn, "delta")
    vivos_dec = archivos_vivos(delta, f"{a.entorno}/decisiones_cads")
    vivos_eval = archivos_vivos(delta, f"{a.entorno}/decisiones_evaluadas")
    n_dec, n_eval = filas_delta(vivos_dec), filas_delta(vivos_eval)
    print(f"== Delta ({a.entorno}) ==\n  decisiones_cads={n_dec}  decisiones_evaluadas={n_eval}")
    if a.features:
        print(f"  publicados: {a.features} features (CADS decide sobre todos, transferencias incluidas)")
    base = a.features
    if base:
        chk(f"decisiones_cads >= {UMBRAL_DECISIONES:.0%} de lo publicado", (n_dec or 0) >= UMBRAL_DECISIONES * base,
            f"({n_dec} / {base} = {(n_dec or 0) / base:.1%}; filas, pueden incluir duplicados -- ver 5.4 y --exportar)")
    else:
        chk("decisiones_cads con filas", bool(n_dec), f"({n_dec})")
    chk("decisiones_evaluadas > 0 (cierra el lazo con 3b)", bool(n_eval), f"({n_eval})")

    # --- Huerfanos -----------------------------------------------------------------------------
    if a.ground_truth:
        huerfanos = a.ground_truth - (n_eval or 0)
        print(f"== Huerfanos de 3b ==\n  {huerfanos} de {a.ground_truth} etiquetas "
              f"({huerfanos / a.ground_truth:.1%}) sin decision previa de CADS (informativo)")
    if n_pend:
        print(f"  (aviso: {n_pend} decisiones de CADS siguen esperando etiqueta en Redis)")

    if a.exportar:
        detalle(delta, a.entorno, vivos_dec, vivos_eval, os.path.expanduser(a.exportar))

    # --- Aislamiento ---------------------------------------------------------------------------
    print(f"== Aislamiento: nada con el prefijo '{otro}' ==")
    for c in CONTENEDORES:
        cont = ContainerClient.from_connection_string(conn, c)
        n = sum(1 for _ in cont.list_blobs(name_starts_with=f"{otro}/"))
        chk(f"Storage {c}/{otro}/ vacio", n == 0, f"({n} blobs)")
    if host:
        chk(f"Redis sin claves {otro}:*", n_otro_redis == 0, f"({n_otro_redis})")

    if not all(resultados):
        print("\nRESULTADO: HAY FALLAS")
    else:
        print("\nRESULTADO:", "TODO OK" if host else "PARCIAL (sin fallas, pero Redis no se midio)")
    return 0 if all(resultados) else 1


if __name__ == "__main__":
    sys.exit(main())
