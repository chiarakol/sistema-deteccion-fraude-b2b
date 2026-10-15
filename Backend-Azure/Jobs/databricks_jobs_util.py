#!/usr/bin/env python3
"""
databricks_jobs_util.py

Helper de la Jobs API 2.1 de Databricks para setup_databricks_job.sh y
teardown_infra.sh. Solo usa la librería estándar (no hay que instalar nada).
Debe vivir en la MISMA carpeta que esos dos scripts.

Subcomandos:

  upsert <nombre> <job.json>
      Crea el job si no existe. Si ya existe uno con ese nombre, reemplaza
      su definición (jobs/reset) en vez de crear un duplicado. Así
      setup_databricks_job.sh se puede correr en cada sesión. Como el JSON
      del script trae el schedule con pause_status UNPAUSED, correr el
      setup también REACTIVA los jobs programados que el teardown pausó.

  pausar <nombre> [<nombre> ...]
      Para CADA job que se llame así (incluidos duplicados que hayan
      quedado de corridas anteriores del script viejo): pausa su schedule
      si tiene y cancela sus runs activos. Lo usa teardown_infra.sh.

  submit_once <job.json>
      NUEVO -- envía un "one-time run" (POST /jobs/runs/submit): corre la
      definición del JSON UNA vez, sin registrar un Job persistente, y
      espera (con polling) a que termine, devolviendo éxito/error según
      el resultado. Pensado para pasos de una sola vez por workspace,
      como sondas de diagnostico (ver sonda_storage.sh) -- no tiene sentido
      crear un Job permanente para eso. Usado por sonda_storage.sh
      (antes, por el mount de /mnt/delta, retirado en 5.1-D).

Credenciales: DATABRICKS_HOST y DATABRICKS_TOKEN; si no están definidas,
se lee el perfil DEFAULT de ~/.databrickscfg (el que escribe
`databricks configure --token`). DATABRICKS_CONFIG_PROFILE elige otro perfil.
"""

import configparser
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

API = "/api/2.1"
CRED = None  # (host, token), se carga en main()


def cargar_credenciales():
    host = os.environ.get("DATABRICKS_HOST", "").strip()
    token = os.environ.get("DATABRICKS_TOKEN", "").strip()
    if not host or not token:
        cfg = configparser.ConfigParser(interpolation=None)
        cfg.read(os.path.expanduser("~/.databrickscfg"))
        perfil = os.environ.get("DATABRICKS_CONFIG_PROFILE", "DEFAULT")
        if perfil == "DEFAULT":
            seccion = cfg.defaults()
        elif cfg.has_section(perfil):
            seccion = cfg[perfil]
        else:
            seccion = {}
        host = host or seccion.get("host", "").strip()
        token = token or seccion.get("token", "").strip()
    if not host or not token:
        raise SystemExit(
            "  !! No encuentro host/token de Databricks. Corre "
            "`databricks configure --token` o exporta DATABRICKS_HOST y "
            "DATABRICKS_TOKEN."
        )
    if not host.startswith("http"):
        host = "https://" + host
    return host.rstrip("/"), token


def api(metodo, ruta, cuerpo=None, params=None):
    host, token = CRED
    url = host + API + ruta
    if params:
        url += "?" + urllib.parse.urlencode(params)
    datos = None if cuerpo is None else json.dumps(cuerpo).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=datos,
        method=metodo,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            texto = resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        detalle = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{metodo} {API}{ruta} -> HTTP {e.code}: {detalle}") from None
    except urllib.error.URLError as e:
        raise RuntimeError(f"{metodo} {API}{ruta} -> sin conexión: {e.reason}") from None
    return json.loads(texto) if texto.strip() else {}


def buscar_jobs(nombre):
    """Todos los jobs cuyo nombre es exactamente `nombre` (puede haber duplicados)."""
    encontrados, page_token = [], None
    while True:
        params = {"name": nombre, "limit": 100}
        if page_token:
            params["page_token"] = page_token
        r = api("GET", "/jobs/list", params=params)
        encontrados += [
            j for j in r.get("jobs", []) if j.get("settings", {}).get("name") == nombre
        ]
        page_token = r.get("next_page_token")
        if not page_token:
            return encontrados


def runs_activos(job_id):
    runs, page_token = [], None
    while True:
        params = {"job_id": job_id, "active_only": "true", "limit": 25}
        if page_token:
            params["page_token"] = page_token
        r = api("GET", "/jobs/runs/list", params=params)
        runs += r.get("runs", [])
        page_token = r.get("next_page_token")
        if not page_token:
            return runs


def cmd_upsert(nombre, ruta_json):
    with open(ruta_json, encoding="utf-8") as f:
        settings = json.load(f)
    existentes = buscar_jobs(nombre)
    if not existentes:
        r = api("POST", "/jobs/create", settings)
        print(f"  -> Job '{nombre}' creado (id {r['job_id']})")
        return 0

    ids = sorted(j["job_id"] for j in existentes)
    principal = ids[0]
    api("POST", "/jobs/reset", {"job_id": principal, "new_settings": settings})
    # Se informa el pause_status que queda aplicado (antes decia "reactivado", que sonaba a UNPAUSED)
    extra = (f" (schedule {settings['schedule'].get('pause_status', 'UNPAUSED')})"
             if settings.get("schedule") else "")
    print(f"  -> Job '{nombre}' ya existía (id {principal}): definición actualizada{extra}, sin duplicar")
    if len(ids) > 1:
        sobrantes = ids[1:]
        print(
            f"  !! Hay {len(ids)} jobs llamados '{nombre}' (duplicados de corridas anteriores "
            f"del script). Actualicé solo el id {principal}. Bórralos con:"
        )
        for jid in sobrantes:
            print(f"       databricks jobs delete --job-id {jid}")
    return 0


def cmd_pausar(nombres):
    errores = 0
    for nombre in nombres:
        try:
            jobs = buscar_jobs(nombre)
        except RuntimeError as e:
            print(f"  !! {e}", file=sys.stderr)
            errores += 1
            continue
        if not jobs:
            print(f"  (no existe el job '{nombre}')")
            continue
        for job in jobs:
            jid = job["job_id"]
            acciones = []
            try:
                settings = api("GET", "/jobs/get", params={"job_id": jid}).get("settings", {})
                schedule = settings.get("schedule")
                if schedule and schedule.get("pause_status") != "PAUSED":
                    nuevo = dict(schedule, pause_status="PAUSED")
                    api("POST", "/jobs/update", {"job_id": jid, "new_settings": {"schedule": nuevo}})
                    acciones.append("schedule pausado")
                elif schedule:
                    acciones.append("schedule ya estaba pausado")
                for run in runs_activos(jid):
                    api("POST", "/jobs/runs/cancel", {"run_id": run["run_id"]})
                    acciones.append(f"run {run['run_id']} cancelado")
            except RuntimeError as e:
                print(f"  !! {nombre} (id {jid}): {e}", file=sys.stderr)
                errores += 1
            print(f"  -> {nombre} (id {jid}): {', '.join(acciones) or 'sin schedule ni runs activos'}")
    return 1 if errores else 0


def cmd_submit_once(ruta_json):
    """NUEVO. Envía un run de un solo uso (sin registrar Job persistente)
    y espera a que termine. Se usa para pasos que solo necesitan correr
    una vez, como sonda_storage.sh (ver sonda_storage.py)."""
    with open(ruta_json, encoding="utf-8") as f:
        settings = json.load(f)
    r = api("POST", "/jobs/runs/submit", settings)
    run_id = r["run_id"]
    print(f"  -> Run enviado (run_id {run_id}), esperando a que termine...")
    while True:
        estado = api("GET", "/jobs/runs/get", params={"run_id": run_id})
        vida = estado.get("state", {}).get("life_cycle_state")
        if vida in ("TERMINATED", "SKIPPED", "INTERNAL_ERROR"):
            resultado = estado.get("state", {}).get("result_state")
            mensaje = estado.get("state", {}).get("state_message", "")
            if resultado == "SUCCESS":
                print(f"  -> Run {run_id} terminó OK: {mensaje or '(sin salida adicional)'}")
                return 0
            print(f"  !! Run {run_id} terminó con resultado {resultado}: {mensaje}", file=sys.stderr)
            print(f"  !! Revisa el detalle en Workflows -> Job runs -> run_id {run_id}", file=sys.stderr)
            return 1
        time.sleep(5)


def main(argv):
    global CRED
    cmd, args = (argv[1], argv[2:]) if len(argv) > 1 else (None, [])
    if cmd == "upsert" and len(args) == 2:
        pass
    elif cmd == "pausar" and len(args) >= 1:
        pass
    elif cmd == "submit_once" and len(args) == 1:
        pass
    else:
        print(__doc__, file=sys.stderr)
        return 2
    CRED = cargar_credenciales()
    try:
        if cmd == "upsert":
            return cmd_upsert(*args)
        if cmd == "submit_once":
            return cmd_submit_once(*args)
        return cmd_pausar(args)
    except RuntimeError as e:
        print(f"  !! {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
