"""
entorno.py -- aislamiento test / tesis dentro del MISMO workspace de Databricks (Fase 5, opcion A
de docs/roadmap_correccion.md).

Hay un solo workspace (dbw-fraude-b2b-wus3) y una sola Storage Account / Redis / namespace de
Event Hubs. Para que una corrida de prueba nunca contamine la corrida de la tesis, TODO nombre de
recurso con estado se construye aqui, con el entorno como prefijo:

    tablas Delta     {RAIZ_DELTA}/{entorno}/{tabla}
    checkpoints      {RAIZ_DELTA}/{entorno}/_checkpoints/{job}
    claves Redis     {entorno}:features:2a:{comprador}:{proveedor}, ...
    blobs            snapshots/{entorno}/{nombre}.pkl

con RAIZ_DELTA = abfss://delta@{STORAGE_ACCOUNT}.dfs.core.windows.net (contenedor "delta").

Asi, limpiar un entorno = borrar {entorno}/ del contenedor "delta", las claves {entorno}:* y los blobs
{entorno}/* (ver limpiar_entorno.sh), sin tocar el otro.

Lo que NO se puede aislar: los Event Hubs. El tier Basic solo admite el consumer group
$Default, asi que test y tesis deben correr EN SECUENCIA, nunca a la vez.

El entorno sale de la variable PIPELINE_ENTORNO, que setup_databricks_job.sh inyecta en el
cluster de cada job (spark_env_vars). NO hay valor por defecto a proposito: correr la tesis con
nombres de prueba (o al reves) sin enterarse es exactamente el error que esto previene, asi que
si falta o es invalida, el job falla al importar este modulo.

Acceso a Storage SIN mount (5.1-D): el workspace nuevo rechaza los mounts DBFS
("FeatureDisabledException: DBFS mounts are not available on this workspace"). Los jobs escriben
directo por abfss://; la clave de la cuenta la pone setup_databricks_job.sh en la conf del cluster
como referencia a secret. Medido con sonda_storage.py (abfss y wasbs OK con la conf del cluster).
STORAGE_ACCOUNT tambien la inyecta el setup; sin ella el job falla al importar este modulo.

pruebas_jobs.py verifica que ningun capa*.py arme estos nombres a mano.
"""
import os

ENTORNOS_VALIDOS = ("test", "tesis")


def _leer_entorno() -> str:
    valor = os.environ.get("PIPELINE_ENTORNO")
    if valor not in ENTORNOS_VALIDOS:
        raise RuntimeError(
            f"PIPELINE_ENTORNO={valor!r} no es valido (se esperaba uno de {ENTORNOS_VALIDOS}). "
            f"Lo inyecta setup_databricks_job.sh en el cluster del job; sin el, el job no sabe "
            f"si escribe en el estado de prueba o en el de la tesis y se niega a arrancar."
        )
    return valor


def _leer_storage_account() -> str:
    valor = os.environ.get("STORAGE_ACCOUNT")
    if not valor:
        raise RuntimeError(
            "STORAGE_ACCOUNT no esta definida en el cluster: la inyecta setup_databricks_job.sh "
            "(spark_env_vars). Sin ella no se sabe en que cuenta viven las tablas Delta."
        )
    return valor


ENTORNO = _leer_entorno()
STORAGE_ACCOUNT = _leer_storage_account()

RAIZ_DELTA = f"abfss://delta@{STORAGE_ACCOUNT}.dfs.core.windows.net"   # contenedor "delta"
BLOB_CONTAINER = "snapshots"


def delta(tabla: str) -> str:
    """Ruta de una tabla Delta del entorno: delta("decisiones_cads")."""
    return f"{RAIZ_DELTA}/{ENTORNO}/{tabla}"


def checkpoint(job: str) -> str:
    """Ruta del checkpoint de streaming de un job: checkpoint("cal-v3")."""
    return f"{RAIZ_DELTA}/{ENTORNO}/_checkpoints/{job}"


def clave_redis(*partes) -> str:
    """Clave de Redis con prefijo de entorno: clave_redis("features", "2a", comprador, proveedor)."""
    return ":".join([ENTORNO, *map(str, partes)])


def blob(nombre: str) -> str:
    """Nombre de blob (dentro de BLOB_CONTAINER) con prefijo de entorno: blob(RS.BLOB_BANDIT_NAME)."""
    return f"{ENTORNO}/{nombre}"
