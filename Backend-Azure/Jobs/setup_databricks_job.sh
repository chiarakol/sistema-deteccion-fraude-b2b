#!/bin/bash
# ============================================================================
# setup_databricks_job.sh
#
# Corre DESPUES de deploy_infra.sh y de `databricks configure --host <url>` (CLI nuevo).
#
# USO:  ./setup_databricks_job.sh test     (corrida de prueba)
#       ./setup_databricks_job.sh tesis    (corrida de la tesis)
#       RELOJ_ESCALA=1800 ./setup_databricks_job.sh test   (si tu .env local NO usa 3600)
#       NODE_TYPE=Standard_D4s_v3 ./setup_databricks_job.sh test   (otro tamano de VM)
#
# NODE_TYPE: tamano de la VM del cluster de un nodo. En 5.1-D Azure devolvio
# CLOUD_PROVIDER_RESOURCE_STOCKOUT / SkuNotAvailable para Standard_DS3_v2 en southcentralus (sin
# capacidad para la suscripcion), asi que es configurable. Debe tener <= 4 vCPU en una familia con
# cuota disponible y estar soportado por Databricks (databricks clusters list-node-types).
#
# RELOJ_ESCALA: DEBE ser igual a la del .env del generador local (CLAUDE.md §3). Se toma de la
# variable de entorno de esta shell (default 3600, el mismo default de src/config.py) y se
# inyecta en el cluster; capa1_cal.py ya no tiene default propio y no arranca sin ella.
#
# Fase 5, opcion A (docs/roadmap_correccion.md): un solo workspace, aislado por entorno. El
# entorno se inyecta en el cluster (PIPELINE_ENTORNO) y entorno.py prefija con el todas las
# tablas Delta, checkpoints, claves Redis y blobs. Jobs y carpeta de codigo llevan el sufijo
# -{entorno}. Los Event Hubs NO se aislan (Basic = solo $Default): no correr los dos entornos a
# la vez. Limpieza de un entorno: limpiar_entorno.sh.
#
# CUOTA (Azure for Students, medida en 5.1-A): 6 vCPU regionales, 4 vCPU de la familia DSv2.
# Un Standard_DS3_v2 tiene 4 vCPU, asi que el maximo posible es UN cluster de UN nodo a la vez.
# Por eso (Fase B de 5.1):
#   - Un solo job de streaming, pipeline-streaming-{entorno}, con 5 tareas (CAL, 2a, 2b, CADS,
#     3b) que COMPARTEN un job cluster de un nodo (job_clusters + job_cluster_key). Antes eran
#     5 jobs con driver+worker cada uno (~40 vCPU): no habria arrancado ni uno.
#   - DTRO y SHAP-lite: un nodo, schedule PAUSED. Se corren a mano (run-now) DESPUES de
#     detener el streaming: dos clusters a la vez superan la cuota.
#
# CLI: requiere el CLI NUEVO de Databricks (el que trae Cloud Shell, "Databricks CLI v0.2xx").
# El heredado (databricks-cli 0.18) importa los .py como NOTEBOOKS quitandoles la extension, asi
# que spark_python_task no encontraria ".../capa1_cal.py": el script se niega a usarlo.
#
# IDEMPOTENTE: se puede correr en cada sesion (despues de teardown_infra.sh + deploy_infra.sh).
# Los secrets se reescriben (Event Hubs/Redis nuevos traen claves nuevas) y cada job se crea o,
# si ya existe con ese nombre, se ACTUALIZA (databricks_jobs_util.py upsert).
# ============================================================================

set -euo pipefail

ENTORNO="${1:-}"
if [ "$ENTORNO" != "test" ] && [ "$ENTORNO" != "tesis" ]; then
  echo "Uso: $0 test|tesis   (no hay entorno por defecto, a proposito -- ver entorno.py)" >&2
  exit 1
fi
SUFIJO="-$ENTORNO"
CARPETA_CODIGO="/Workspace/pipeline-fraude-$ENTORNO/src"
OTRO_ENTORNO=$([ "$ENTORNO" == "test" ] && echo "tesis" || echo "test")

RESOURCE_GROUP="rg-fraude-b2b"
EVENTHUB_NAMESPACE="ehns-fraude-b2b"
HUB_FEATURES="eventos-features"
HUB_CONTEXTO_CAL="eventos-contexto-cal"
HUB_DECISION_CADS="eventos-decision-cads"
HUB_GROUND_TRUTH="eventos-ground-truth"
REDIS_NAME="redis-fraude-b2b"
STORAGE_ACCOUNT="stfraudeb2bsnap"   # debe coincidir con deploy_infra.sh
SECRET_SCOPE="fraude-b2b"
RELOJ_ESCALA="${RELOJ_ESCALA:-3600}"
NODE_TYPE="${NODE_TYPE:-Standard_DS3_v2}"
if ! python3 -c "import sys; v=float(sys.argv[1]); sys.exit(0 if v > 0 else 1)" "$RELOJ_ESCALA" 2>/dev/null; then
  echo "!! RELOJ_ESCALA='$RELOJ_ESCALA' no es un numero > 0." >&2
  exit 1
fi

AQUI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UTIL="$AQUI/databricks_jobs_util.py"
if [ ! -f "$UTIL" ]; then
  echo "!! Falta $UTIL -- debe estar en la misma carpeta que este script." >&2
  exit 1
fi

echo "== 0. Verificando el CLI de Databricks =="
VERSION_CLI=$(databricks --version 2>&1 || true)
case "$VERSION_CLI" in
  *"Version 0.1"*)
    echo "!! Detectado el CLI heredado ($VERSION_CLI). Importa los .py como notebooks y los jobs" >&2
    echo "!! no encontrarian sus archivos. Usa el CLI nuevo (el de Cloud Shell): revisa 'which -a databricks'" >&2
    echo "!! y quita ~/.local/bin del PATH o desinstala databricks-cli (pip uninstall databricks-cli)." >&2
    exit 1 ;;
  *"Databricks CLI"*) echo "  -> $VERSION_CLI" ;;
  *) echo "!! No pude identificar el CLI de Databricks: '$VERSION_CLI'" >&2; exit 1 ;;
esac

echo "############################################################"
echo "# Entorno: $ENTORNO  (jobs *$SUFIJO, codigo en $CARPETA_CODIGO)"
echo "# RELOJ_ESCALA=$RELOJ_ESCALA  -> debe ser IGUAL a RELOJ_ESCALA del .env del generador local"
echo "# NODE_TYPE=$NODE_TYPE  (cluster de un nodo)"
echo "# Los jobs *-$OTRO_ENTORNO NO deben estar corriendo (Event Hubs compartidos y la cuota"
echo "# solo admite un cluster a la vez). Pausarlos: python3 $UTIL pausar <nombres>"
echo "############################################################"

poner_secret () {   # poner_secret <clave> <valor>   (sintaxis del CLI nuevo)
  databricks secrets put-secret "$SECRET_SCOPE" "$1" --string-value "$2"
  echo "  -> $1 subido"
}

echo "== 1. Crear secret scope en Databricks =="
databricks secrets create-scope "$SECRET_SCOPE" 2>/dev/null || echo "  (el scope $SECRET_SCOPE ya existia)"

# ----------------------------------------------------------------------
# 2. Connection strings de cada Authorization Rule (una por rol, aislamiento por hub)
# ----------------------------------------------------------------------
subir_secret_hub () {
  local hub=$1 rule=$2 key=$3
  local conn_str
  conn_str=$(az eventhubs eventhub authorization-rule keys list \
    --resource-group "$RESOURCE_GROUP" --namespace-name "$EVENTHUB_NAMESPACE" \
    --eventhub-name "$hub" --name "$rule" \
    --query primaryConnectionString -o tsv)
  poner_secret "$key" "$conn_str"
}

echo "== 2. Subiendo connection strings por hub =="
subir_secret_hub "$HUB_FEATURES"       "cal-input-listen"         "cal-input-conn-str"
subir_secret_hub "$HUB_CONTEXTO_CAL"   "cal-output-send"          "cal-output-conn-str"
subir_secret_hub "$HUB_CONTEXTO_CAL"   "capa2a-input-listen"      "capa2a-input-conn-str"
subir_secret_hub "$HUB_CONTEXTO_CAL"   "gesf-input-listen"        "gesf-input-conn-str"
subir_secret_hub "$HUB_FEATURES"       "cads-input-listen"        "cads-input-conn-str"
subir_secret_hub "$HUB_DECISION_CADS"  "cads-output-send"         "cads-output-conn-str"
subir_secret_hub "$HUB_GROUND_TRUTH"   "aprendizaje-input-listen" "aprendizaje-input-conn-str"

echo "== 3. Subiendo credenciales de Redis =="
REDIS_HOST=$(az redis show --resource-group "$RESOURCE_GROUP" --name "$REDIS_NAME" --query hostName -o tsv)
REDIS_KEY=$(az redis list-keys --resource-group "$RESOURCE_GROUP" --name "$REDIS_NAME" --query primaryKey -o tsv)
poner_secret "redis-host" "$REDIS_HOST"
poner_secret "redis-password" "$REDIS_KEY"

echo "== 3.1 Subiendo connection string de Blob Storage (persistencia GESF/CADS) =="
STORAGE_CONN_STR=$(az storage account show-connection-string \
  --resource-group "$RESOURCE_GROUP" --name "$STORAGE_ACCOUNT" \
  --query connectionString -o tsv)
poner_secret "blob-storage-conn-str" "$STORAGE_CONN_STR"

echo "== 3.2 Subiendo la KEY de la cuenta de Storage (acceso abfss:// de las tablas Delta) =="
STORAGE_KEY=$(az storage account keys list \
  --resource-group "$RESOURCE_GROUP" --account-name "$STORAGE_ACCOUNT" \
  --query "[0].value" -o tsv)
poner_secret "blob-storage-account-key" "$STORAGE_KEY"

echo "== 3.3 Subiendo el modelo de riesgo (4.1b) a snapshots/$ENTORNO/ =="
# Export portable del modelo vigente (docs/modelo_fase4, viene en el zip de Cloud Shell). Se verifica
# la huella contra reglas_score.MODELO_SHA256 ANTES de subir: CADS tambien la verifica y no arranca
# con otra, asi un archivo equivocado falla aqui y no con el cluster ya encendido.
MODELO_NOMBRE=$(python3 -c "import sys; sys.path.insert(0, sys.argv[1]); import reglas_score as RS; print(RS.MODELO_BLOB_NAME)" "$AQUI")
MODELO_LOCAL="$AQUI/../../docs/modelo_fase4/$MODELO_NOMBRE"
if ! python3 - "$AQUI" "$MODELO_LOCAL" <<'PY'
import hashlib, sys
sys.path.insert(0, sys.argv[1])
import reglas_score as RS
try:
    sha = hashlib.sha256(open(sys.argv[2], "rb").read()).hexdigest()
except FileNotFoundError:
    sys.exit(f"!! falta {sys.argv[2]} (regenerar el zip con docs/modelo_fase4/{RS.MODELO_BLOB_NAME})")
if sha != RS.MODELO_SHA256:
    sys.exit(f"!! huella {sha} != reglas_score.MODELO_SHA256 {RS.MODELO_SHA256}")
print(f"  huella OK ({sha[:12]}...)")
PY
then
  exit 1
fi
az storage blob upload --account-name "$STORAGE_ACCOUNT" --account-key "$STORAGE_KEY"   --container-name snapshots --name "$ENTORNO/$MODELO_NOMBRE" --file "$MODELO_LOCAL"   --overwrite true --only-show-errors > /dev/null
echo "  -> snapshots/$ENTORNO/$MODELO_NOMBRE"

# ----------------------------------------------------------------------
# 4. Cluster de UN nodo (ver CUOTA arriba). Spot con fallback a on-demand.
#    Los job clusters terminan con su run: no llevan autotermination_minutes.
# ----------------------------------------------------------------------
echo "== 4. Definiendo el cluster de un nodo =="
cat > /tmp/cluster-config.json <<EOF
{
  "spark_version": "14.3.x-scala2.12",
  "node_type_id": "$NODE_TYPE",
  "num_workers": 0,
  "azure_attributes": {
    "availability": "SPOT_WITH_FALLBACK_AZURE",
    "spot_bid_max_price": -1
  },
  "spark_conf": {
    "spark.databricks.delta.preview.enabled": "true",
    "spark.databricks.cluster.profile": "singleNode",
    "spark.master": "local[*, 4]",
    "spark.hadoop.fs.azure.account.key.$STORAGE_ACCOUNT.dfs.core.windows.net": "{{secrets/$SECRET_SCOPE/blob-storage-account-key}}"
  },
  "custom_tags": {
    "ResourceClass": "SingleNode"
  },
  "spark_env_vars": {
    "PIPELINE_ENTORNO": "$ENTORNO",
    "PIPELINE_SRC": "$CARPETA_CODIGO",
    "STORAGE_ACCOUNT": "$STORAGE_ACCOUNT",
    "RELOJ_ESCALA": "$RELOJ_ESCALA"
  }
}
EOF
# spark_env_vars: PIPELINE_ENTORNO y PIPELINE_SRC los leen los capa*.py (entorno.py y sys.path);
# STORAGE_ACCOUNT, entorno.py (raiz abfss:// de las tablas Delta); RELOJ_ESCALA, capa1_cal.py (watermark:
# atraso real tolerado expresado en tiempo simulado; desde 5.2 las ventanas ya no dependen de
# ella). Sin ellos los jobs fallan al arrancar.
# spark_conf fs.azure.account.key...: la clave de la cuenta, como REFERENCIA a secret (nunca en
# claro), para que los jobs lean/escriban Delta directo por abfss://. Reemplaza al mount DBFS
# (5.1-D: el workspace nuevo rechaza los mounts -- FeatureDisabledException); medido con
# sonda_storage.sh antes de este cambio.

echo "== 5. Subiendo el codigo al workspace ($CARPETA_CODIGO) =="
# Sube ESTE directorio tal cual (capa*.py, entorno.py, schema_eventos.py, reglas_score.py,
# planos, sin paquetes): los capa*.py importan con import plano tras agregar
# PIPELINE_SRC al sys.path. El CLI nuevo importa los .py como ARCHIVOS del workspace.
# Se sube una copia con SOLO los .py (sin __pycache__, .sh ni artefactos locales).
STAGING="/tmp/pipeline-src-$ENTORNO"
rm -rf "$STAGING" && mkdir -p "$STAGING"
cp "$AQUI"/*.py "$STAGING"/
databricks workspace mkdirs "$CARPETA_CODIGO"
databricks workspace import-dir "$STAGING" "$CARPETA_CODIGO" --overwrite

# ----------------------------------------------------------------------
# 6. Job de streaming: 5 tareas paralelas (sin depends_on) sobre UN job cluster compartido.
# ----------------------------------------------------------------------
echo "== 6. Registrando (o actualizando) pipeline-streaming$SUFIJO (5 tareas, 1 cluster) =="
CLUSTER_JSON=/tmp/cluster-config.json NOMBRE="pipeline-streaming$SUFIJO" CARPETA="$CARPETA_CODIGO" \
python3 - > /tmp/job-streaming.json <<'PY'
import json, os
cluster = json.load(open(os.environ["CLUSTER_JSON"]))
carpeta = os.environ["CARPETA"]
libs = [
    {"maven": {"coordinates": "com.microsoft.azure:azure-eventhubs-spark_2.12:2.3.22"}},
    {"pypi": {"package": "redis"}},
    {"pypi": {"package": "networkx"}},
    {"pypi": {"package": "gensim"}},
    {"pypi": {"package": "azure-storage-blob"}},
]
tareas = [("capa1_cal", "capa1_cal.py"), ("capa2a_features", "capa2a_features_tabulares.py"),
          ("capa2b_gesf", "capa2b_gesf.py"), ("capa3_cads", "capa3_cads.py"),
          ("capa3b_aprendizaje", "capa3b_aprendizaje_bandit.py")]
print(json.dumps({
    "name": os.environ["NOMBRE"],
    "job_clusters": [{"job_cluster_key": "compartido", "new_cluster": cluster}],
    "tasks": [{"task_key": k, "job_cluster_key": "compartido", "libraries": libs,
               "spark_python_task": {"python_file": f"{carpeta}/{f}"}} for k, f in tareas],
    "timeout_seconds": 0,
    "max_concurrent_runs": 1,
}, indent=2))
PY
python3 "$UTIL" upsert "pipeline-streaming$SUFIJO" /tmp/job-streaming.json

# ----------------------------------------------------------------------
# 7. Jobs batch (DTRO, SHAP-lite): un nodo, schedule PAUSED (ver CUOTA). Se corren a mano con
#    run-now DESPUES de detener el streaming. Si la cuota sube, basta con reactivar el schedule.
# ----------------------------------------------------------------------
crear_job_batch () {
  local nombre=$1$SUFIJO archivo=$2 cron=$3
  cat > /tmp/job-"$nombre".json <<EOF
{
  "name": "$nombre",
  "tasks": [
    {
      "task_key": "main",
      "new_cluster": $(cat /tmp/cluster-config.json),
      "libraries": [{"pypi": {"package": "azure-storage-blob"}}],
      "spark_python_task": {"python_file": "$CARPETA_CODIGO/$archivo"}
    }
  ],
  "timeout_seconds": 3600,
  "max_concurrent_runs": 1,
  "schedule": {
    "quartz_cron_expression": "$cron",
    "timezone_id": "America/Lima",
    "pause_status": "PAUSED"
  }
}
EOF
  python3 "$UTIL" upsert "$nombre" /tmp/job-"$nombre".json
}

echo "== 7. Registrando (o actualizando) los jobs batch (schedule PAUSED) =="
crear_job_batch "capa4-dtro"      "capa4_dtro.py"      "0 0 8 ? * MON *"
crear_job_batch "capa5-shap-lite" "capa5_shap_lite.py" "0 0 9 * * ?"

echo ""
echo "============================================================"
echo "Listo (entorno $ENTORNO). Jobs registrados (creados o actualizados, sin duplicar):"
echo "  - pipeline-streaming$SUFIJO : CAL, 2a, 2b, CADS, 3b en UN cluster de un nodo"
echo "  - capa4-dtro$SUFIJO, capa5-shap-lite$SUFIJO : batch, schedule PAUSED"
echo ""
echo "Orden de una corrida (la cuota solo admite un cluster a la vez):"
echo "  1. databricks jobs list   (anota el job_id de pipeline-streaming$SUFIJO)"
echo "  2. databricks jobs run-now <job_id>   -> esperar a que las 5 tareas esten RUNNING"
echo "  3. recien entonces arrancar el generador (el conector lee desde el FINAL del stream)"
echo "  4. al terminar: python3 $UTIL pausar pipeline-streaming$SUFIJO"
echo "  5. despues, a mano: run-now de capa4-dtro$SUFIJO y luego capa5-shap-lite$SUFIJO"
echo "============================================================"
