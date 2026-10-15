#!/bin/bash
# ============================================================================
# sonda_storage.sh -- PRUEBA DESECHABLE (Fase 5.1-D). Corre sonda_storage.py UNA vez.
#
# USO (Cloud Shell, en la carpeta Jobs/, con el CLI apuntando al workspace nuevo):
#   NODE_TYPE=Standard_D4ds_v4 bash sonda_storage.sh
#
# Sube solo sonda_storage.py a /Workspace/pipeline-fraude-test/src, envia un run de un solo uso
# en un cluster de un nodo (mismo tipo que setup_databricks_job.sh), espera a que termine e
# imprime la salida del script y el modo de acceso efectivo del cluster.
# La clave de la Storage Account entra como REFERENCIA a secret ({{secrets/...}}), nunca en claro.
# Costo: un cluster spot de un nodo ~5-10 min. No registra jobs ni modifica otros archivos.
# ============================================================================
set -euo pipefail

NODE_TYPE="${NODE_TYPE:-Standard_D4ds_v4}"
STORAGE_ACCOUNT="stfraudeb2bsnap"   # debe coincidir con deploy_infra.sh / setup_databricks_job.sh
SECRET_SCOPE="fraude-b2b"
CARPETA_CODIGO="/Workspace/pipeline-fraude-test/src"
AQUI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UTIL="$AQUI/databricks_jobs_util.py"
REF_CLAVE="{{secrets/$SECRET_SCOPE/blob-storage-account-key}}"

echo "== Subiendo sonda_storage.py a $CARPETA_CODIGO =="
STAGING="/tmp/sonda-storage"
rm -rf "$STAGING" && mkdir -p "$STAGING"
cp "$AQUI/sonda_storage.py" "$STAGING/"
databricks workspace mkdirs "$CARPETA_CODIGO"
databricks workspace import-dir "$STAGING" "$CARPETA_CODIGO" --overwrite

cat > /tmp/sonda-storage-run.json <<EOF
{
  "run_name": "sonda-storage",
  "tasks": [
    {
      "task_key": "sonda_storage",
      "new_cluster": {
        "spark_version": "14.3.x-scala2.12",
        "node_type_id": "$NODE_TYPE",
        "num_workers": 0,
        "azure_attributes": {"availability": "SPOT_WITH_FALLBACK_AZURE", "spot_bid_max_price": -1},
        "spark_conf": {
          "spark.databricks.cluster.profile": "singleNode",
          "spark.master": "local[*, 4]",
          "spark.hadoop.fs.azure.account.key.$STORAGE_ACCOUNT.dfs.core.windows.net": "$REF_CLAVE",
          "spark.hadoop.fs.azure.account.key.$STORAGE_ACCOUNT.blob.core.windows.net": "$REF_CLAVE"
        },
        "custom_tags": {"ResourceClass": "SingleNode"},
        "spark_env_vars": {"STORAGE_ACCOUNT": "$STORAGE_ACCOUNT"}
      },
      "spark_python_task": {"python_file": "$CARPETA_CODIGO/sonda_storage.py"}
    }
  ]
}
EOF

echo "== Enviando el run (cluster de un nodo $NODE_TYPE; tarda varios minutos en arrancar) =="
SALIDA="$(python3 "$UTIL" submit_once /tmp/sonda-storage-run.json 2>&1 || true)"
echo "$SALIDA"
RUN_ID="$(echo "$SALIDA" | grep -o 'run_id [0-9]*' | head -1 | awk '{print $2}')"
if [ -z "$RUN_ID" ]; then
  echo "!! No se pudo obtener el run_id (el run no llego a enviarse)." >&2
  exit 1
fi

RUN_JSON="$(databricks jobs get-run "$RUN_ID" -o json)"
TAREA_ID="$(echo "$RUN_JSON" | jq -r '.tasks[0].run_id')"
CLUSTER_ID="$(echo "$RUN_JSON" | jq -r '.tasks[0].cluster_instance.cluster_id // empty')"

echo ""
echo "== Salida de sonda_storage.py =="
databricks jobs get-run-output "$TAREA_ID" -o json | jq -r '.logs // "(sin logs)", (.error // empty)'

if [ -n "$CLUSTER_ID" ]; then
  echo ""
  echo "== Modo de acceso efectivo del cluster =="
  databricks clusters get "$CLUSTER_ID" -o json | jq '{data_security_mode, spark_version, node_type_id}' \
    || echo "  (no se pudo consultar el cluster $CLUSTER_ID)"
fi
