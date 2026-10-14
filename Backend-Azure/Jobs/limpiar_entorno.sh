#!/bin/bash
# ============================================================================
# limpiar_entorno.sh -- borra TODO el estado de UN entorno (test o tesis) sin tocar el otro.
#
# Fase 5, opcion A (docs/roadmap_correccion.md): un solo workspace, aislado por prefijo de
# entorno (ver entorno.py). Este script borra exactamente ese prefijo:
#   1. pausa los jobs *-{entorno} y cancela sus runs activos
#   2. Storage, contenedor "delta":     {entorno}/*   (tablas Delta + _checkpoints)
#   3. Storage, contenedor "snapshots": {entorno}/*   (bandit de CADS, grafo/w2v de GESF, baseline DTRO)
#   4. Redis: claves {entorno}:*                      (features 2a/2b, pendiente:cads)
# y verifica al final que no quede nada con ese prefijo.
#
# NO toca: los jobs ni el estado del otro entorno, los Event Hubs (no se
# pueden aislar; la retencion Basic es 1 dia), ni las definiciones de los jobs (solo se pausan;
# setup_databricks_job.sh los reactiva).
#
# Uso tipico: al terminar una prueba, ANTES de la corrida de la tesis:
#   ./limpiar_entorno.sh test
#
# Con "tesis" se borran las METRICAS DE LA TESIS. Exige un flag y confirmacion escrita:
#   ./limpiar_entorno.sh tesis --borrar-tesis
#
# Requiere: az (sesion iniciada), python3, y para Redis el paquete "redis" de Python
# (pip install --user redis). Si Redis ya no existe (teardown_infra.sh lo borra cada sesion),
# ese paso se informa y se salta: no queda estado que limpiar ahi.
# ============================================================================
set -euo pipefail

RESOURCE_GROUP="rg-fraude-b2b"
STORAGE_ACCOUNT="stfraudeb2bsnap"   # debe coincidir con deploy_infra.sh y setup_databricks_job.sh
REDIS_NAME="redis-fraude-b2b"
CONTENEDORES=("delta" "snapshots")
JOBS_BASE=(pipeline-streaming capa4-dtro capa5-shap-lite)   # nombres de setup_databricks_job.sh
UTIL="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/databricks_jobs_util.py"

ENTORNO="${1:-}"
if [ "$ENTORNO" != "test" ] && [ "$ENTORNO" != "tesis" ]; then
  echo "Uso: $0 test | $0 tesis --borrar-tesis" >&2
  exit 1
fi
if [ "$ENTORNO" == "tesis" ]; then
  if [ "${2:-}" != "--borrar-tesis" ]; then
    echo "!! Limpiar 'tesis' borra las tablas Delta con las METRICAS DE LA TESIS y el estado" >&2
    echo "!! aprendido (bandit, grafo). Si de verdad es lo que quieres: $0 tesis --borrar-tesis" >&2
    exit 1
  fi
  read -r -p "Escribe BORRAR TESIS para confirmar: " confirmacion
  if [ "$confirmacion" != "BORRAR TESIS" ]; then
    echo "Confirmacion incorrecta, no se borra nada." >&2
    exit 1
  fi
fi
PREFIJO="$ENTORNO/"

echo "== 1. Pausando jobs *-$ENTORNO y cancelando runs activos =="
JOBS=()
for j in "${JOBS_BASE[@]}"; do JOBS+=("$j-$ENTORNO"); done
if [ -f "$UTIL" ]; then
  # Va primero: un stream vivo volveria a escribir checkpoints mientras se borran.
  python3 "$UTIL" pausar "${JOBS[@]}"
else
  echo "!! No encuentro $UTIL -- pausa los jobs *-$ENTORNO a mano antes de seguir." >&2
  exit 1
fi

CONN_STR=$(az storage account show-connection-string \
  --resource-group "$RESOURCE_GROUP" --name "$STORAGE_ACCOUNT" --query connectionString -o tsv)

for c in "${CONTENEDORES[@]}"; do
  echo "== 2/3. Storage: borrando $c/$PREFIJO* =="
  az storage blob delete-batch --source "$c" --pattern "$PREFIJO*" \
    --connection-string "$CONN_STR" -o none
done

echo "== 4. Redis: borrando claves $ENTORNO:* =="
if REDIS_HOST=$(az redis show --resource-group "$RESOURCE_GROUP" --name "$REDIS_NAME" --query hostName -o tsv 2>/dev/null); then
  REDIS_KEY=$(az redis list-keys --resource-group "$RESOURCE_GROUP" --name "$REDIS_NAME" --query primaryKey -o tsv)
  REDIS_HOST="$REDIS_HOST" REDIS_KEY="$REDIS_KEY" PATRON="$ENTORNO:*" python3 - <<'PY'
import os, sys
try:
    import redis
except ImportError:
    sys.exit("!! Falta el paquete 'redis' de Python: pip install --user redis (y vuelve a correr)")
r = redis.Redis(host=os.environ["REDIS_HOST"], port=6380, password=os.environ["REDIS_KEY"], ssl=True)
borradas = 0
for clave in r.scan_iter(match=os.environ["PATRON"], count=500):
    borradas += r.delete(clave)
restantes = sum(1 for _ in r.scan_iter(match=os.environ["PATRON"], count=500))
print(f"  -> {borradas} claves borradas, {restantes} restantes")
sys.exit(1 if restantes else 0)
PY
else
  echo "  (Redis $REDIS_NAME no existe -- teardown_infra.sh lo borra cada sesion; nada que limpiar)"
fi

echo "== 5. Verificacion: nada debe quedar con el prefijo $PREFIJO =="
QUEDAN=0
for c in "${CONTENEDORES[@]}"; do
  n=$(az storage blob list --container-name "$c" --prefix "$PREFIJO" --connection-string "$CONN_STR" \
        --num-results 1 --query "length(@)" -o tsv)
  echo "  $c/$PREFIJO: $n blob(s)"
  QUEDAN=$((QUEDAN + n))
done
if [ "$QUEDAN" -ne 0 ]; then
  echo "!! Quedan blobs con el prefijo $PREFIJO -- revisar antes de dar el entorno por limpio." >&2
  exit 1
fi
echo ""
echo "Entorno '$ENTORNO' limpio. El otro entorno no se toco."
