#!/bin/bash
# ============================================================================
# teardown_infra.sh
#
# Corre esto al TERMINAR cada sesión de pruebas. Los recursos que cobran
# por hora de existencia (no solo por tráfico) son: namespace de Event
# Hubs, Redis, y cualquier cluster de Databricks que haya quedado
# "running" en modo interactivo (los job clusters ya se autoterminan
# solos, pero un cluster all-purpose que hayas usado para depurar NO).
#
# Además, los Jobs PROGRAMADOS de Databricks (capa4-dtro, semanal, y
# capa5-shap-lite, diario) levantan un cluster propio según su cron aunque
# tú no estés trabajando y aunque Event Hubs/Redis ya no existan. Por eso
# el paso 1 PAUSA esos schedules y CANCELA los runs activos de los 7 jobs
# (para que un job de streaming no siga vivo contra un namespace borrado).
# setup_databricks_job.sh los reactiva al volver a trabajar. El paso usa
# databricks_jobs_util.py, que debe estar en la misma carpeta que este
# script.
#
# IMPORTANTE (Sexta Observación de Avance): la Storage Account
# ("stfraudeb2bsnap" por defecto) NUNCA se borra en el modo normal --
# ahí vive el snapshot de GESF (grafo/embeddings) y del bandit de CADS,
# y es justamente la pieza que debe sobrevivir entre sesiones para que
# el aprendizaje sea incremental de verdad. Borrarla equivale a resetear
# ese aprendizaje a cero.
#
# ACTUALIZADO -- la misma Storage Account también contiene ahora el
# contenedor "delta" (ver Infra_1.sh -- antes deploy_infra_opcion_a.sh -- sección 5.1 y
# entorno.py), al que los jobs acceden directo por abfss://. Ahí viven
# las tablas Delta decisiones_cads, decisiones_evaluadas, alertas_drift
# y explicaciones_shap_lite -- es decir, las métricas reales de la
# tesis (recall, regret del bandit, drift, atribución de factores). El
# modo normal tampoco toca esto (mismo razonamiento que GESF/CADS), pero
# el modo --todo SÍ lo borra junto con el resto del resource group --
# ver la advertencia actualizada más abajo.
#
# Uso:
#   chmod +x teardown_infra.sh
#   ./teardown_infra.sh            # pausa schedules + cancela runs de
#                                     Databricks, borra namespace Event
#                                     Hubs + Redis (Storage Account NO
#                                     se toca -- ni "snapshots" ni "delta")
#   ./teardown_infra.sh --todo     # además borra el workspace Databricks
#                                     y el grupo de recursos COMPLETO --
#                                     esto SÍ incluye la Storage Account
#                                     (queda dentro del mismo resource
#                                     group) y por lo tanto BORRA
#                                     PERMANENTEMENTE tanto los snapshots
#                                     de GESF/CADS (contenedor "snapshots")
#                                     COMO las tablas Delta con las
#                                     métricas de la tesis (contenedor
#                                     "delta"). Úsalo solo al terminar
#                                     el proyecto por completo, no entre
#                                     sesiones de trabajo normales.
# ============================================================================

set -euo pipefail

RESOURCE_GROUP="rg-fraude-b2b"
EVENTHUB_NAMESPACE="ehns-fraude-b2b"
REDIS_NAME="redis-fraude-b2b"
DATABRICKS_WORKSPACE="dbw-fraude-b2b-wus3"   # westus3 desde 5.1-D (el de southcentralus no tenia VMs)

# Los jobs que registra setup_databricks_job.sh, en AMBOS entornos (sufijo -test / -tesis):
# un job de streaming con 5 tareas (la cuota solo admite un cluster, ver ese script) y 2 batch.
# Se pausan los 6; databricks_jobs_util.py pausar ignora los que no existan.
JOBS_BASE=(
  "pipeline-streaming"
  "capa4-dtro"
  "capa5-shap-lite"
)
JOBS_PIPELINE=()
for e in test tesis; do
  for j in "${JOBS_BASE[@]}"; do JOBS_PIPELINE+=("$j-$e"); done
done
# databricks_jobs_util.py: en la misma carpeta que este script (si se copiaron todos juntos a
# Cloud Shell) o en Jobs/ (layout del repo: este script en ReposDoc/, el helper en ReposDoc/Jobs/).
AQUI_TD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UTIL="$AQUI_TD/databricks_jobs_util.py"
[ -f "$UTIL" ] || UTIL="$AQUI_TD/Jobs/databricks_jobs_util.py"

MODO="${1:-parcial}"

echo "== 1. Databricks: pausando schedules y cancelando runs activos de los Jobs =="
# Va PRIMERO (antes de borrar Event Hubs/Redis) para que ningún streaming
# quede corriendo contra recursos que ya no existen. Si la API de
# Databricks falla, el teardown NO se aborta: lo importante es que los
# Azure de abajo se borren igual; al final se te recuerda hacerlo a mano.
JOBS_PAUSADOS=1
if [ -f "$UTIL" ] && command -v python3 &> /dev/null; then
  python3 "$UTIL" pausar "${JOBS_PIPELINE[@]}" || JOBS_PAUSADOS=0
else
  echo "  !! No encuentro $UTIL o python3 en esta máquina"
  JOBS_PAUSADOS=0
fi

echo "== 2. Verificando clusters de Databricks activos (interactivos) =="
# Los "job clusters" (new_cluster en los Jobs) se autoterminan solos.
# Esto solo importa si creaste un cluster all-purpose para depurar a mano.
if command -v databricks &> /dev/null; then
  # CLI nuevo: "clusters list -o json" devuelve una lista (el heredado devolvia {"clusters": [...]});
  # se aceptan las dos formas.
  CLUSTERS_ACTIVOS=$(databricks clusters list -o json 2>/dev/null \
    | python3 -c "import json,sys; d=json.load(sys.stdin); d=d.get('clusters',[]) if isinstance(d,dict) else d; print('\n'.join(c['cluster_id'] for c in d if c.get('state') in ('RUNNING','PENDING')))" 2>/dev/null || true)
  if [ -n "$CLUSTERS_ACTIVOS" ]; then
    echo "$CLUSTERS_ACTIVOS" | while read -r cid; do
      echo "  -> Deteniendo cluster $cid"
      databricks clusters delete "$cid" || true
    done
  else
    echo "  (sin clusters interactivos activos)"
  fi
else
  echo "  (databricks-cli no configurado en esta máquina, revisa manualmente en el workspace)"
fi

echo "== 3. Borrando namespace de Event Hubs (cobra por hora de existencia) =="
az eventhubs namespace delete \
  --resource-group "$RESOURCE_GROUP" \
  --name "$EVENTHUB_NAMESPACE" \
  -o none || echo "  (ya no existía)"

echo "== 4. Borrando Redis (cobra por hora de existencia, no se puede pausar) =="
az redis delete \
  --resource-group "$RESOURCE_GROUP" \
  --name "$REDIS_NAME" \
  --yes \
  -o none || echo "  (ya no existía)"

if [ "$MODO" == "--todo" ]; then
  echo "!! ADVERTENCIA: --todo borra el grupo de recursos completo, lo que"
  echo "!! incluye la Storage Account con:"
  echo "!!   - contenedor 'snapshots' -> grafo/embeddings de GESF y el bandit de CADS"
  echo "!!   - contenedor 'delta'     -> decisiones_cads, decisiones_evaluadas,"
  echo "!!     alertas_drift, explicaciones_shap_lite (las METRICAS DE LA TESIS)"
  echo "!! Ni el aprendizaje ni las métricas acumuladas son recuperables después de esto."
  echo "== 5. Borrando workspace de Databricks =="
  az databricks workspace delete \
    --resource-group "$RESOURCE_GROUP" \
    --name "$DATABRICKS_WORKSPACE" \
    --yes \
    -o none || echo "  (ya no existía)"

  echo "== 6. Borrando el grupo de recursos completo =="
  az group delete --name "$RESOURCE_GROUP" --yes --no-wait
  echo "  (borrado en segundo plano, puede tardar unos minutos)"
else
  echo ""
  echo "Nota: el workspace de Databricks NO cobra por hora de existencia"
  echo "en sí mismo (solo el cómputo). Se dejó intacto para no perder la"
  echo "config de Repos/secret scope ni las definiciones de los Jobs (sus"
  echo "schedules quedaron pausados, no borrados). La Storage"
  echo "Account tampoco se tocó -- ahí siguen tanto el estado de GESF/CADS"
  echo "(contenedor 'snapshots') como las tablas Delta con tus métricas"
  echo "(contenedor 'delta'), listas para la próxima sesión."
  echo "Si quieres borrar TODO (incluido el workspace, la Storage Account"
  echo "y el resource group), corre:"
  echo "  ./teardown_infra.sh --todo"

  if [ "$JOBS_PAUSADOS" -eq 0 ]; then
    echo ""
    echo "!! ATENCIÓN: NO pude pausar los Jobs de Databricks (ver el paso 1)."
    echo "!! Hazlo a mano para que no sigan levantando clusters con tu crédito:"
    echo "!!   Workflows -> pipeline-streaming-{test,tesis} -> cancela el run activo"
    echo "!!   Workflows -> Job runs -> cancela cualquier run activo"
    echo "!! (o corre: python3 Jobs/databricks_jobs_util.py pausar pipeline-streaming-test pipeline-streaming-tesis)"
  fi
fi

echo ""
echo "============================================================"
echo "Teardown completado. Para volver a trabajar:"
echo "  ./deploy_infra.sh && (cd Jobs && ./setup_databricks_job.sh test)   # o tesis"
echo "(setup_databricks_job.sh reutiliza los Jobs que ya existen, sin"
echo " duplicarlos; reactiva los schedules de capa4-dtro/capa5-shap-lite;"
echo " las tablas Delta se leen directo por abfss://, sin mount)"
echo "============================================================"
