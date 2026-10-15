#!/bin/bash
# ============================================================================
# deploy_infra.sh -- recrea la infraestructura EFIMERA de una sesion (Fase 5.1, ajuste B2).
#
# Version limpia y re-ejecutable de los comandos de Infra_1.sh (que queda como registro
# historico: mezcla comandos con salidas de terminal pegadas y no es ejecutable tal cual).
# Se corre al EMPEZAR cada sesion; teardown_infra.sh borra Event Hubs + Redis al terminarla.
#
# Crea o reutiliza (si ya existe, no lo toca):
#   1. grupo de recursos (si ya existe, en la region que tenga: hoy eastus)
#   2. namespace de Event Hubs Basic + 4 hubs (2 particiones, retencion 24 h)
#   3. Authorization Rules por hub (una por rol, como en Infra_1.sh)
#      + NUEVA regla "generador-send" a NIVEL DE NAMESPACE, solo Send: el generador local publica
#        a 2 hubs con UNA connection string (src/config.py: EVENT_HUB_CONNECTION_STRING). Antes
#        la unica opcion era la clave raiz del namespace (permisos Manage) -- demasiado poder
#        para una maquina personal.
#   4. Redis Basic C0 (espera a que termine de aprovisionarse: setup lo necesita listo)
#   5. verifica que la Storage Account y los contenedores "snapshots" y "delta" existan
#      (los crea si faltan; la cuenta NO se crea aqui: guarda el estado entre sesiones y el
#      teardown normal nunca la borra -- si falta, algo raro paso y conviene revisarlo a mano)
#
# NO toca: el workspace de Databricks ni la alerta de presupuesto (ya existen, Infra_1.sh).
#
# Uso:  ./deploy_infra.sh
# Despues: (cd Jobs && ./setup_databricks_job.sh test)
# ============================================================================
set -euo pipefail

RESOURCE_GROUP="rg-fraude-b2b"
LOCATION="southcentralus"
EVENTHUB_NAMESPACE="ehns-fraude-b2b"
HUBS=("eventos-features" "eventos-contexto-cal" "eventos-decision-cads" "eventos-ground-truth")
REDIS_NAME="redis-fraude-b2b"
STORAGE_ACCOUNT="stfraudeb2bsnap"
CONTENEDORES=("snapshots" "delta")
REDIS_ESPERA_MAX_MIN=30

echo "== 0. Suscripcion activa =="
az account show --query "{suscripcion:name, id:id}" -o table

echo "== 1. Grupo de recursos =="
# rg-fraude-b2b existe en "eastus" (solo metadatos) aunque sus recursos estan en southcentralus;
# `az group create` con otra region falla (InvalidResourceGroupLocation) y, con set -e, cortaba
# el script aqui. Si ya existe se reutiliza tal cual; cada recurso lleva su propio --location.
if [ "$(az group exists --name "$RESOURCE_GROUP")" == "true" ]; then
  echo "  (ya existe $RESOURCE_GROUP en $(az group show -n "$RESOURCE_GROUP" --query location -o tsv), se reutiliza)"
else
  az group create --name "$RESOURCE_GROUP" --location "$LOCATION" -o none
fi

echo "== 2. Namespace de Event Hubs (Basic) =="
if az eventhubs namespace show -g "$RESOURCE_GROUP" -n "$EVENTHUB_NAMESPACE" -o none 2>/dev/null; then
  echo "  (ya existe $EVENTHUB_NAMESPACE, se reutiliza)"
else
  az eventhubs namespace create -g "$RESOURCE_GROUP" -n "$EVENTHUB_NAMESPACE" \
    --location "$LOCATION" --sku Basic --capacity 1 -o none
fi

for hub in "${HUBS[@]}"; do
  if az eventhubs eventhub show -g "$RESOURCE_GROUP" --namespace-name "$EVENTHUB_NAMESPACE" -n "$hub" -o none 2>/dev/null; then
    echo "  hub $hub: ya existe"
  else
    az eventhubs eventhub create -g "$RESOURCE_GROUP" --namespace-name "$EVENTHUB_NAMESPACE" -n "$hub" \
      --partition-count 2 --cleanup-policy Delete --retention-time-in-hours 24 -o none
    echo "  hub $hub: creado"
  fi
done

echo "== 3. Authorization Rules por hub (crear o actualizar) =="
regla_hub () {   # regla_hub <hub> <nombre> <derecho>
  az eventhubs eventhub authorization-rule create -g "$RESOURCE_GROUP" \
    --namespace-name "$EVENTHUB_NAMESPACE" --eventhub-name "$1" --name "$2" --rights "$3" -o none
  echo "  $1 / $2 ($3)"
}
regla_hub "eventos-features"      "generador-send"              Send
regla_hub "eventos-features"      "cal-input-listen"            Listen
regla_hub "eventos-contexto-cal"  "cal-output-send"             Send
regla_hub "eventos-contexto-cal"  "capa2a-input-listen"         Listen
regla_hub "eventos-contexto-cal"  "gesf-input-listen"           Listen
regla_hub "eventos-features"      "cads-input-listen"           Listen
regla_hub "eventos-decision-cads" "cads-output-send"            Send
regla_hub "eventos-ground-truth"  "generador-ground-truth-send" Send
# 3b es el UNICO lector de ground truth: la deteccion (CAL/2a/2b/CADS) nunca debe poder leerlo.
regla_hub "eventos-ground-truth"  "aprendizaje-input-listen"    Listen

echo "== 3.1 Regla de namespace para el generador local (solo Send) =="
az eventhubs namespace authorization-rule create -g "$RESOURCE_GROUP" \
  --namespace-name "$EVENTHUB_NAMESPACE" --name "generador-send" --rights Send -o none
echo "  $EVENTHUB_NAMESPACE / generador-send (Send, ambos hubs)"

echo "== 4. Redis Basic C0 =="
if az redis show -g "$RESOURCE_GROUP" -n "$REDIS_NAME" -o none 2>/dev/null; then
  echo "  (ya existe $REDIS_NAME, se reutiliza)"
else
  az redis create -g "$RESOURCE_GROUP" -n "$REDIS_NAME" --location "$LOCATION" \
    --sku Basic --vm-size c0 -o none
fi
echo "  esperando a que Redis termine de aprovisionarse (suele tardar 15-20 min)..."
for ((i = 0; i < REDIS_ESPERA_MAX_MIN * 2; i++)); do
  estado=$(az redis show -g "$RESOURCE_GROUP" -n "$REDIS_NAME" --query provisioningState -o tsv)
  if [ "$estado" == "Succeeded" ]; then echo "  Redis listo."; break; fi
  if [ "$estado" == "Failed" ]; then echo "!! Redis quedo en estado Failed -- revisar en el portal." >&2; exit 1; fi
  sleep 30
done
if [ "$estado" != "Succeeded" ]; then
  echo "!! Redis sigue en '$estado' tras $REDIS_ESPERA_MAX_MIN min. Vuelve a correr este script mas tarde." >&2
  exit 1
fi

echo "== 5. Storage Account y contenedores (no se crea la cuenta: guarda el estado entre sesiones) =="
if ! az storage account show -g "$RESOURCE_GROUP" -n "$STORAGE_ACCOUNT" -o none 2>/dev/null; then
  echo "!! No existe la Storage Account $STORAGE_ACCOUNT. El teardown normal nunca la borra;" >&2
  echo "!! si falta, revisar a mano (ver Infra_1.sh seccion 5) antes de seguir." >&2
  exit 1
fi
CONN_STR=$(az storage account show-connection-string -g "$RESOURCE_GROUP" -n "$STORAGE_ACCOUNT" \
  --query connectionString -o tsv)
for c in "${CONTENEDORES[@]}"; do
  az storage container create --name "$c" --connection-string "$CONN_STR" -o none
  echo "  contenedor $c: OK"
done

echo ""
echo "============================================================"
echo "Infra lista. Siguiente: (cd Jobs && ./setup_databricks_job.sh test)"
echo ""
echo "Connection string del GENERADOR LOCAL (va en el .env de tu maquina, que git ignora;"
echo "NO la pegues en ningun chat ni la versiones):"
echo "  az eventhubs namespace authorization-rule keys list -g $RESOURCE_GROUP \\"
echo "    --namespace-name $EVENTHUB_NAMESPACE --name generador-send --query primaryConnectionString -o tsv"
echo "============================================================"
