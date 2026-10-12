#!/usr/bin/env bash
set -euo pipefail

# Opción rápida para DESARROLLO LOCAL (DRY_RUN=false probando contra Azure real).
# En producción usa Managed Identity (ver assign_eventhub_rbac.sh) en vez de esto.

RESOURCE_GROUP="rg-fraude-b2b"
NAMESPACE="eventhub-fraude-b2b"
AUTH_RULE_NAME="generador-send-only"

echo "== Crear regla de autorización a nivel de NAMESPACE, solo permiso de Send =="
# A nivel de namespace (sin --eventhub-name) para poder reusar la misma
# connection string apuntando a distintos hubs con eventhub_name en el SDK,
# tal como espera src/producer/eventhub_producer.py.
az eventhubs namespace authorization-rule create \
  --resource-group "$RESOURCE_GROUP" \
  --namespace-name "$NAMESPACE" \
  --name "$AUTH_RULE_NAME" \
  --rights Send \
  --output table

echo "== Obtener la connection string (esto va en EVENT_HUB_CONNECTION_STRING) =="
az eventhubs namespace authorization-rule keys list \
  --resource-group "$RESOURCE_GROUP" \
  --namespace-name "$NAMESPACE" \
  --name "$AUTH_RULE_NAME" \
  --query primaryConnectionString \
  --output tsv
