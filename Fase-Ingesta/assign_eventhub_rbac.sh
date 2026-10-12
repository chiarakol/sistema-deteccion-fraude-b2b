#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# RBAC de mínimo privilegio sobre los Event Hubs, vía Managed
# Identity (recomendado en vez de connection strings/SAS).
#
# Requiere que ya existan las identidades administradas de:
#   - el generador (productor)      -> rol Sender
#   - CAL                            -> rol Receiver, SOLO en eventos-features
#   - GESF                           -> rol Receiver, SOLO en eventos-features
#   - el job de evaluación offline   -> rol Receiver, SOLO en eventos-ground-truth
#
# Si aún no tienes esas identidades creadas (por ejemplo, porque
# CAL/GESF corren en Azure Stream Analytics o Databricks), primero
# habilita su Managed Identity y reemplaza los PRINCIPAL_ID de abajo.
# ============================================================

RESOURCE_GROUP="rg-fraude-b2b"
NAMESPACE="eventhub-fraude-b2b"
SUBSCRIPTION_ID="$(az account show --query id -o tsv)"

HUB_FEATURES="eventos-features"
HUB_GROUND_TRUTH="eventos-ground-truth"

# --- IDs de las identidades administradas (reemplaza con los reales) ---
GENERATOR_PRINCIPAL_ID="<object-id-identidad-generador>"
CAL_PRINCIPAL_ID="<object-id-identidad-cal>"
GESF_PRINCIPAL_ID="<object-id-identidad-gesf>"
EVAL_PRINCIPAL_ID="<object-id-identidad-evaluacion-offline>"

# --- Scopes: el rol se asigna a nivel de EVENT HUB, no del namespace ---
# Esto es lo que hace imposible (no solo "por convención") que CAL/GESF
# lean ground_truth: el rol nunca se les asigna sobre ese hub.
SCOPE_FEATURES="/subscriptions/${SUBSCRIPTION_ID}/resourceGroups/${RESOURCE_GROUP}/providers/Microsoft.EventHub/namespaces/${NAMESPACE}/eventhubs/${HUB_FEATURES}"
SCOPE_GROUND_TRUTH="/subscriptions/${SUBSCRIPTION_ID}/resourceGroups/${RESOURCE_GROUP}/providers/Microsoft.EventHub/namespaces/${NAMESPACE}/eventhubs/${HUB_GROUND_TRUTH}"

echo "== Generador: Sender sobre AMBOS hubs (publica features y ground_truth) =="
az role assignment create \
  --assignee-object-id "$GENERATOR_PRINCIPAL_ID" \
  --assignee-principal-type ServicePrincipal \
  --role "Azure Event Hubs Data Sender" \
  --scope "$SCOPE_FEATURES"

az role assignment create \
  --assignee-object-id "$GENERATOR_PRINCIPAL_ID" \
  --assignee-principal-type ServicePrincipal \
  --role "Azure Event Hubs Data Sender" \
  --scope "$SCOPE_GROUND_TRUTH"

echo "== CAL: Receiver SOLO sobre eventos-features =="
az role assignment create \
  --assignee-object-id "$CAL_PRINCIPAL_ID" \
  --assignee-principal-type ServicePrincipal \
  --role "Azure Event Hubs Data Receiver" \
  --scope "$SCOPE_FEATURES"

echo "== GESF: Receiver SOLO sobre eventos-features =="
az role assignment create \
  --assignee-object-id "$GESF_PRINCIPAL_ID" \
  --assignee-principal-type ServicePrincipal \
  --role "Azure Event Hubs Data Receiver" \
  --scope "$SCOPE_FEATURES"

echo "== Job de evaluación offline: Receiver SOLO sobre eventos-ground-truth =="
az role assignment create \
  --assignee-object-id "$EVAL_PRINCIPAL_ID" \
  --assignee-principal-type ServicePrincipal \
  --role "Azure Event Hubs Data Receiver" \
  --scope "$SCOPE_GROUND_TRUTH"

echo "== Verificación: listar asignaciones sobre eventos-features =="
az role assignment list --scope "$SCOPE_FEATURES" --output table

echo "== Verificación: listar asignaciones sobre eventos-ground-truth =="
az role assignment list --scope "$SCOPE_GROUND_TRUTH" --output table
