#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Infraestructura de Event Hubs para el pipeline de detección
# de fraude B2B: ingesta -> CAL / GESF -> evaluación offline.
# ============================================================

# ---- Variables (ajusta según tu suscripción/región) ----
RESOURCE_GROUP="rg-fraude-b2b"
LOCATION="brazilsouth"                # región más cercana a LatAm; usa "eastus2" u otra si prefieres
NAMESPACE="eventhub-fraude-b2b"        # debe ser único a nivel global de Azure
SKU="Standard"                         # OBLIGATORIO Standard: Basic no permite consumer groups propios
CAPACITY=1                             # unidades de throughput (1 TU = 1MB/s in, 2MB/s out; sube si hace falta)

HUB_FEATURES="eventos-features"
HUB_GROUND_TRUTH="eventos-ground-truth"

PARTITIONS_FEATURES=4                  # más particiones: lo leen 2 consumidores (CAL y GESF) en paralelo
PARTITIONS_GROUND_TRUTH=2              # volumen menor, un solo consumidor (evaluación offline)

RETENTION_HOURS=24                     # retención de mensajes (Standard permite hasta 168h = 7 días)

CG_CAL="cal"
CG_GESF="gesf"
CG_EVAL="evaluacion-offline"

echo "== 1. Resource group =="
az group create \
  --name "$RESOURCE_GROUP" \
  --location "$LOCATION" \
  --output table

echo "== 2. Namespace de Event Hubs (Standard, habilita consumer groups propios) =="
az eventhubs namespace create \
  --resource-group "$RESOURCE_GROUP" \
  --name "$NAMESPACE" \
  --location "$LOCATION" \
  --sku "$SKU" \
  --capacity "$CAPACITY" \
  --enable-auto-inflate false \
  --output table

echo "== 3. Event Hub: eventos-features =="
az eventhubs eventhub create \
  --resource-group "$RESOURCE_GROUP" \
  --namespace-name "$NAMESPACE" \
  --name "$HUB_FEATURES" \
  --partition-count "$PARTITIONS_FEATURES" \
  --retention-time "$RETENTION_HOURS" \
  --output table

echo "== 4. Event Hub: eventos-ground-truth =="
az eventhubs eventhub create \
  --resource-group "$RESOURCE_GROUP" \
  --namespace-name "$NAMESPACE" \
  --name "$HUB_GROUND_TRUTH" \
  --partition-count "$PARTITIONS_GROUND_TRUTH" \
  --retention-time "$RETENTION_HOURS" \
  --output table

echo "== 5. Consumer groups sobre eventos-features: uno para CAL, otro para GESF =="
# Cada uno lee el mismo stream de forma independiente, a su propio ritmo.
az eventhubs eventhub consumer-group create \
  --resource-group "$RESOURCE_GROUP" \
  --namespace-name "$NAMESPACE" \
  --eventhub-name "$HUB_FEATURES" \
  --name "$CG_CAL" \
  --output table

az eventhubs eventhub consumer-group create \
  --resource-group "$RESOURCE_GROUP" \
  --namespace-name "$NAMESPACE" \
  --eventhub-name "$HUB_FEATURES" \
  --name "$CG_GESF" \
  --output table

echo "== 6. Consumer group sobre eventos-ground-truth: solo evaluación offline =="
az eventhubs eventhub consumer-group create \
  --resource-group "$RESOURCE_GROUP" \
  --namespace-name "$NAMESPACE" \
  --eventhub-name "$HUB_GROUND_TRUTH" \
  --name "$CG_EVAL" \
  --output table

echo "== Listo. Resumen de la infraestructura creada =="
az eventhubs eventhub list \
  --resource-group "$RESOURCE_GROUP" \
  --namespace-name "$NAMESPACE" \
  --output table
