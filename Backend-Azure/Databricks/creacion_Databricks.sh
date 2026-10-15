#!/bin/bash

set -euo pipefail

RESOURCE_GROUP="rg-fraude-b2b"
LOCATION="westus3"
DATABRICKS_WORKSPACE="dbw-fraude-b2b-wus3"
SECRET_SCOPE="fraude-b2b"



az provider register --namespace Microsoft.Databricks

az databricks workspace create -g "$RESOURCE_GROUP" -n "$DATABRICKS_WORKSPACE" -l "$LOCATION" \
    --sku premium --enable-no-public-ip false

WORKSPACE_URL=$(az databricks workspace show \
  --resource-group "$RESOURCE_GROUP" \
  --name "$DATABRICKS_WORKSPACE" \
  --query workspaceUrl -o tsv)
echo "$WORKSPACE_URL"

echo "SIGUIENTE PASO MANUAL (una sola vez):"
echo "  1. Entra a https://$WORKSPACE_URL"
echo "  2. User Settings -> Developer -> Access tokens -> Generate"
echo "  3. Corre: databricks configure --token"
echo "     (te pedirá el host de arriba y el token generado)"
echo "  4. Luego corre ./setup_databricks_job.sh (ver carpeta Jobs)"
echo "============================================================"

