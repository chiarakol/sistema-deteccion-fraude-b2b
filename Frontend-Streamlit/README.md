# Panel de Riesgo B2B (Streamlit)

Panel de monitoreo del sistema de detección de fraude B2B. Muestra qué decidió el CADS, por qué
(explicación del score), cómo aprende el bandit y si hay deriva (DTRO).

Vistas: **Resumen**, **Transacciones** (con detalle y explicación), **Aprendizaje** y **Deriva**.

## Probarlo en tu computadora

```powershell
cd Frontend-Streamlit
pip install -r requirements.txt
streamlit run app.py
```

Se abre en http://localhost:8501 con **datos de ejemplo**.

## Usar tus datos reales

**Opción 1: subir CSV.** En la barra lateral elige "Subir CSV" y sube `decisiones_cads.csv`
(obligatorio) y, si quieres, `decisiones_evaluadas.csv`, `explicaciones_shap_lite.csv` y
`alertas_drift.csv`. Son los que exporta `verificar_corrida.py`. El panel reconoce cada archivo por sus columnas.

**Opción 2: leer Azure directo.** Copia `.streamlit/secrets.toml.example` como
`.streamlit/secrets.toml` y completa la cuenta y la clave de la Storage Account. Aparece la opción
"Azure (Delta)" y el panel lee `abfss://delta@<cuenta>.dfs.core.windows.net/<entorno>/<tabla>`.
`secrets.toml` ya está en `.gitignore`: nunca lo subas a GitHub.

Obtener la clave:

```powershell
az storage account keys list -g rg-fraude-b2b -n stfraudeb2bsnap --query "[0].value" -o tsv
```

## Desplegar en Azure (App Service)

```powershell
az webapp up --name panel-fraude-b2b --resource-group rg-fraude-b2b --runtime "PYTHON:3.12" --sku B1 --location southcentralus
az webapp config set --resource-group rg-fraude-b2b --name panel-fraude-b2b --startup-file "python -m streamlit run app.py --server.port 8000 --server.address 0.0.0.0"
az webapp config appsettings set --resource-group rg-fraude-b2b --name panel-fraude-b2b --settings AZURE_STORAGE_ACCOUNT=stfraudeb2bsnap AZURE_STORAGE_KEY=<clave> PIPELINE_ENTORNO=tesis
az webapp config set --resource-group rg-fraude-b2b --name panel-fraude-b2b --web-sockets-enabled true
```

Streamlit necesita WebSockets, por eso el último comando. La clave va como configuración de la app,
no dentro del código.

## Archivos

- `app.py`: las vistas.
- `datos.py`: carga (ejemplo, Delta, CSV), unión de tablas y cálculo de la recompensa del bandit
  (misma matriz que `capa3b_aprendizaje_bandit.py`).
