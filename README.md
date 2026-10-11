# Generador de eventos sintéticos B2B (Python)

Servicio único que genera de forma continua eventos sintéticos combinando tres
fenómenos de fraude distintos (IEEE-CIS-like, PaySim-like, grafo B2B propio),
los valida contra un JSON Schema, y los publica hacia Azure Event Hub (tier
**Basic**) — **separados en tres hubs** (`features-cal` / `features-gesf` /
`ground-truth`) para evitar data leakage hacia el sistema de detección y para
que los dos consumidores de `features` (CAL y GESF) lean de forma
independiente pese a que Basic no soporta múltiples consumer groups.

## Documentación

- [`docs/DISENO_SIMULADOR.md`](docs/DISENO_SIMULADOR.md) — diseño completo del
  simulador: arquitectura, fundamento teórico de cada generador y del grafo
  (con referencias bibliográficas), justificación de cada decisión técnica,
  y evidencia empírica de validación.
- [`docs/ejemplos_fraude.json`](docs/ejemplos_fraude.json) — un evento real
  (par `features`/`ground_truth`) por cada uno de los 9 subtipos de
  `tipo_fraude_simulado`, generado y validado contra los tres schemas.

## Por qué un solo servicio

Los tres "generadores" son módulos internos (`src/generators/*.py`), no procesos
separados. Todos escriben al mismo contrato interno (`internal_event_schema.json`)
y comparten el mismo estado de grafo (`src/graph/b2b_graph_state.py`), que es lo
que permite calcular `relacion_historica` y `grado_conectividad` de forma
coherente entre los tres tipos de evento. Tener programas separados rompería
esa coherencia y duplicaría la lógica de conexión a Event Hub.

## Por qué tres hubs (features CAL / features GESF / ground_truth)

El evento sintético trae `es_fraude` y `tipo_fraude_simulado` porque nosotros
generamos el escenario y conocemos la verdad de fondo. Pero el sistema de
detección **nunca** debe recibir esa etiqueta como input al momento de
clasificar — en producción real jamás existiría en ese instante, y si el
modelo la ve durante entrenamiento/inferencia, no está detectando fraude,
está leyendo la respuesta (data leakage).

Por eso cada evento generado internamente se **parte en dos mensajes** antes
de publicarse, unidos por el mismo `event_id` — y el mensaje de `features` se
publica además **por duplicado** (fan-out), uno por consumidor:

```
                                            ┌──> hub "eventos-features-cal"  ──> CAL
                                            │    (SIN es_fraude / tipo_fraude_simulado)
                                            ├──> hub "eventos-features-gesf" ──> GESF
[generador] → evento interno → split_event ┤    (mismo contenido, fan-out)
                                            │
                                            └──> hub "eventos-ground-truth" ──> Almacén de evaluación
                                                 (solo event_id + es_fraude + tipo_fraude_simulado)
```

```
[ieee_cis_generator] ─┐
[paysim_generator]    ├─> [validar interno] ─> [split_event] ─┬─> [validar features] ──┬─> hub features-cal
[b2b_graph_generator] ─┘                                       │                        └─> hub features-gesf
                                                                 └─> [validar ground_truth] ──> hub ground_truth
```

**Por qué el fan-out y no un solo hub `features` con dos consumer groups:**
el namespace es tier **Basic**, que solo admite el consumer group `$Default`
por hub — CAL y GESF no pueden compartir un hub y avanzar cada uno su propio
offset sin pisarse (eso requeriría Standard). La alternativa más barata es
que el productor publique el mismo evento dos veces, en dos hubs físicamente
separados. Desarrollo completo del trade-off (costo vs. Standard, patrón
*Publish-Subscribe Channel*, aislamiento RBAC entre CAL y GESF, y por qué una
falla parcial del fan-out se trata como falla del lote completo) en
[`docs/DISENO_SIMULADOR.md`](docs/DISENO_SIMULADOR.md), sección 2.2.

En Azure, a CAL y a GESF se les debería asignar un rol/política de acceso que
**solo** les permita leer su propio hub — ni siquiera visibilidad sobre el
hub del otro consumidor ni sobre `ground_truth`. Ese último hub se consume
aparte, en un job de evaluación offline que cruza predicción vs. verdad por
`event_id`, y no se duplica (un único consumidor).

## 1. Correr en local (sin Azure)

```bash
python3 -m venv .venv
source .venv/bin/activate      # en Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env           # DRY_RUN=true por defecto, no requiere credenciales
python -m src.main
```

Deberías ver en consola dos bloques por cada lote: uno etiquetado
`[DRY_RUN -> eventos-features (fan-out -> CAL + GESF)]` (sin ninguna
referencia a fraude — esto es lo que verían CAL y GESF) y otro
`[DRY_RUN -> eventos-ground-truth]` (solo `event_id`, `es_fraude` y
`tipo_fraude_simulado`, para evaluación offline). `Ctrl+C` cierra limpio y
persiste el estado del grafo en `.local-state/graph-state.json` (así al
reiniciar el proceso, la relación histórica entre compradores y proveedores
no se pierde).

En este modo local, además de imprimir en consola, cada evento se escribe
como **JSON Lines** (un objeto JSON por línea, payload completo) en
`output/`:

```
output/
├── eventos-features-cal.jsonl   # lo que vería CAL (fan-out, idéntico a features-gesf)
├── eventos-features-gesf.jsonl  # lo que vería GESF (fan-out, idéntico a features-cal)
└── eventos-ground-truth.jsonl   # etiqueta real, para evaluación offline (un único archivo)
```

Es el mismo mecanismo que en Azure (mismo `event_id` para cruzar features con
ground_truth, y el mismo evento de features duplicado en dos archivos como en
Azure se duplica en dos hubs), pero como archivos locales — útil para
entrenar/analizar sin depender de un Event Hub real. Se escribe en modo
*append*: cada corrida suma al dataset existente (igual que el estado del
grafo). Para empezar un dataset limpio, borra la carpeta `output/` antes de
correr. Este mecanismo **solo existe en `DRY_RUN=true`**: en producción
(`DRY_RUN=false`) los eventos van a Event Hub y no se escribe nada a disco.
La carpeta destino es configurable con `OUTPUT_DIR` (por defecto `output`).

Para probar solo el validador de schema con un evento de ejemplo — incluye un
caso negativo que confirma que si `es_fraude` se cuela en el evento de
features, la validación lo rechaza:

```bash
python -m src.schema.validator
```

### Parámetros ajustables (`.env`)

| Variable | Qué controla |
|---|---|
| `GENERATOR_INTERVAL_SECONDS` | cada cuánto se emite un lote |
| `GENERATOR_BATCH_SIZE` | cuántos eventos por lote |
| `NUM_COMPRADORES` / `NUM_PROVEEDORES` | tamaño inicial del grafo B2B simulado |
| `ACTIVE_SOURCES` | qué generadores están activos, separados por coma |
| `OUTPUT_DIR` | carpeta donde se escribe el dataset local en `DRY_RUN=true` (JSON Lines, ver arriba) |
| `FRAUD_RATE` | tasa de fraude global (fallback) |
| `FRAUD_RATE_IEEE_CIS` / `FRAUD_RATE_PAYSIM` / `FRAUD_RATE_B2B_GRAPH` | tasa de fraude por fuente (si se deja vacío, usa `FRAUD_RATE`) |
| `MONTO_SIGMA_LOG` / `MONTO_FRAUDE_MULTIPLICADOR` | forma y solape de la distribución lognormal de montos entre fraude/no-fraude |
| `UMBRAL_REPORTE_ESTRUCTURACION` | umbral simulado para el patrón de estructuración/smurfing |
| `VELOCITY_WINDOW_MINUTES` | ventana de la feature de velocidad de transacciones |
| `PREFERENTIAL_ATTACHMENT_ALPHA` | sesgo hacia entidades ya conectadas al elegir contraparte (0=uniforme, 1=proporcional al grado) |
| `ENTITY_CHURN_RATE` / `MAX_COMPRADORES` / `MAX_PROVEEDORES` | alta de empresas nuevas durante la ejecución |
| `NUM_EMPRESAS_HIBRIDAS` | empresas que actúan como comprador Y proveedor (requisito para que existan ciclos dirigidos reales) |
| `NUM_FRAUD_RINGS` / `RING_SIZE` / `RING_ROUTING_BIAS` | anillos de colusión y con qué frecuencia se enruta tráfico fraudulento hacia ellos |
| `CYCLE_DETECTION_MAX_HOPS` | profundidad máxima de búsqueda al detectar ciclos de facturación |

### Por qué el dataset ya no es "trivial" de resolver

Una primera versión de este generador tenía dos problemas que lo hacían poco
útil como dataset de entrenamiento real:

1. **El monto separaba casi perfectamente fraude de no-fraude** (rangos
   uniformes disjuntos). Un modelo aprendía "monto alto → fraude" y ganaba
   sin usar ninguna feature de grafo, dispositivo o comportamiento — lo
   opuesto a lo que se quiere validar. Ahora `sample_monto()` usa una
   lognormal con solape configurable (`MONTO_SIGMA_LOG`,
   `MONTO_FRAUDE_MULTIPLICADOR`): el monto sigue siendo señal, pero no basta.
2. **`forma_parte_de_ciclo` era un flag `random.random() < 0.01`**, sin
   relación con el grafo real. La feature más característica de fraude B2B
   (facturación circular) era ruido. Ahora `graph_state` mantiene un grafo
   dirigido real (`networkx`) sobre un subconjunto de **empresas híbridas**
   (actúan como comprador y como proveedor) organizadas en **anillos de
   colusión**; `cierra_ciclo()` hace una búsqueda BFS acotada
   (`CYCLE_DETECTION_MAX_HOPS`) para decidir si la transacción actual cierra
   un ciclo dirigido de verdad, y de qué longitud (2 = colusión directa
   comprador-proveedor, 3+ = facturación cíclica).

Además: `dias_desde_ultima_transaccion` ahora se calcula de la fecha real
(antes estaba fijo en `0`), el grado de conectividad se muestrea con sesgo
de *preferential attachment* (grafos B2B reales son scale-free, no
uniformes), hay churn de entidades (`ENTITY_CHURN_RATE`) para que la
población no sea estática, y cada fuente tiene su propia tasa de fraude.

### Taxonomía de fraude simulada (`tipo_fraude_simulado`)

| Fuente | Subtipo | Señal que lo genera |
|---|---|---|
| `ieee_cis_sim` | `cuenta_robada` | fraude con dispositivo "reconocido" (sesión/token robado) |
| `ieee_cis_sim` | `dispositivo_no_reconocido` | fraude con dispositivo/red nuevos |
| `paysim_sim` | `mula_de_dinero` | transferencia/cash_out de monto elevado |
| `paysim_sim` | `estructuracion` | montos repetidos justo debajo de `UMBRAL_REPORTE_ESTRUCTURACION`, en ráfaga |
| `b2b_graph_sim` | `proveedor_fantasma` | proveedor de baja conectividad (`grado≤1`) con monto alto |
| `b2b_graph_sim` | `colusion_comprador_proveedor` | ciclo dirigido real de longitud 2 (arista recíproca) |
| `b2b_graph_sim` | `facturacion_ciclica` | ciclo dirigido real de longitud 3+ |
| `b2b_graph_sim` | `sobrefacturacion` / `abuso_credito` | fraude sin patrón de red asociado |

Un evento real de ejemplo por cada subtipo (payload completo, `features` +
`ground_truth`) está en [`docs/ejemplos_fraude.json`](docs/ejemplos_fraude.json).

**Nota de migración:** el formato de `.local-state/graph-state.json` cambió
(incluye empresas híbridas y anillos). Si vienes de una versión anterior,
borra ese archivo antes de correr — el proceso lo regenera solo.

## 2. Probar contra Event Hub real (todavía en local)

Cuando tengas un namespace de Event Hub (tier **Basic**) creado en Azure:

```env
DRY_RUN=false
EVENT_HUB_CONNECTION_STRING=Endpoint=sb://....   # connection string de NAMESPACE, sin EntityPath
EVENT_HUB_NAME_FEATURES_CAL=eventos-features-cal
EVENT_HUB_NAME_FEATURES_GESF=eventos-features-gesf
EVENT_HUB_NAME_GROUND_TRUTH=eventos-ground-truth
```

Necesitas crear los tres Event Hubs (entidades) dentro del mismo namespace
antes de correr esto — el servicio no los crea automáticamente.

Basic tier solo admite el consumer group `$Default` por hub. Como CAL y GESF
son dos consumidores independientes del stream de `features`, no pueden leer
del mismo hub con consumer groups separados (eso requeriría Standard) — en
su lugar, cada evento de `features` se publica por duplicado (fan-out) en
`eventos-features-cal` y `eventos-features-gesf`. `ground_truth` sigue
teniendo un único consumidor y no se duplica.

Corre igual (`python -m src.main`), pero ahora publica de verdad. Este es el
paso intermedio antes de contenerizar: valida que las credenciales y el nombre
del hub son correctos sin depender aún del despliegue.

## 3. Empaquetar en contenedor

```bash
docker build -t b2b-event-generator .
docker run --env-file .env b2b-event-generator
```

## 4. Desplegar en Azure Container Apps

Notas para cuando pases a esta etapa (no incluido en este esqueleto porque
depende de tu suscripción/resource group):

- Sube la imagen a **Azure Container Registry** (`az acr build ...`).
- Crea el Container App con `az containerapp create`, apuntando a esa imagen.
- En vez de `EVENT_HUB_CONNECTION_STRING`, usa `USE_MANAGED_IDENTITY=true` +
  `EVENT_HUB_NAMESPACE=<namespace>.servicebus.windows.net`, y asígnale al
  Container App una **Managed Identity** con rol `Azure Event Hubs Data Sender`
  sobre el namespace. Evitas manejar secretos.
- A CAL asígnale rol `Azure Event Hubs Data Receiver` **solo sobre el hub
  `eventos-features-cal`**, y a GESF solo sobre `eventos-features-gesf` —
  nunca sobre el namespace completo, así queda imposible que cualquiera de
  los dos lea `eventos-ground-truth` (ni el hub del otro) por accidente.
- **Importante:** `graph_state` persiste ahora mismo en un archivo local
  (`.local-state/graph-state.json`). En Container Apps el filesystem no es
  persistente entre restarts/réplicas, así que antes de escalar a más de una
  réplica hay que migrar ese estado a algo compartido (Azure Table Storage,
  Redis/Azure Cache, o una base de datos). Mientras sea una sola réplica de
  prueba, puedes montar un volumen de Azure Files para no perder el estado
  entre reinicios.
- Configura `min replicas = 1` si quieres que el flujo sea realmente continuo
  (con `0` se apagaría entre invocaciones, rompiendo la simulación de tráfico
  constante).

## Estructura

```
src/
├── config.py                        # variables de entorno centralizadas
├── main.py                          # loop async: genera -> valida -> split -> publica (fan-out features + ground_truth)
├── schema/
│   ├── internal_event_schema.json   # contrato completo, solo interno (pre-split)
│   ├── features_event_schema.json   # contrato de los hubs "eventos-features-cal"/"-gesf" (sin etiqueta)
│   ├── ground_truth_schema.json     # contrato del hub "eventos-ground-truth"
│   ├── event_split.py               # parte el evento interno en features/ground_truth (el fan-out es del producer, no del split)
│   └── validator.py                 # valida contra los tres schemas
├── generators/
│   ├── common.py                    # helpers compartidos
│   ├── ieee_cis_generator.py        # fenómeno: compra online / cuenta comprometida
│   ├── paysim_generator.py          # fenómeno: flujo de fondos / mula de dinero
│   └── b2b_graph_generator.py       # fenómeno: documentos, red, ciclos de facturación
├── graph/
│   └── b2b_graph_state.py           # estado persistente del grafo B2B
└── producer/
    └── eventhub_producer.py         # ConsolePublisher (local) / EventHubPublisher (Azure, 3 hubs, fan-out CAL+GESF)
```
