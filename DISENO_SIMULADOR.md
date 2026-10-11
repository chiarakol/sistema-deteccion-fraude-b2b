# Diseño del simulador de eventos sintéticos B2B para detección de fraude

**Proyecto:** Generador de datos sintéticos — Fase 1 (Tesis)
**Módulo:** `b2b-event-generator-py`
**Alcance de este documento:** arquitectura, fundamento teórico de cada componente, decisiones de diseño técnico y su justificación, taxonomía de fraude generada, y evidencia empírica de que el pipeline funciona como se especifica.

---

## 1. Resumen

Este servicio genera de forma continua eventos sintéticos de transacciones B2B, combinando **tres fenómenos de fraude distintos pero coherentes entre sí**, y los publica en tres Event Hubs (tier **Basic**) separados por propósito: `eventos-features-cal` y `eventos-features-gesf` (mismo contenido, uno por consumidor, vía *fan-out*) y `eventos-ground-truth` (etiqueta real, un único consumidor), de modo que el sistema de detección aguas abajo nunca tenga acceso a la etiqueta de fraude (*data leakage*).

El objetivo de diseño no es solo "generar datos con una columna `es_fraude`", sino producir un dataset donde:

1. La etiqueta **no sea recuperable trivialmente** a partir de una sola variable (p. ej. el monto), porque eso invalidaría cualquier evaluación posterior de un modelo de grafo/comportamiento.
2. Los patrones de fraude modelados tengan **correlato en la literatura de fraude financiero y B2B real**, no sean arbitrarios.
3. Las features de red (**grado de conectividad, ciclos de facturación**) se calculen sobre una **estructura de grafo real**, no sobre banderas aleatorias — porque la tesis en sí misma argumenta que el grafo aporta valor.

---

## 2. Arquitectura general

```mermaid
flowchart LR
    subgraph Generadores
        A[ieee_cis_sim]
        B[paysim_sim]
        C[b2b_graph_sim]
    end
    subgraph Estado compartido
        G[(graph_state<br/>networkx.DiGraph)]
    end
    A <--> G
    B <--> G
    C <--> G
    A --> V[validar_evento_interno]
    B --> V
    C --> V
    V --> S[split_event]
    S --> F[validar_evento_features]
    S --> GT[validar_evento_ground_truth]
    F --> TCAL[hub: eventos-features-cal]
    F --> TGESF[hub: eventos-features-gesf]
    GT --> TGT[hub: eventos-ground-truth]
    TCAL --> D1[CAL]
    TGESF --> D2[GESF]
    TGT --> E[Evaluación offline<br/>por event_id]
```

### 2.1 Por qué un solo servicio con tres generadores internos

Los tres "generadores" son módulos Python (`src/generators/*.py`), no procesos independientes. Comparten un único estado de grafo (`src/graph/b2b_graph_state.py`) porque `relacion_historica` (desviación respecto al monto histórico de una relación) y `grado_conectividad` **solo tienen sentido si existe un estado persistente común** entre los tres fenómenos: un comprador que aparece en un evento tipo IEEE-CIS y otro tipo PaySim debe ser *la misma entidad*, con *el mismo historial*, para que el grafo resultante sea internamente consistente. Programas separados con estados separados romperían esa coherencia.

### 2.2 Por qué Basic tier + fan-out, y no Standard con múltiples consumer groups

El diseño original de este servicio asumía un único namespace **Standard** con dos hubs (`eventos-features`, `eventos-ground-truth`). Esta sección documenta por qué se migró a un namespace **Basic** con tres hubs y una responsabilidad nueva del publisher (*fan-out*), y por qué esa migración es una decisión de arquitectura y no solo un cambio de configuración.

**2.2.1 La restricción técnica que fuerza el diseño.** Azure Event Hubs ofrece *consumer groups* como el mecanismo nativo para que varios consumidores lean el mismo hub de forma independiente, cada uno con su propio cursor/offset, sin pisarse entre sí (documentación de Microsoft Learn sobre *Event Hubs features* y *quotas and limits*). La diferencia relevante entre tiers:

| Capacidad | Basic | Standard |
|---|---|---|
| Consumer groups por Event Hub | 1 (`$Default` únicamente) | hasta 20 |
| Retención de eventos | 1 día | hasta 7 días |
| Event Hub Capture / Auto-inflate | no | sí |
| Tamaño máx. de evento | 256 KB | 1 MB |
| Costo por unidad de throughput | menor | mayor |

Con **CAL** y **GESF** como dos consumidores independientes del mismo stream de `features` -- cada uno necesita avanzar su propio offset a su propio ritmo, sin que el checkpoint de uno afecte al del otro --, la solución nativa en Standard sería trivial: un hub, dos consumer groups. En Basic esa opción no existe: los dos consumidores tendrían que compartir `$Default`, lo cual en la semántica de Event Hubs implica que ambos compiten por las mismas particiones y el mismo checkpoint, corrompiendo la lectura independiente que cada uno necesita. La restricción no es de implementación, es del tier contratado.

**2.2.2 La solución: fan-out a nivel de productor.** En vez de pagar Standard para obtener multi-consumer-group nativo, `EventHubPublisher` (`src/producer/eventhub_producer.py`) traslada esa responsabilidad al productor: publica cada evento de `features` **por duplicado**, una vez en `eventos-features-cal` y otra en `eventos-features-gesf`, dos hubs Basic físicamente separados dentro del mismo namespace. Cada consumidor lee su propio hub con su propio `$Default` sin ninguna interferencia del otro -- el mismo resultado funcional que dos consumer groups en Standard, logrado por duplicación de datos en vez de por una capacidad nativa del broker.

Esto es una instancia concreta de un patrón documentado en la literatura de arquitectura de sistemas de mensajería: cuando el canal subyacente no ofrece *publish-subscribe* nativo hacia múltiples suscriptores independientes, el productor asume la responsabilidad de replicar el mensaje a un canal privado por suscriptor (*Publish-Subscribe Channel* / *Recipient List*, Hohpe & Woolf, 2003, *"Enterprise Integration Patterns: Designing, Building, and Deploying Messaging Solutions"*). Aquí el "canal privado" es, literalmente, un Event Hub distinto por consumidor.

**2.2.3 El costo del trade-off, y por qué se acepta.** Fan-out implica duplicar ingreso y almacenamiento del stream de `features` (2× eventos publicados, 2× lo que se factura por throughput y por retención en ese stream). A cambio se obtienen dos beneficios que superan ese costo en este caso:

- **Costo total menor:** el ahorro de Basic vs. Standard por unidad de throughput compensa con margen la duplicación de un solo stream (`features`), sobre todo tratándose de un prototipo/entorno de tesis sin exigencia de alta escala. `ground_truth` -- que no se duplica -- ya viaja en el hub más barato posible.
- **Aislamiento más fuerte que el que daría Standard con consumer groups compartidos:** con hubs físicamente separados, a CAL se le asigna el rol `Event Hubs Data Receiver` **solo** sobre `eventos-features-cal`, y a GESF solo sobre `eventos-features-gesf` (§4.2 en despliegue, `README.md`). Ninguno de los dos puede leer el hub del otro ni el de `ground_truth`, ni siquiera por error de configuración de un consumer group compartido -- es el mismo principio de mínimo privilegio que ya motiva el split features/ground_truth (§2.3), aplicado ahora también entre consumidores que en principio deberían ver el mismo contenido: si las credenciales de uno se filtran, el radio de exposición no alcanza al otro (*defense in depth*).

**2.2.4 Por qué `ground_truth` queda explícitamente fuera del fan-out.** Solo tiene un consumidor (evaluación offline, §2.3), así que replicarlo no resolvería ningún problema de contención de consumer group -- solo agregaría costo de almacenamiento sin ningún beneficio de aislamiento o disponibilidad. Aplicar fan-out ahí sería el patrón sin su justificación: una decisión consciente de **no** generalizar la solución más allá de donde el problema (dos consumidores compitiendo por un mismo `$Default`) realmente existe.

**2.2.5 Semántica de entrega y por qué la falla parcial se trata como falla completa.** Event Hubs, como la mayoría de los sistemas de mensajería distribuidos, garantiza entrega *at-least-once*, no *exactly-once* -- un reintento tras una falla de red puede reenviar un lote ya recibido. La literatura de sistemas distribuidos es explícita en que esa garantía traslada la responsabilidad de idempotencia al consumidor (Kleppmann, M., 2017, *"Designing Data-Intensive Applications"*, cap. 11, sobre *effectively-once semantics* y *idempotent receivers*). `publish_batch` explota esto deliberadamente: si el envío a CAL tiene éxito pero el de GESF falla (o viceversa), igual se intentan ambos en paralelo (`asyncio.gather`), pero el lote se reporta como fallido en conjunto -- de modo que un reintento aguas arriba reenvíe el lote **completo** a los dos hubs, no solo al que falló. La consecuencia es un posible evento duplicado (mismo `event_id`) en el hub que ya había tenido éxito, lo cual es trivialmente deduplicable aguas abajo por `event_id`; la alternativa -- reintentar solo el hub fallido y arriesgarse a un desfase de lógica que termine perdiendo un evento silenciosamente en alguno de los dos -- es un modo de falla mucho más difícil de detectar después. Es el trade-off clásico "duplicado tolerable vs. pérdida silenciosa" de la mensajería confiable, resuelto aquí a favor de duplicado.

### 2.3 Por qué tres hubs, no dos (anti data leakage)

El evento interno trae `es_fraude` y `tipo_fraude_simulado` porque el generador conoce la verdad de fondo (el dato es sintético). Pero en producción real esa etiqueta **nunca existe en el instante de clasificar** — se conoce, si acaso, después (contracargo, denuncia, auditoría). Si el pipeline de entrenamiento/inferencia tuviera acceso a esa columna, no estaría *detectando* fraude, estaría *leyendo la respuesta*.

Esto es un caso concreto de lo que la literatura de *machine learning* llama **target leakage**: una variable disponible en tiempo de entrenamiento que no estaría disponible en tiempo de inferencia real, y que infla artificialmente el desempeño reportado del modelo (Kaufman, Rosset & Perlich, 2012, *"Leakage in Data Mining: Formulation, Detection, and Avoidance"*, ACM TKDD). Por eso `event_split.py` parte cada evento interno en dos mensajes, unidos solo por `event_id`:

- **`eventos-features-cal`** / **`eventos-features-gesf`**: mismo contenido en ambos -- todo el evento excepto `es_fraude`/`tipo_fraude_simulado` -- publicado por duplicado vía fan-out (por qué dos hubs y no uno: §2.2). Cada uno debería tener rol `Event Hubs Data Receiver` **solo sobre su propio hub**.
- **`eventos-ground-truth`**: `event_id`, `event_source`, `timestamp`, `es_fraude`, `tipo_fraude_simulado`. Se consume aparte, en evaluación offline, cruzando por `event_id`. Un único consumidor, no se duplica.

`schema/validator.py` valida cada mensaje contra su propio JSON Schema (`additionalProperties: false`), de modo que si `es_fraude` se colara por error en el evento de features, la validación lo rechaza antes de publicar — es una prueba negativa explícita incluida en el propio módulo (`python -m src.schema.validator`).

---

## 3. Fundamento teórico de los tres generadores

Cada generador no es una fuente arbitraria de números aleatorios: modela un **fenómeno de fraude documentado en la literatura**, eligiendo qué variables lo hacen observable.

### 3.1 `ieee_cis_sim` — fraude por dispositivo/cuenta comprometida (Account Takeover)

**Inspiración:** el dataset *IEEE-CIS Fraud Detection* (Vesta Corporation / IEEE Computational Intelligence Society, competencia pública en Kaggle, 2019), cuyo rasgo distintivo es que la señal de fraude proviene de variables de **dispositivo y contexto de sesión** (`DeviceType`, `id_*`, huellas de red) más que de la relación comercial en sí.

**Fenómeno modelado:** *Account Takeover* (ATO) — un atacante obtiene credenciales de una cuenta legítima y realiza compras desde un dispositivo/red no reconocidos por el histórico de esa cuenta.

**Cómo se traduce al código** (`src/generators/ieee_cis_generator.py`):

- `dispositivo.dispositivo_reconocido`: la probabilidad de que el dispositivo sea "reconocido" es 90% en eventos legítimos y solo 12% en fraude — **probabilística, no determinística**, igual que en el dataset real (`DeviceType` correlaciona con `isFraud`, no lo determina).
- `comportamiento.transacciones_recientes_comprador`: en el 50% de los casos de fraude se simula una ráfaga previa de intentos (patrón típico de *credential stuffing* / prueba de tarjetas robadas).
- El **monto no es la señal principal** (ver §5): se muestrea de una lognormal con solape deliberado entre clases, precisamente para que el modelo tenga que apoyarse en dispositivo/comportamiento, como en el fenómeno real que se está imitando.

**Subtipos generados:** `cuenta_robada` (dispositivo reconocido — sesión/token robado) y `dispositivo_no_reconocido` (dispositivo/red nuevos).

### 3.2 `paysim_sim` — movimiento de fondos / mula de dinero

**Inspiración:** *PaySim* (Lopez-Rojas, E. A., Elmir, A., & Axelsson, S., 2016, *"PaySim: A Financial Mobile Money Simulator for Fraud Detection"*, 28th European Modeling and Simulation Symposium), un simulador basado en agentes de dinero móvil cuyo rasgo distintivo es modelar **saldos antes/después de la transacción** (`oldbalanceOrg`, `newbalanceOrig`, etc.) para exponer patrones de flujo de fondos.

**Fenómenos modelados**, ambos documentados por el GAFI/FATF (Grupo de Acción Financiera Internacional) en sus tipologías de lavado de activos:

1. **Mula de dinero**: transferencia de monto elevado seguida de retiro (`cash_out`) casi inmediato — corresponde a la fase de *layering* del modelo clásico de tres fases del lavado (*placement → layering → integration*).
2. **Estructuración / *smurfing***: fraccionar una operación grande en varias por debajo del umbral de reporte regulatorio, para evadir la obligación de reporte. El umbral configurado por defecto (`UMBRAL_REPORTE_ESTRUCTURACION=10000`) replica el umbral real de USD 10,000 del *Currency Transaction Report* (CTR) de FinCEN bajo la *Bank Secrecy Act* de EE. UU. — una referencia regulatoria real, no un número arbitrario.

**Cómo se traduce al código** (`src/generators/paysim_generator.py`): cuando se activa el patrón de estructuración, el monto se muestrea deliberadamente en `[0.80·umbral, 0.98·umbral]` y se registran 1-3 eventos de actividad adicionales en la ventana de velocidad, simulando la ráfaga de operaciones fraccionadas.

### 3.3 `b2b_graph_sim` — documentación, red y jurisdicción fiscal

Este es el generador que aporta lo que los dos anteriores **no pueden** cubrir por diseño (ninguno de los dos datasets de origen modela relaciones comerciales persistentes ni documentos). Los patrones que implementa están descritos en la literatura de fraude ocupacional y fiscal:

- **Proveedor fantasma / *ghost vendor fraud***: pago a un proveedor de muy baja conectividad (poco o ningún historial) por un monto alto — uno de los esquemas de facturación más citados en el *Report to the Nations* de la ACFE (Association of Certified Fraud Examiners), bajo la categoría de *billing schemes*.
- **Facturación cíclica / *carousel fraud***: cadena de facturación que cierra un ciclo (A factura a B, B a C, C a A) — análogo estructural al fraude de IVA en carrusel (*Missing Trader Intra-Community fraud*, documentado por la Comisión Europea/OLAF), donde la circularidad de las facturas es precisamente la señal.
- **Colusión comprador-proveedor**: relación recíproca directa entre dos partes (cada una factura a la otra) — *round-tripping*, también catalogado por la ACFE dentro de los esquemas de colusión con terceros.
- **Sobrefacturación** y **abuso de crédito**: variantes sin patrón de red asociado, para no forzar a que *todo* el fraude documental deje huella estructural (ver §8, honestidad de la etiqueta).

---

## 4. Por qué es necesario simular con grafo (justificación teórica)

Esta es la pregunta central que motiva usar un grafo en vez de generar eventos independientes (i.i.d.).

### 4.1 Un grafo bipartito puro no puede tener ciclos

Si el conjunto de compradores y el conjunto de proveedores fueran disjuntos (como en la versión inicial de este simulador), el grafo dirigido comprador→proveedor sería **bipartito por construcción**, y un grafo bipartito dirigido en un solo sentido **no puede contener un ciclo dirigido**, sin importar cuántas aristas se agreguen — es una propiedad estructural de teoría de grafos, no una limitación de implementación. Como la facturación cíclica y la colusión son, por definición, patrones circulares, **modelarlos exige que existan entidades que participen en ambos roles** (compradoras en algunas relaciones, proveedoras en otras). Por eso el diseño introduce **empresas híbridas** (§5.1): sin esto, ese arquetipo de fraude sería imposible de representar sin importar qué tan sofisticada fuera la heurística de "detección" de ciclos.

### 4.2 Las relaciones comerciales reales no son i.i.d.

`relacion_historica.desviacion_monto_categoria` (una suerte de *z-score* del monto actual contra el histórico de esa relación específica) es una de las señales de fraude más citadas en la práctica: una factura que se dispara respecto al patrón habitual de un proveedor es más sospechosa que una factura de monto alto pero consistente con su historia. **Esta señal no existe si los eventos son independientes entre sí** — requiere un estado que persista entre eventos, es decir, un grafo con memoria.

### 4.3 Las redes B2B reales son *scale-free*, no aleatorias uniformes

La literatura de ciencia de redes (Barabási & Albert, 1999, *"Emergence of Scaling in Random Networks"*, Science) muestra que las redes económicas y sociales reales no tienen grado uniforme: unos pocos nodos ("hubs") concentran gran parte de las conexiones, siguiendo aproximadamente una distribución de ley de potencia. Muestrear la contraparte de cada transacción de forma uniforme (como hacía la primera versión de este simulador) produce un grafo con grado casi homogéneo — nada parecido a una red de proveedores real, donde unos pocos proveedores grandes concentran la mayoría del volumen y muchos proveedores pequeños tienen 1-2 relaciones. Por eso se implementó *preferential attachment* (§5.3): sesgar el muestreo de la contraparte hacia entidades ya conectadas, con un parámetro que controla cuánto.

### 4.4 Las features de grafo son, en la literatura, de las más efectivas para detección de fraude

La revisión sistemática de Pourhabibi, Ong, Kam & Boo (2020, *"Fraud Detection: A Systematic Literature Review of Graph-Based Anomaly Detection Approaches"*, Decision Support Systems) documenta que los métodos basados en grafos (detección de comunidades, centralidad, patrones de ciclos) superan consistentemente a los métodos basados solo en features tabulares independientes para fraude financiero en red — precisamente porque el fraude organizado (rings, colusión) se manifiesta como *estructura*, no como una anomalía en una sola transacción aislada. Esto es la justificación de fondo para que la tesis argumente que un sistema de detección debe consumir features de grafo: si el generador de datos no produce esa estructura de verdad, no hay forma de validar esa hipótesis con este dataset.

---

## 5. Diseño técnico del grafo (`src/graph/b2b_graph_state.py`)

### 5.1 Entidades híbridas

En el *bootstrap*, un subconjunto configurable (`NUM_EMPRESAS_HIBRIDAS`, default 24) de los primeros ids de ambos pools se renombra a un id compartido `HIB_XXXX`, de modo que la misma entidad aparece en `self.compradores` y en `self.proveedores`. Esto rompe la bipartición y hace posible, estructuralmente, que existan ciclos dirigidos reales.

### 5.2 Anillos de colusión

Sobre las entidades híbridas se fijan `NUM_FRAUD_RINGS` anillos de `RING_SIZE` miembros cada uno (`_crear_rings()`). El generador `b2b_graph_sim` enruta una fracción (`RING_ROUTING_BIAS`) del tráfico fraudulento hacia pares aleatorios *dentro* del mismo anillo (`entidad_aleatoria_de_ring()`), de modo que, con el tiempo, el grafo acumula aristas reales entre esas entidades — tanto recíprocas (ciclo de longitud 2) como cadenas más largas (ciclo de 3+). El punto de diseño es que estos anillos **no son leídos como feature** (no hay ningún `ring_id` publicado): son un mecanismo interno para que el patrón de tráfico *produzca* una estructura de grafo real, que luego se detecta honestamente con búsqueda de ciclos sobre el grafo.

### 5.3 Detección de ciclos: BFS acotado, no fuerza bruta

`cierra_ciclo(comprador_id, proveedor_id)` responde: con las aristas *ya existentes*, ¿puede el proveedor alcanzar de vuelta al comprador en como máximo `CYCLE_DETECTION_MAX_HOPS` saltos? Se implementa con `networkx.single_source_shortest_path_length(grafo, proveedor_id, cutoff=max_hops)` — un BFS acotado en profundidad, no una enumeración de todos los ciclos simples del grafo (`nx.simple_cycles`), que sería computacionalmente inviable en un grafo que crece de forma continua y sin cota superior de tamaño. La dirección de búsqueda (desde el proveedor) hace que el resultado sea correcto sin importar si la arista de la transacción actual ya fue insertada o no, porque esa arista va en sentido comprador→proveedor y la búsqueda recorre en sentido saliente desde el proveedor — no puede "hacer trampa" usándola a sí misma.

La longitud del ciclo devuelta se usa para diferenciar semánticamente dos arquetipos de fraude:

| Longitud de ciclo | Interpretación | `tipo_fraude_simulado` |
|---|---|---|
| 2 (arista recíproca directa) | A factura a B y B factura a A | `colusion_comprador_proveedor` |
| 3 o más | Cadena de facturación circular | `facturacion_ciclica` |

### 5.4 Preferential attachment

`_weighted_choice()` pondera cada candidato por `(grado_actual + 1) ^ PREFERENTIAL_ATTACHMENT_ALPHA`. Con `alpha = 0` el muestreo es uniforme; con `alpha = 1` es exactamente proporcional al grado (el modelo clásico de *preferential attachment* de Barabási-Albert). El valor por defecto (0.85) produce una red con hubs marcados pero sin degenerar en que un único proveedor concentre todo el tráfico.

### 5.5 El problema de la degeneración temporal y el pool de proveedores marginales

Durante la validación empírica de este diseño (ver §9) se detectó un efecto no trivial: con *preferential attachment* activo, **todos** los proveedores terminan acumulando grado > 1 después de cierto volumen de eventos — incluso el proveedor "menos conectado" del grafo, porque el mínimo global también sube con el tiempo. Esto hacía que la condición de `proveedor_fantasma` (`grado_proveedor ≤ 1`) se volviera progresivamente imposible de cumplir, y el arquetipo desaparecía del dataset en corridas largas — literalmente el mismo problema de degeneración que se había señalado como debilidad en la versión anterior del generador, pero ahora agravado por el propio mecanismo que se agregó para dar más realismo (preferential attachment).

**Solución implementada:** un pool fijo de `NUM_PROVEEDORES_MARGINALES` proveedores que quedan **excluidos a propósito del muestreo normal** (`random_proveedor()` los filtra). Solo reciben tráfico cuando el generador de fraude los enruta deliberadamente (`proveedor_fantasma_candidato()`, activado con probabilidad `GHOST_SUPPLIER_BIAS`). Esto no es una artimaña para "forzar la etiqueta": modela honestamente un fenómeno real — un proveedor fantasma, por definición, **no participa del comercio legítimo**; su único tráfico es el fraudulento que lo usa como fachada. Mantenerlo fuera del muestreo normal es coherente con esa definición, no una forma de hacerlo trivialmente detectable (la condición sigue siendo probabilística: se pondera hacia el de menor grado el 70% de las veces, no siempre el mismo id).

### 5.6 Velocidad de transacciones (`registrar_actividad`)

Se mantiene, en memoria del proceso (no persistido), un historial de timestamps recientes por comprador, podado a una ventana móvil (`VELOCITY_WINDOW_MINUTES`). Esto es intencional: en sistemas reales de detección de fraude, la feature de velocidad normalmente vive en una caché rápida con TTL (Redis y similares), no en el almacén durable — se resetea al reiniciar el proceso, igual que aquí.

### 5.7 Churn de entidades

`maybe_grow_entities()`, invocado una vez por lote desde `main.py`, agrega con probabilidad `ENTITY_CHURN_RATE` un comprador y/o un proveedor nuevo (hasta los topes `MAX_COMPRADORES`/`MAX_PROVEEDORES`). Sin esto, la población de entidades sería estática durante toda la vida del proceso, lo cual no es realista: en cualquier red B2B real entran y salen empresas continuamente.

---

## 6. Distribuciones estadísticas de montos: por qué lognormal y por qué con solape

### 6.1 Por qué lognormal

Los montos de transacciones económicas reales son característicamente asimétricos a la derecha (muchas transacciones pequeñas, pocas muy grandes) — un patrón bien documentado por Limpert, Stahel & Abbt (2001, *"Log-normal Distributions Across the Sciences: Keys and Clues"*, BioScience) como típico de procesos multiplicativos, entre ellos los económicos. Usar una distribución uniforme (como en la versión inicial de este generador) no solo es estadísticamente irreal, sino que además produce colas artificialmente truncadas.

`sample_monto()` implementa `random.lognormvariate(log(mediana), sigma)`, con `sigma` (`MONTO_SIGMA_LOG`) y el multiplicador de mediana en fraude (`MONTO_FRAUDE_MULTIPLICADOR`) configurables.

### 6.2 Por qué el solape es una decisión deliberada, no un descuido

La primera versión de este simulador usaba rangos uniformes **disjuntos** para fraude/no-fraude (p. ej. `[50, 3000]` vs. `[500, 15000]`). El problema: cualquier modelo, incluso el más simple (un único umbral de decisión), resolvía la clasificación casi perfectamente sin usar ninguna otra variable — ni de grafo, ni de dispositivo, ni de comportamiento. Esto es exactamente lo opuesto a lo que un dataset de validación debería producir: si el propósito de la tesis es argumentar que las features de grafo aportan valor, el dataset no puede estar diseñado de forma que el monto por sí solo ya resuelva el problema.

Con la lognormal solapada, el monto **sigue siendo señal** (la mediana de fraude es entre 1.8× y algo más alta que la legítima, según el generador — ver evidencia empírica en §9), pero no basta: un clasificador tiene que apoyarse en el resto de las variables para separar bien las clases, igual que en un escenario de detección real, donde el fraude sofisticado imita el comportamiento legítimo precisamente para evadir reglas simples de umbral.

---

## 7. Taxonomía completa de fraude simulado

`tipo_fraude_simulado` tiene 9 valores posibles + `null` (no-fraude), repartidos así:

| Fuente | `tipo_fraude_simulado` | Condición de generación | Base teórica |
|---|---|---|---|
| `ieee_cis_sim` | `cuenta_robada` | fraude + dispositivo "reconocido" | ATO con sesión/token robado |
| `ieee_cis_sim` | `dispositivo_no_reconocido` | fraude + dispositivo/red nuevos | ATO clásico (IEEE-CIS) |
| `paysim_sim` | `mula_de_dinero` | fraude, sin patrón de estructuración | *layering* (tipologías GAFI/FATF) |
| `paysim_sim` | `estructuracion` | fraude + monto justo debajo del umbral de reporte | *smurfing*, umbral CTR/FinCEN |
| `b2b_graph_sim` | `proveedor_fantasma` | fraude + proveedor de baja conectividad + monto alto | *ghost vendor* (ACFE) |
| `b2b_graph_sim` | `colusion_comprador_proveedor` | fraude + ciclo real de longitud 2 | *round-tripping* (ACFE) |
| `b2b_graph_sim` | `facturacion_ciclica` | fraude + ciclo real de longitud ≥3 | *carousel fraud* / MTIC |
| `b2b_graph_sim` | `sobrefacturacion` | fraude, resto | *billing schemes* sin huella de red |
| `b2b_graph_sim` | `abuso_credito` | fraude, resto | uso indebido de línea de crédito |

### Ejemplo representativo por caso (evento interno, antes del split)

```jsonc
// ieee_cis_sim — dispositivo_no_reconocido
{
  "event_source": "ieee_cis_sim", "event_type": "compra",
  "monto": 1180.42, "es_fraude": true, "tipo_fraude_simulado": "dispositivo_no_reconocido",
  "dispositivo": { "dispositivo_reconocido": false, "red_conexion": "vpn_desconocida" },
  "comportamiento": { "transacciones_recientes_comprador": 4 }
}

// paysim_sim — estructuracion
{
  "event_source": "paysim_sim", "event_type": "transferencia",
  "monto": 9412.30, "es_fraude": true, "tipo_fraude_simulado": "estructuracion"
}

// b2b_graph_sim — facturacion_ciclica
{
  "event_source": "b2b_graph_sim", "event_type": "compra",
  "monto": 6840.15, "es_fraude": true, "tipo_fraude_simulado": "facturacion_ciclica",
  "grafo": { "forma_parte_de_ciclo": true, "longitud_ciclo_detectado": 3 }
}
```

### Honestidad de la etiqueta: la etiqueta no siempre coincide con la estructura

Un punto de diseño explícito: `grafo.forma_parte_de_ciclo` se calcula **siempre**, también en eventos legítimos — porque relaciones comerciales recíprocas legítimas existen en la realidad (dos empresas que se compran mutuamente insumos distintos). En la validación empírica (§9), 315 de los 20,000 eventos generados formaron parte de un ciclo real **sin ser fraude**. Esto es intencional: si "formar parte de un ciclo" implicara fraude con certeza, la feature sería un oráculo, no una señal — y ningún dataset de fraude real se comporta así.

---

## 8. Parámetros de configuración

### 8.1 Generador y montos (`GeneratorConfig`)

| Variable | Default | Justificación |
|---|---|---|
| `GENERATOR_INTERVAL_SECONDS` | 2.0 | cadencia del stream |
| `GENERATOR_BATCH_SIZE` | 10 | eventos por lote |
| `FRAUD_RATE` | 0.02 | tasa global (fallback) |
| `FRAUD_RATE_IEEE_CIS` / `_PAYSIM` / `_B2B_GRAPH` | vacío → usa global | los tres fenómenos no ocurren a la misma prevalencia en la realidad |
| `MONTO_SIGMA_LOG` | 0.65 | ancho del solape lognormal |
| `MONTO_FRAUDE_MULTIPLICADOR` | 1.8 | cuánto más alta es la mediana de fraude |
| `UMBRAL_REPORTE_ESTRUCTURACION` | 10000 | umbral CTR/FinCEN real |
| `VELOCITY_WINDOW_MINUTES` | 15 | ventana de la feature de velocidad |

### 8.2 Red / grafo (`NetworkConfig`)

| Variable | Default | Justificación |
|---|---|---|
| `PREFERENTIAL_ATTACHMENT_ALPHA` | 0.85 | realismo scale-free (Barabási-Albert) |
| `ENTITY_CHURN_RATE` | 0.01 | alta de empresas nuevas por lote |
| `MAX_COMPRADORES` / `MAX_PROVEEDORES` | 600 / 180 | tope de crecimiento |
| `NUM_EMPRESAS_HIBRIDAS` | 24 | requisito estructural para ciclos reales |
| `NUM_FRAUD_RINGS` / `RING_SIZE` | 3 / 4 | anillos de colusión persistentes |
| `RING_ROUTING_BIAS` | 0.4 | fracción de fraude enrutado a anillos |
| `NUM_PROVEEDORES_MARGINALES` | 8 | pool de "proveedores fantasma" |
| `GHOST_SUPPLIER_BIAS` | 0.3 | fracción de fraude enrutado a proveedores marginales |
| `CYCLE_DETECTION_MAX_HOPS` | 5 | profundidad de búsqueda BFS |

---

## 9. Validación empírica

Se generaron **20,000 eventos sintéticos** en un entorno de prueba controlado (grafo inicializado desde cero, mezcla uniforme de las tres fuentes), validando cada evento interno y cada mitad post-split contra su JSON Schema.

**Resultado:** `0 errores de validación de schema en 20,000 eventos.`

Distribución de fraude por fuente obtenida:

| Fuente | Eventos | Fraude |
|---|---|---|
| `ieee_cis_sim` | 6,667 | 146 |
| `paysim_sim` | 6,667 | 129 |
| `b2b_graph_sim` | 6,666 | 156 |

Distribución de `tipo_fraude_simulado` (los 9 subtipos aparecieron, confirmando que ninguno quedó estructuralmente inalcanzable):

```
dispositivo_no_reconocido: 128    colusion_comprador_proveedor: 36
mula_de_dinero:            104    estructuracion:                25
sobrefacturacion:           53    facturacion_ciclica:           21
abuso_credito:               38    cuenta_robada:                 18
proveedor_fantasma:           8
```

Ciclos reales detectados sobre el grafo (`grafo.forma_parte_de_ciclo = true`): 372 en total, de los cuales 315 correspondieron a eventos **no fraudulentos** (relaciones recíprocas legítimas) y 57 a eventos fraudulentos (`colusion_comprador_proveedor` + `facturacion_ciclica`) — evidencia de que la señal no es determinística respecto a la etiqueta (§7).

Solape de medianas de monto por fuente (mediana legítima vs. mediana fraude):

| Fuente | Mediana legítima | Mediana fraude |
|---|---|---|
| `ieee_cis_sim` | 650.7 | 1211.9 |
| `paysim_sim` | 895.4 | 1545.8 |
| `b2b_graph_sim` | 2818.4 | 4803.0 |

La mediana de fraude es más alta en los tres casos (el monto sigue siendo informativo), pero las distribuciones se solapan ampliamente (no son rangos disjuntos), consistente con el objetivo de §6.2.

Adicionalmente se corrió el servicio completo (`python -m src.main`, `DRY_RUN=true`) durante varios ciclos de lote, confirmando que el flujo generación → validación interna → split → validación features/ground_truth → publicación funciona de punta a punta sin descartes, y que el estado del grafo se persiste correctamente en `.local-state/graph-state.json` (formato versión 3: incluye compradores, proveedores, híbridas, proveedores marginales, anillos y aristas).

### Bug real encontrado y corregido durante la validación

Al introducir entidades híbridas (§5.1), el muestreo independiente de comprador y proveedor podía, por azar, elegir la **misma** entidad híbrida para ambos roles en el mismo evento — una autotransacción sin sentido económico que además el detector de ciclos interpretaba como "ciclo de longitud 1" (rechazado por el schema, que exige `longitud_ciclo_detectado ≥ 2`). Se corrigió en la raíz: `random_proveedor()` acepta un parámetro `excluir` y los tres generadores lo usan al elegir la contraparte, más una guarda defensiva en `cierra_ciclo()` que descarta explícitamente el caso `comprador_id == proveedor_id`. Este hallazgo (y su corrección) es evidencia de que el diseño fue verificado empíricamente, no solo especificado en el papel.

---

## 10. Limitaciones conocidas y trabajo futuro

Documentadas explícitamente, porque son relevantes para cualquier evaluación posterior del dataset:

1. **`moneda` fija en `USD`** para `ieee_cis_sim` y `paysim_sim` (solo `b2b_graph_sim` diversifica moneda según `geo.pais_comprador`). Simplificación de alcance, no una limitación estructural.
2. **`contexto_temporal` se calcula sobre UTC**, sin modelar huso horario real por país — declarado explícitamente en el docstring de `contexto_temporal()`.
3. **La velocidad de transacciones no se persiste** entre reinicios del proceso (vive en memoria, con ventana móvil) — documentado como decisión intencional (§5.6), análoga a una caché de velocidad real con TTL.
4. **Sin ruido en la etiqueta**: `es_fraude` es una verdad de fondo perfectamente limpia, porque el dato es sintético. Es una fortaleza para evaluación offline (no hay ambigüedad en el ground truth), pero significa que el dataset no modela la incertidumbre/retraso de las etiquetas de fraude en el mundo real (contracargos que tardan semanas, fraude nunca detectado).
5. **Los anillos de colusión son fijos** (no rotan ni se "queman" y se reemplazan por otros nuevos) — una extensión natural sería hacer que un anillo detectado exitosamente unas cuantas veces sea retirado y sustituido por uno nuevo, simulando que los defraudadores cambian de vehículo una vez identificados.
6. **La tasa de fraude por subtipo dentro de cada fuente no es controlable individualmente** (solo hay una tasa por fuente, no por los 2 o 5 subtipos que la componen); para generar datasets de entrenamiento con más ejemplos de un subtipo raro específico (p. ej. `proveedor_fantasma`) hay que sobremuestrear aguas abajo del generador.

---

## 11. Referencias

- Barabási, A.-L., & Albert, R. (1999). *Emergence of Scaling in Random Networks*. Science, 286(5439), 509–512.
- Kaufman, S., Rosset, S., & Perlich, C. (2012). *Leakage in Data Mining: Formulation, Detection, and Avoidance*. ACM Transactions on Knowledge Discovery from Data (TKDD).
- Limpert, E., Stahel, W. A., & Abbt, M. (2001). *Log-normal Distributions Across the Sciences: Keys and Clues*. BioScience, 51(5), 341–352.
- Lopez-Rojas, E. A., Elmir, A., & Axelsson, S. (2016). *PaySim: A Financial Mobile Money Simulator for Fraud Detection*. 28th European Modeling and Simulation Symposium (EMSS).
- Pourhabibi, T., Ong, K. L., Kam, B. H., & Boo, Y. L. (2020). *Fraud Detection: A Systematic Literature Review of Graph-Based Anomaly Detection Approaches*. Decision Support Systems, 133.
- Vesta Corporation / IEEE Computational Intelligence Society (2019). *IEEE-CIS Fraud Detection* (dataset, Kaggle).
- Association of Certified Fraud Examiners (ACFE). *Report to the Nations: Global Study on Occupational Fraud and Abuse* (ediciones anuales) — tipologías de *billing schemes*, colusión con terceros.
- Financial Action Task Force (FATF/GAFI). *Money Laundering Typologies* (reportes anuales) — modelo de tres fases *placement–layering–integration*.
- Comisión Europea / OLAF — documentación sobre *Missing Trader Intra-Community* (MTIC) / *carousel fraud* en IVA.
- Financial Crimes Enforcement Network (FinCEN), *Bank Secrecy Act* — umbral de USD 10,000 para *Currency Transaction Report* (CTR).
- Hohpe, G., & Woolf, B. (2003). *Enterprise Integration Patterns: Designing, Building, and Deploying Messaging Solutions*. Addison-Wesley — patrones *Publish-Subscribe Channel* / *Recipient List*, base del fan-out de §2.2.
- Kleppmann, M. (2017). *Designing Data-Intensive Applications*. O'Reilly Media — cap. 11, semántica *at-least-once* e idempotencia del consumidor, base de §2.2.5.
- Microsoft — *Azure Event Hubs: quotas and limits* / *Compare tiers (Basic, Standard, Premium, Dedicated)*. Documentación de Microsoft Learn — límites de consumer groups, retención y tamaño de mensaje por tier citados en §2.2.1.

---

## 12. Mapa de archivos relevantes

```
src/
├── config.py                        # todos los parámetros documentados en §8
├── main.py                          # loop: churn -> genera -> valida -> split -> publica (fan-out features + ground_truth)
├── schema/
│   ├── internal_event_schema.json   # contrato completo (9 tipos de fraude, campos nuevos)
│   ├── features_event_schema.json   # espejo sin es_fraude/tipo_fraude_simulado
│   ├── ground_truth_schema.json     # solo etiqueta + event_id
│   ├── event_split.py               # anti-leakage (§2.3)
│   └── validator.py                 # valida contra los tres schemas, incluye test negativo
├── generators/
│   ├── common.py                    # sample_monto, contexto_temporal, should_be_fraud por fuente
│   ├── ieee_cis_generator.py        # §3.1
│   ├── paysim_generator.py          # §3.2
│   └── b2b_graph_generator.py       # §3.3
├── graph/
│   └── b2b_graph_state.py           # §5 completo
└── producer/
    └── eventhub_producer.py         # ConsolePublisher (DRY_RUN) / EventHubPublisher (Azure, fan-out CAL+GESF, §2.2)
```
