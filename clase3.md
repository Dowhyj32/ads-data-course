# Clase 3 — MLOps, Feature Engineering y experimentación

> Unidad II · *ML Ops cycle, Feature Engineering y Experimentación*
> Diapositivas: `ML en Ads · UBA · Clase 3.pptx`

**Temas de hoy: producción y evidencia**
- **Bloque I · Producción:** ciclo de ML, MLOps, features, backfill y serving online.
- **Bloque II · Evidencia:** experimentos offline y online, launch, guardrails y rollback.
- Un único caso práctico conecta los dos bloques: **el CTR reciente de cada ad como nueva feature**.

| Clase 2 | Clase 3 |
|---|---|
| Entrenamos un modelo pCTR y medimos logloss, AUC y calibración **offline**. | Queremos **servir** ese modelo en producción, agregar features y demostrar que mejora el producto **experimentando con tráfico real**. |

**Pregunta guía:** ¿qué tiene que pasar entre una mejora en un modelo y un *launch*?

---

# Bloque I · Producción

## 1. Infraestructura de ML en producción

**Paper:** Sculley et al. (2015). *Hidden Technical Debt in Machine Learning Systems.* NeurIPS. Es la referencia [10] de la bibliografía del programa.

![Deuda técnica en sistemas de ML](img/clase3/01_deuda_tecnica_ml.png)
*Figura del paper de Sculley et al. El código de ML (el recuadro naranja) es una parte mínima del sistema. Alrededor hay configuración, recolección y verificación de datos, extracción de features, gestión de recursos, infraestructura de serving y monitoreo.*

### Sistemas que se usan
- **Cloud:** Google Cloud / AWS
- **Kubernetes** y **Docker** (contenedores)
- **GPUs**

**Puntos a tener en cuenta:** ¿qué pasa si se cae un *pod*? ¿Cuántas GPUs se necesitan? ¿Cuánto cuestan?

![Ciclo de un proyecto de ML](img/clase3/02_ciclo_proyecto_ml.png)
*Ciclo de un proyecto de ML (curso "Machine Learning in Production" de DeepLearning.AI): scoping → datos → modelado → deployment. Hoy nos enfocamos en las dos últimas etapas: **deploy in production** y **monitor & maintain system**. Las flechas de arriba indican que siempre se puede volver a una etapa anterior.*

---

## 2. Ciclo de vida de un modelo de ML

| # | Etapa | Qué incluye |
|---|---|---|
| 01 | **Datos** | Eventos y logs |
| 02 | **Features** | Backfill y serving |
| 03 | **Training** | Modelos y validación |
| 04 | **Deployment** | Release y rollback |
| 05 | **Monitoring** | Drift, latencia, KPIs |
| 06 | **Iteración** | Feedback y reentrenamiento |

### Deployment
Hacer que un modelo esté disponible para **inferencia online en producción**. Pasos a tener en cuenta:
- Disponibilidad de recursos (¿clusters con GPU?).
- **No interrumpir los modelos anteriores:** se pone disponible el nuevo sin bajar el viejo.
- Subir el tráfico real **gradualmente**.
- **Rollback** (volver al modelo anterior) si hace falta.

### Monitoring
Trackear en tiempo real posibles problemas con los modelos, la data o los servicios. Se divide en dos categorías:

| Infraestructura y serving | Datos y modelos |
|---|---|
| Uso de CPU/GPU, memoria, **latencia del servidor**, **server load**, errores | **Data drift**, distribución del target, calibración, tasa de predicciones correctas, métricas por segmento |

Otras métricas típicas:
- **Fraction of non-null outputs:** proporción de predicciones que no salen vacías.
- **Fraction of missing input values:** proporción de features que llegan faltantes.

![Métricas de monitoreo en el tiempo](img/clase3/03_metricas_monitoreo.png)
*Ejemplos de métricas de monitoreo en el tiempo: server load, fracción de outputs no nulos y fracción de inputs faltantes. En el tercer gráfico los valores faltantes suben de ~35% a ~60%: es el tipo de cambio que debería disparar una alerta.*

**Herramientas:** Grafana (también Prometheus, Google Cloud Monitoring, o Arize AI, que es específica para ML).

![Dashboard de Grafana](img/clase3/04_dashboard_grafana.png)
*Dashboard de Grafana de un modelo en producción: requests por segundo del lado del servidor, success rate y candidatos evaluados.*

### Data drift
Data drift: cambios de distribucion en la data. Un chequeo es ver que no cambien.
primero fijo la feature
para chequear, se hace reentrenamiento siempre manteniendo las features

![El deployment también es iterativo](img/clase3/05_deployment_iterativo.png)
*"Así como el modelado es iterativo, también lo es el deployment": deployment/monitoreo → tráfico → análisis de performance. Elegir qué métricas monitorear también es un proceso iterativo.*

---

## 3. Caso práctico · Una nueva feature

**Feature engineering:** crear features nuevas para el modelo.

> **Situación:** tenemos un modelo pCTR y queremos sumarle **el CTR de cada ad durante el día anterior (D−1)**.
> **Preguntas:** ¿qué eventos y entidades necesitamos? ¿Qué podría fallar?

### Entidades del ecosistema
- **creative** (media y título del ad)
- **ad** → **campaign** → **advertiser**
- **post**
- **user**
- **context**

### Las features dependen de su entidad
- **Cardinalidad:** cuántos valores distintos hay. Hay muchos más usuarios que advertisers.
- **Features estáticas o dinámicas:** la categoría del ad no cambia; su CTR reciente sí.
- **Disponibilidad en distintos momentos:** qué se sabe al momento de servir.
- **Privacidad.**

### Batch vs. streaming
| Batch | Streaming |
|---|---|
| Se calcula cada cierto tiempo (por ejemplo, una vez por día). | Se actualiza continuamente. |
| **Más simple y económico, por eso es lo más común.** | Más fresco, pero complejo y costoso de operar. |
| Se actualiza con menos frecuencia, así que el valor puede quedar desactualizado (*staleness*). | |

En los dos casos hay que considerar joins, caché, cardinalidad, latencia y presupuesto de cómputo en cada request.

### Definir el CTR batch de un ad
El CTR del día anterior se puede calcular en batch, de manera offline:

**CTR(D−1) = clicks / impresiones del ad durante el día anterior**, calculado con un batch diario.

**Condiciones:**
1. **El batch tiene que estar disponible al momento de servir.**
2. **Si el ad no tuvo impresiones**, se usa un valor por defecto (*fallback*).
3. **Los eventos tardíos no se incluyen:** lo que llega después de que corrió el batch no cuenta.

*Repaso de la clase 2: una feature solo puede usar información que estaba disponible al momento de servir.*

### Del batch diario al serving

```
D−1 · EVENTOS          →   BATCH DIARIO          →   D · SERVING
00:00 → 23:59              al comenzar el día D      09:00 · 14:00 · 20:00
clicks e impresiones       agrega el CTR por ad      usa el CTR(D−1) disponible
```

- **CTR del día anterior ≠ CTR de las últimas 24 horas.** A las 9:00, a las 14:00 y a las 20:00 se usa el mismo valor: el del día D−1 completo, no una ventana móvil de 24 h.
- Offline hay que reproducir **el último batch disponible al momento de cada predicción**.

### Temporalidad y consistencia de features
- **Event time vs. processing time:** cuándo ocurrió un evento y cuándo llegó al sistema.
- **Point-in-time correctness:** entrenar con los datos que estaban disponibles en cada momento histórico.
- **Train/serving consistency:** mantener la misma definición y disponibilidad offline y online.

### Backfill, coverage y versionado
- **Backfill:** reconstruir la historia de la feature, es decir, calcularla para los días pasados y poder entrenar con ella.
- **Coverage:** ¿en cuántas impresiones está disponible la feature?
- **Versionado y owner:**
  - qué se versiona: la definición, la ventana y el schema de la feature
  - quién la produce, la valida, la sirve y la mantiene

Train y serving tienen que compartir la misma semántica y respetar el punto temporal de cada ejemplo.

### Del evento al feature serving

```
EVENTOS           →   AGREGACIÓN   →   FEATURE STORE      →   RANKER
impresiones           batch            CTR del día            lookup + pCTR
+ clicks              por día          anterior
```

- **Training:** usa el backfill histórico.
- **Serving:** usa el último batch.
- Hay que cuidar la **coherencia** entre los dos y la **latencia**.

---

## 4. Herramientas

### BigQuery (Google Cloud)
Es un *data warehouse*: permite guardar y consultar volúmenes enormes de datos con SQL. Para qué se usa:
- Guardar los eventos crudos (impresiones, clicks, …).
- Obtener features con agregaciones y joins.
- Generar datasets históricos.

Contruimos particiones diarias en las tablas xq los comportamientos pueden cambiar bastante (pueden aparecer en varias dias pero no 2 veces o mas en el mismo dia)
Para usar menos espacio, puedo filtrar por si estuvo activo el usuario o no

![Tabla particionada por día](img/clase3/06_particiones_diarias.png)
*Para construir el CTR(D−1) del 1/12 se consulta solo la partición del 30/11.*

### Airflow
Herramienta que **orquesta workflows**: programa, ejecuta y monitorea pipelines de datos. Los pipelines se definen como un **DAG** (*Directed Acyclic Graph*), un grafo de tareas con dependencias entre ellas.

Ejemplo de DAG para la feature CTR(D−1):
1. **Check:** la tabla de eventos del día D−1 está disponible.
2. **Compute:** agregar impresiones y clicks por ad.
3. **Check:** validar los resultados y el coverage.
4. **Post:** publicar la nueva partición de la tabla.

![DAG de Airflow](img/clase3/07_dag_airflow.png)
*Un DAG: cada tarea arranca cuando terminan las tareas de las que depende, y no hay ciclos.*

---

## 5. Caso práctico · ¿Y si la feature llega tarde?

> **Situación:** el lookup del CTR(D−1) demora **200 ms**, pero el *budget* de serving es de **50 ms** (ejemplo ficticio).
> **Preguntas:** ¿usamos caché o un valor default? ¿Omitimos la feature? ¿Qué monitoreamos?

Una feature puede mejorar el modelo y aun así no servir si no llega a tiempo: el ranking tiene que responder en milisegundos.

---

# Bloque II · Evidencia

*Tus notas terminan en Airflow. Esta parte está armada con las diapositivas.*

## 6. Onboarding de una nueva feature

| Paso | Qué incluye |
|---|---|
| **1 · Prerrequisitos** | Fuente de datos, owner, permisos, calidad y SLA (nivel de servicio comprometido) |
| **2 · Offline** | Backfill, entrenamiento, validación y segmentos |
| **3 · Experimento** | A/B test, asignación, métricas y guardrails |
| **4 · Launch** | Rollout, alertas, monitoreo y rollback |

## 7. Experimentación offline

> **Caso:** la logloss baseline es **0,198**, y con CTR(D−1) baja a **0,194**.
> ¿Alcanza para lanzar? ¿Hay leakage? ¿Hay mejora en los segmentos?

- **Comparación offline:** mismo split temporal, baseline vs. baseline + CTR(D−1), comparando logloss, AUC y calibración.
- **Preguntas críticas:** ¿hay leakage o coverage baja? ¿La mejora aparece en los segmentos? ¿Sube la latencia?
- **Una mejora predictiva offline no equivale, por sí sola, a un impacto causal en el producto.**

### De un mejor modelo a un mejor producto

```
1 · MODELO                 →   2 · RANKING / AUCTION        →   3 · PRODUCTO
mejor logloss, AUC             ¿cambian los ads                 ¿mejora el CTR
y calibración                  que seleccionamos?               y otras métricas?
```

Mejorar una etapa no garantiza mejorar la siguiente. Por eso se necesitan **experimentos online**: mandar tráfico real.

## 8. Experimento online: A/B testing

Con **asignación aleatoria estable** (cada usuario queda siempre en el mismo grupo):

| Control | Tratamiento |
|---|---|
| Modelo pCTR actual, sin la nueva feature | El mismo sistema + el CTR del día anterior |

Se miden **métricas de negocio + guardrails**. Hay que prestar atención a los presupuestos compartidos y a la interferencia entre grupos (los dos grupos compiten por el mismo presupuesto del anunciante).

### Cómo se organiza en la industria
- Un **equipo central** coordina los experimentos, y los **equipos especializados** proponen variaciones.
- Las variaciones se testean online; si hay un ganador, se hace el **launch**.
- **Ejemplo:** 10 modelos, cada uno en su propia *lane* con el 10% del tráfico.
- **Tiempos:** 1 semana de experimento con tráfico real, más algunos días para el deployment del modelo nuevo si hay launch.
- Se miran muchas métricas, y **solo importan las estadísticamente significativas (p-value < 0,05)**.

### Métricas observadas
| Métrica | Dirección buscada |
|---|---|
| **CTR** (click-through rate) | ⬆️ |
| **Long clicks:** clicks en los que el usuario se quedó más tiempo | ⬆️ |
| **CPC** (cost per click) | ⬇️ |
| **Conversion rate** (modelos de conversiones) | ⬆️ |
| **CPA** (cost per acquisition) | ⬇️ |

![Resultados de un A/B test](img/clase3/08_resultados_ab_test.png)
*Resultados de un experimento con un control y 5 tratamientos de ~119 millones de unidades cada uno. Cada celda muestra el cambio relativo respecto al control, su **intervalo de confianza** entre corchetes y el **p-value**. Verde significa mejora significativa. El "Sample Ratio p" de arriba chequea que los grupos hayan quedado del tamaño esperado. **LCTR** es el CTR de long clicks (2+ o 20+ segundos).*

## 9. Criterios de launch

> **Caso:** CTR **+2%**, pero la latencia p95 sube **+20 ms** y un guardrail empeora (ejemplo ficticio).
> ¿Qué métrica importa? ¿Qué riesgos aceptamos? ¿Lanzamos?

| Evidencia para el launch | Operación segura |
|---|---|
| Tamaño del efecto e incertidumbre, relevancia para el negocio, guardrails y segmentos | Rollout gradual, alertas, monitoreo, ownership y un plan explícito de rollback |

- La decisión sale del **balance entre beneficios, riesgos y restricciones**.
- Mejorar el pCTR offline no garantiza un impacto causal positivo en el producto.
- Y un impacto causal positivo **no implica que el cambio justifique su costo**.

## 10. Privacidad y ownership

| Privacidad del usuario | Gobernanza de features |
|---|---|
| Permisos y configuración del usuario; minimización, retención y restricciones de señales | Owner, documentación, linaje (de dónde viene cada dato) y acceso autorizado; qué hacer ante cambios |

**Una feature puede ser técnicamente útil y aun así no ser apropiada para recolectar o servir.**

## 11. Caso práctico · ¿Lanzar, iterar o revertir?

> **Rollout al 10%:** el CTR mejora, pero un **12% de los requests no recibe la nueva feature**.
> ¿Escalamos al 100%? ¿Pausamos o hacemos rollback? ¿Qué investigamos?

Es un problema de **coverage**, que se mide en el paso "Check" del DAG y se monitorea en producción.

---

## Cierre: del notebook al impacto real

Preguntas que guían las decisiones:
1. ¿La feature es correcta?
2. ¿Se puede servir a escala?
3. ¿Demostramos impacto real?

**Lógica iterativa:** nuevas señales → nuevos experimentos → nuevos modelos → repetir.

**Bibliografía de la clase** (cursos de Andrew Ng, DeepLearning.AI):
- *Machine Learning Specialization*: clasificación, entrenamiento, funciones de pérdida y evaluación. [1] en el programa.
- *Machine Learning in Production*: MLOps, ciclo de vida de los datos, deployment, monitoreo y confiabilidad. [2] en el programa.

## Próxima clase
**Relevancia contextual, representaciones semánticas y embeddings.**
