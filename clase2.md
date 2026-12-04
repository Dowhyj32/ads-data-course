# Clase 2 — Retrieval y modelos de ranking

> Unidad I · *Etapas del ad: retrieval, pCTR y conversion models*
> Diapositivas: `ML en Ads · UBA · Clase 2.pptx` · Notebook de la práctica: [02_train_pctr_taobao.ipynb](notebooks/02_train_pctr_taobao.ipynb)

**Hoy vamos a construir un modelo.**
- **Clase pasada:** observamos los datos y calculamos el CTR.
- **Clase de hoy:** entrenamos y evaluamos un predictor de la probabilidad de click, **pCTR = P(click | usuario, ad, contexto)**.

---

## 1. Etapas de selección y ranking

Un ad pasa por varias etapas antes de mostrarse. A la izquierda hay **muchos candidatos y modelos simples**; a la derecha, **pocos candidatos y modelos más complejos por candidato**.

```
RETRIEVAL      →   LIGHT RANKER    →   HEAVY RANKER        →   AUCTION
candidatos         scoring rápido      pCTR / pCVR             selección final
elegibles                              (según objetivo)        + delivery
```

| Etapa | Qué hace |
|---|---|
| **Retrieval** | Reduce el universo de ads a los candidatos elegibles. |
| **Light ranker** | Hace un scoring rápido para filtrar más. |
| **Heavy ranker** | Calcula pCTR o pCVR, según el objetivo de la campaña. **Con esto vamos a trabajar.** |
| **Auction** | Hace la selección final y el delivery: decide qué se muestra. |

*Es un esquema conceptual: cada plataforma lo implementa distinto.*

---

## 2. Del CTR observado al pCTR

| CTR observado | pCTR modelado |
|---|---|
| 500 clicks / 10.000 impresiones = 5% | P(click \| usuario, ad, contexto) |
| Una tasa sobre datos pasados | Una probabilidad para cada impresión nueva |

**Trabajo inicial.** Preguntas que hay que responder para armar un pipeline de datos + entrenamiento + evaluación de pCTR:
- **Features:** ¿qué datos usar?
- **Transformaciones:** ¿qué hacer con categóricas, nulos y outliers?
- **Desbalance:** ¿qué implica tener pocos clicks?
- **Modelos:** ¿qué algoritmos usar?
- **Evaluación:** ¿cómo comparar probabilidades?
- **Train/test split:** ¿cómo evitar leakage?

---

## 3. Problemas de clasificación

La etiqueta es **Y ∈ {0, 1}**. Estimamos **P(Y=1 | X)** y, si hace falta, aplicamos un umbral.

En la industria se usan estas tres familias, según el problema:

| Familia | Ejemplos | Idea principal |
|---|---|---|
| Modelos lineales | Regresión logística | Combinación lineal + sigmoide |
| Modelos de árboles | Decision Tree, LightGBM | Reglas e interacciones no lineales |
| Redes neuronales | MLP, DeepFM | Transformaciones no lineales de features |

### Logloss: la función de pérdida

$$\ell(y, \hat p) = -\big[\, y \log(\hat p) + (1-y)\log(1-\hat p) \,\big]$$

- **Si Y = 1 (click):** ℓ = −log(p̂), penaliza una p̂ **baja**.
- **Si Y = 0 (no click):** ℓ = −log(1 − p̂), penaliza una p̂ **alta**.
- También se llama **binary cross-entropy**. Es la función de pérdida de la regresión logística, pero sirve para los tres tipos de modelos: lineales, de árboles y redes neuronales.

### Threshold: de probabilidad a clase

El modelo predice una probabilidad para cada caso. Para convertirla en una clase elegimos un **umbral (threshold) t**:

- ŷ = 1 si p̂ ≥ t
- ŷ = 0 en caso contrario

Con el **modelo fijo**, podemos **cambiar t sin volver a entrenar**. Dónde poner el umbral es una decisión de modelado.

![Sigmoide y threshold](img/clase2/diapo07_sigmoide_threshold.png)
*Diapositiva 7. La sigmoide convierte el score z = β₀ + βᵀx (eje X) en una probabilidad entre 0 y 1. El threshold (acá 0,5) decide a partir de qué probabilidad se predice "click".*

---

## 4. Métricas: ¿cómo evaluamos el modelo?

### Clasificación desbalanceada
- Si solo el 5% hace click, predecir siempre "no click" da **95% de accuracy**.
- **Pero no sirve**: el recall para clicks es 0. Necesitamos métricas para la **clase positiva**.
- Es análogo al diagnóstico de cáncer: la accuracy puede ser engañosa.

### Matriz de confusión

La clase positiva es el **click**. Con el threshold convertimos el pCTR en una clase predicha, y de ahí salen las métricas.

|  | **Predice click** | **Predice no click** |
|---|---|---|
| **Click real** | **TP**: click detectado | **FN**: click omitido |
| **No-click real** | **FP**: falso click | **TN**: no-click correcto |

### Métricas de clasificación

| Métrica | Fórmula | Pregunta que responde |
|---|---|---|
| **Accuracy** | (TP + TN) / N | Proporción total de aciertos. Intuitiva, pero engañosa con desbalance. |
| **Precision** | TP / (TP + FP) | De los clicks **predichos**, ¿cuántos fueron reales? |
| **Recall** | TP / (TP + FN) | De los clicks **reales**, ¿cuántos detectamos? |
| **F1** | Media armónica de precision y recall | Resume las dos en un número y muestra qué tan equilibrado está el modelo. Más cerca de 1 es mejor. |
| **ROC-AUC** | Área bajo la curva ROC | ¿Ordena los clicks por encima de los no-clicks? No necesita fijar threshold. |
| **PR-AUC** | Área bajo la curva precision–recall | Informativa con clases desbalanceadas. |

Precision, recall y F1 dependen del threshold. ROC-AUC, PR-AUC y logloss no.

### Curva ROC y AUC
- **ROC** (*Receiver Operating Characteristic*): grafica la **tasa de falsos positivos (FPR)** en el eje x contra la **tasa de verdaderos positivos (TPR = recall)** en el eje y.
- **Un modelo da una curva**, y cada punto de la curva es un threshold diferente.
- **Al bajar el threshold** suben TPR y FPR: nos movemos hacia arriba y a la derecha.
- **AUC** (*Area Under the Curve*): queremos el área bajo la curva. **AUC = 0,5 es aleatorio**, y cuanto más cerca de 1, mejor.
- **El AUC mide ordenamiento, no calibración.**

![Curva ROC](img/clase2/diapo11_curva_roc.png)
*Diapositiva 11. Cuanto más se acerca la curva a la esquina superior izquierda (clasificador perfecto), mejor. La diagonal roja es un clasificador aleatorio (AUC = 0,5).*

---

## 5. Modelos de pCTR

| Modelo | Para qué sirve |
|---|---|
| **Regresión logística** | Baseline probabilístico: simple, rápido e interpretable. |
| **GBDT / LightGBM** | Captura no linealidades e interacciones en datos tabulares. |

*También existen redes neuronales para pCTR (por ejemplo Wide & Deep y DLRM, que están en la bibliografía).*

---

## 6. Decisiones de modelado

### Split temporal: train, validación y test
Separamos **por días**, no al azar:

| Conjunto | Días | Para qué |
|---|---|---|
| **Train** | 6–10 de mayo | Ajustar los parámetros del modelo. |
| **Validación** | 11–12 de mayo | Elegir hiperparámetros (por ejemplo, la regularización) y el threshold. |
| **Test** | 13 de mayo | Evaluación final, **sin reajustar** nada. |

### Evitar leakage
- **Solo usar features conocidas antes de mostrar el ad.**
- Ejemplos de leakage: usar `clk` o `nonclk` como feature, o un CTR por ad calculado con los 8 días (incluye el futuro y el propio label).
- En este dataset los perfiles de usuario son *snapshots*, así que no está verificado que esos datos estuvieran disponibles antes de cada impresión.

### Ventana de entrenamiento
queremos que el modelo no este sesgado por los dias (seasonality) por eso se usan ventanas grandes (60 dias)

### ¿Qué features elegimos?
que features elegimos? las necesitamos para el momento online donde debemos calcular instantaneo

las plataformas pueden ver las cosas con las que interactua el usuario dentro de ella (publicaciones)

con los embbedings vamos a representar los contenidos/data de los posts

---

## 7. Preparación de los datos

Valores faltantes
Clipping (valores defazados: los eliminamos o reescalamos??)

> *Complemento (diapositiva 14 y notebook):*
> | Paso | Qué se hace |
> |---|---|
> | **Valores faltantes** | Usar una categoría "missing" o un indicador de ausencia. Un faltante no siempre significa cero. |
> | **Clipping** | Los precios atípicos muy altos pueden dominar el ajuste. En el notebook no se eliminan filas: los valores se recortan al percentil 99,5 de train (9.140). El límite se aprende solo con train. |
> | **log1p(precio)** | Reduce la asimetría (la cola larga de precios). |

**Todas las transformaciones se ajustan solo con train** y después se aplican igual a validación y test.

### Codificación de features
- **One-hot encoding:** cada categoría se convierte en indicadores 0/1. Por ejemplo: hora=08 → [1,0,0], hora=09 → [0,1,0].
- **Categorías nuevas o infrecuentes:** agrupar las raras y tolerar valores no vistos en train.
- **ColumnTransformer** (scikit-learn): aplica one-hot a las categóricas y StandardScaler a las numéricas.

---

## 8. Entrenamiento

| Técnica | Qué hace |
|---|---|
| **Regresión logística** | Modelo lineal en *log-odds*; la sigmoide da el pCTR. |
| **LightGBM** | Boosting de árboles; aprende no linealidades e interacciones. |
| **Regularización L2** | Penaliza coeficientes grandes para **evitar overfitting**. En scikit-learn, **menor C → mayor regularización**. |
| **Early stopping** | Detiene el boosting cuando deja de mejorar en validación. |

la regresion logistica agrega regularizacion
lo usamos para evitar overfitting

con validacion elegimos el threshold (usando regularizacion)

---

## 9. Evaluación offline de pCTR

- **Calidad probabilística:** logloss y calibración. ¿Un pCTR de 10% se cumple en grupos comparables?
- **Datos y validación:** split temporal, leakage, features disponibles al servir y análisis por segmentos.
- **El AUC evalúa el ranking; la logloss y la calibración evalúan la probabilidad predicha.**
- Queremos **logloss baja** y **AUC lo más cerca de 1** posible (0,5 = aleatorio).

### ROC-AUC y PR-AUC
- **ROC-AUC:** ¿qué tan bien ordenamos los clicks por encima de los no-clicks?
- **PR-AUC:** resume la curva precision–recall. Es especialmente útil con clases muy desbalanceadas. En el notebook se usa **Average Precision (AP)**. Su piso no es 0,5, sino la proporción de clicks (~0,05).

### Diagnóstico del modelo
- **Calibración:** si predecimos un pCTR de 5%, ¿vemos ~5 clicks cada 100 impresiones?
- **Análisis por segmentos:** por placement, perfil faltante y ads nuevos en test. **El promedio oculta errores.**
- Se compara pCTR vs. CTR y la logloss por grupo. También se usa el **Brier score** (error cuadrático medio de la probabilidad).

---

## 10. Resultados del notebook 2

Muestra del 5% de las impresiones (semilla 42). CTR de test: 5,00%.

### Resultados en test

| Modelo | ROC-AUC | PR-AUC (AP) | Logloss |
|---|---:|---:|---:|
| Constante (siempre predice el CTR de train) | 0,500 | 0,0500 | 0,19850 |
| Regresión logística | 0,548 | 0,0585 | **0,19785** |
| LightGBM (elegido en validación) | 0,547 | 0,0586 | 0,19787 |

las diferencias entre las metricas son pequenas pero representan un cambio
importa tambien la cantidad de positivos

- *Complemento (notebook):* LightGBM reduce la logloss un 0,32% respecto al baseline.
- LightGBM se eligió por tener la menor logloss **en validación**. En test la logística sale apenas mejor, pero **no se cambia la elección mirando test**.

### Elegir el threshold en validación

![Curvas PR en validación](img/clase2/01_curvas_pr_validacion.png)
*Curvas precision–recall en validación. El modelo constante es un solo punto (predecir todo como click), sobre la línea de prevalencia (~5%). Los modelos entrenados quedan apenas por encima de esa línea: la mejora es real, pero chica.*

![Threshold vs métricas](img/clase2/02_threshold_f1_validacion.png)
*Al subir el threshold, el modelo predice menos clicks: **el recall cae y la precision tiende a subir**. La línea punteada es el threshold que maximiza F1 en validación (≈ 0,055). Con ese umbral, en test LightGBM detecta el 41% de los clicks con una precision de 5,9%. Fijate que **el threshold óptimo está cerca del CTR (~5%), no en 0,5**: a 0,5 los tres modelos tienen 95% de accuracy y recall cero.*

> *Complemento (notebook):* maximizar F1 no es lo mismo que optimizar el negocio.

### Evaluación final en test

![ROC y PR en test](img/clase2/03_roc_pr_test.png)
*En test, las curvas ROC de la logística y de LightGBM quedan apenas por encima de la diagonal aleatoria (AUC ≈ 0,55). Con estas pocas features la señal es débil: es un punto de partida para buscar mejores features.*

### Calibración

![Calibración](img/clase2/04_calibracion.png)
*Izquierda: los puntos por debajo de la diagonal indican que el modelo **sobreestima** (predice más clicks de los que hay). En promedio, el pCTR es ~5,22% contra un CTR real de 5,00%. Derecha: el modelo constante es una sola barra, mientras que los modelos entrenados reparten sus predicciones entre ~2% y ~11%.*

### Segmentos

![CTR vs pCTR por placement](img/clase2/05_segmentos.png)
*CTR real vs. pCTR de LightGBM por placement. El modelo sobreestima más en el placement `430548_1007` (5,13% predicho vs. 4,80% real).*

El error más grande aparece con los **ads nuevos** (que no estaban en train): el modelo predice ~5,18%, pero el CTR real es 3,83%. Es el **cold start problem** de la clase 1, y el promedio general lo esconde.

---

## 11. Modelos de conversiones (pCVR)

| | pCTR | pCVR |
|---|---|---|
| Probabilidad | P(click \| x) | P(conversión \| click, x) |
| Qué predice | Clicks por impresión | Conversiones después del click |
| Dificultad | Eventos poco frecuentes (~5%) | **Eventos todavía más escasos** y **feedback retardado** (la conversión puede llegar días después) |

- Ejemplos de conversiones: registrarse en la página, agregar al carrito, comprar.
- Es un problema **muy complicado**.
- El dataset de Taobao tiene clicks pero no labels de conversión, así que pCVR queda como tema conceptual.

---

## 12. De offline a online

| Offline | Online |
|---|---|
| Logloss, AUC y calibración sobre **datos históricos** | Impacto al servir el modelo: clicks, experiencia de usuario, latencia y sesgos |

- **Mejorar offline no garantiza mejorar online.**
se hace entrenamiento OFFLINE y ONLINE

Simpre voy a tratar de amntener la misma logica online y offline

---

## Papers sugeridos (para chusmear)

**Frecuencia de reentrenamiento y frescura del modelo**
- He et al. (2014). *Practical Lessons from Predicting Clicks on Ads at Facebook.* ADKDD: frescura de datos, *negative downsampling* y calibración.
- McMahan et al. (2013). *Ad Click Prediction: a View from the Trenches.* KDD: entrenamiento continuo con FTRL, calibración y memoria. **[6] en la bibliografía del programa.**
- Wang et al. (2020). *A Practical Incremental Method to Train Deep CTR Models*: fine-tuning de modelos de CTR a medida que llegan datos nuevos.
- Liu et al. (2022). *Monolith: Real Time Recommendation System With Collisionless Embedding Table*: actualizaciones en tiempo real de embeddings.
- Ash & Adams (2020). *On Warm-Starting Neural Network Training.* NeurIPS: arrancar desde un modelo previo puede empeorar la generalización.

**Ventana de entrenamiento y entrenamiento multi-época**
- Ardalani et al. (2022). *Understanding Scaling Laws for Recommendation Models*: calidad vs. volumen de datos, tamaño del modelo y cómputo.
- Zhang et al. (2022). *Towards Understanding the Overfitting Phenomenon of Deep Click-Through Rate Prediction Models.* CIKM: el "fenómeno de una época" en modelos de CTR profundos.

**Bloques de arquitectura**
- Zhou et al. (2018). *Deep Interest Network for Click-Through Rate Prediction.* KDD: atención sobre el historial del usuario.
- Chang et al. (2023). *PEPNet: Parameter and Embedding Personalized Network.* KDD: gating personalizado de embeddings.
- He et al. (2016). *Identity Mappings in Deep Residual Networks.* ECCV: conexiones residuales.
- Dal Pozzolo et al. (2015). *Calibrating Probability with Undersampling for Unbalanced Classification.* IEEE SSCI: cómo corregir la calibración después de submuestrear negativos.

---

## Próxima clase
PROXIMA CLASE: MODELADO ONLINE
