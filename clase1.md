# Clase 1 — Intro a Ads: marketplace, funnel, métricas, EDA y subastas

> Unidad I · *Conceptos básicos: Ads funnel, bidding y pacing*
> Dataset de la práctica: impresiones y clicks de Taobao (mayo 2017), notebook [01_explore_taobao_ads.ipynb](notebooks/01_explore_taobao_ads.ipynb)

**Temas de hoy**
1. Marketplace, funnel y métricas
2. Exploración de datos (EDA)
3. Bidding, ranking y pacing

---

## 1. El marketplace de Ads

### Actores
Actores (marketplace quienes traen la publicidad): Usuario Plataforma Anunciante

### Impresión
impresion: #gente usando la red (cada vez que se le mostro la publicidad a una persona)

### Objetivos de campaña y funnel
El objetivo de la campaña define en qué parte del funnel se mide el éxito:

| Parte del funnel | Objetivo | Se mide por | Comentario |
|---|---|---|---|
| **Upper funnel** | *Awareness*: que la gente te conozca | Impresiones | |
| **Medio** | *Traffic*: llevar gente a tu sitio | Clicks | |
| **Lower funnel** | *Purchases*: lograr que compren | Conversiones | Lo más difícil, pero lo que más ingreso da |

---

## 2. Eventos y métricas

Secuencia de eventos: **Impresión → Click → Conversión**

### Métricas de clicks
- **CTR** (*Click-Through Rate*) = #clicks / #impresiones
- **CPC** (*Cost Per Click*) = gasto / #clicks

### Métricas de conversión
- **CVR** (*Conversion Rate*) = #conversiones / #clicks
- **CPA** (*Cost Per Acquisition*) = gasto / #conversiones

### Del CTR observado al pCTR
- El **CTR observado** es una tasa empírica calculada sobre datos pasados.
- El **pCTR** es una probabilidad estimada por un modelo: P(click | usuario, ad, contexto).
- **Target** del modelo: si el usuario hizo click o no (variable binaria).

---

## 3. Exploración de datos (EDA) — dataset de Taobao

### Columnas clave
- **`adgroup_id`** (Ad ID): identificador del ad o grupo de ads.
- **`pid`** (*placement*): lugar dentro de la plataforma donde se muestra el ad. El formato de la publicidad se adapta según dónde va.
- **`clk` / `nonclk`**: click o no click.

### ¿Qué datos tenemos del usuario?
Hay dos formas de conocer datos del usuario:
- **Los da el usuario** (por ejemplo, al registrarse).
- **Se deducen con ML** a partir de su comportamiento.

### Data quality checks
- esta click y noclick: solo nos quedamos con una de las 2
- recordar placeholder!!

> *Complemento (notebook):* en los valores faltantes conviene mantener el "missing" como una categoría propia, porque puede tener información.

### El problema de los clicks: desbalanceo
Problema de los clicks -> DESBALANCEO (problema tipico)

> *Complemento (notebook):* solo ~5% de las impresiones tiene click. Un modelo que siempre predice "no click" acierta el 95% y es inútil; por eso no se evalúa con accuracy, sino con métricas como logloss o AUC.

### ¿Cuándo? Día y hora → estacionalidad
6. When: day and hour -> Seasonality
Por dias, por la hora del dia

> *Complemento (notebook):* la hora cambia mucho **cuántos** ads se ven (pico a la noche), pero el CTR varía poco.

![Impresiones y CTR por día](img/clase1/01_impresiones_ctr_por_dia.png)
*Por día: ~3,3 millones de impresiones diarias, estables. El CTR se mueve entre 4,9% y 5,3%.*

![Impresiones y CTR por hora](img/clase1/02_impresiones_ctr_por_hora.png)
*Por hora: las impresiones llegan al máximo entre las 21 y las 22 h (más del 7% del día cada hora) y al mínimo entre las 3 y las 4 h (~0,5%). El CTR solo va de ~4,8% a ~5,25%.*

> Ojo al leer estos gráficos: **el eje del CTR no empieza en 0** (empieza en 4,5%), así que diferencias chicas se ven grandes.

### ¿Dónde? Placement
7. Where (plaement) depende de como trabaja cada red social (dependiendo el lugar, depende el tamano del ad y por lo tanto el tamano del ctr)

> *Complemento (notebook):* por eso los modelos de ads siempre incluyen el placement o la posición.

![CTR por hora y placement](img/clase1/03_ctr_por_hora_y_placement.png)
*El dataset tiene solo dos placements (`pid`). El más chico (`430539_1007`) tiene un CTR de ~5,36% contra ~5,01% del más grande, y **la diferencia se mantiene a todas las horas**.*

### ¿Quién? Usuarios por número de impresiones
Users by number of impressions (picos a veces aparecen en multiplos de 3, que es la cantidad normal de ads que aparecen)

30 puede ser un usuario que vio 30 veces lo mismo o 30 personas distintas que vieron ese ad una vez

'Muchos que hacen y pocos que hacen mucho'

Vamos a medir por CTR y no por impresiones

![Usuarios por número de impresiones](img/clase1/04_impresiones_por_usuario.png)
*Picos en 3, 6, 9, 12, 15…: cerca de la mitad de las impresiones llegan en bloques de 3 ads mostrados al mismo usuario en el mismo segundo. El usuario típico vio 7 ads en 8 días, pero algunos vieron miles (máximo: 3.756). El 57% de los usuarios nunca hizo click.*

**¿Algunos tipos de usuario hacen más click?**

![CTR por atributo del usuario](img/clase1/05_ctr_por_atributo_usuario.png)
*La línea punteada es el CTR promedio, y `<NA>` agrupa a los usuarios sin ese dato. Cada atributo por separado mueve el CTR como mucho ~0,5 puntos: las mujeres hacen más click que los hombres (5,24% vs 4,84%), las franjas de edad extremas (1 y 6) son las que más clickean y el nivel de gasto alto es el que menos. **Son señales débiles**: los modelos de CTR ganan precisión combinando muchas señales débiles y sus interacciones, no con una sola columna.*

---

## 4. Hacia el modelo pCTR

**Queremos modelos que predigan si un usuario va a hacer click o no.**

### ¿Qué variables guardamos para el modelo?
- En el momento de la request **conocemos al usuario y el contexto, pero todavía no sabemos qué ad le vamos a mostrar**.
- Por eso se calculan probabilidades **en tiempo real** para cada ad candidato, y con ellas se rankea:

  `rank_score = pCTR × bid` → entra en la subasta

### Cold start problem
'COLD START PROBLEM'

> *Complemento (notebook):* hay ads y usuarios nuevos sin historial, de los que el modelo no sabe nada. Por ejemplo, en el día de test aparecen ads que no estaban en train.

### ¿Con qué datos me quedo y por cuánto tiempo?
Con que datos me quedo? Por cuanto tiempo? Esto ayuda/afecta al tiempo de entrenamiento

A mayor impresiones (converge el CTR), al menos 1000
A menor impresiones, mas varia el CTR y muchas veces no nos sirve

![CTR por ad vs número de impresiones](img/clase1/06_ctr_vs_impresiones_por_ad.png)
*Cada punto es un ad, y el eje x está en escala logarítmica. Con pocas impresiones el CTR solo puede tomar valores extremos (0%, 33%, 50%, 100%…). A medida que crecen las impresiones, los puntos **convergen** hacia el promedio (línea punteada, ~5%).*

> *Complemento (notebook):* una solución común es el **suavizado** (*smoothing*): antes de calcular el CTR de un ad, se le suman impresiones "virtuales" con el CTR promedio (en el notebook, 100). Los ads con pocas impresiones quedan cerca del promedio, y los que tienen muchas conservan su propio CTR.

Se usan softwares de trackeo entre quien paga el ad y la pagina donde se pone el ad

### Buckets
buckets: forma de discretizar una variable continua

![CTR por decil de precio](img/clase1/07_ctr_por_decil_precio.png)
*Ejemplo del notebook: el precio dividido en 10 buckets (deciles). Los productos más baratos reciben más clicks: ~6,2% en el decil 1 (hasta 35) contra ~4,6% en el decil 10 (más de 689).*

---

## 5. Bidding y ranking (subasta)

### Ranking score

`Ranking_score = Bid CPC × pCTR` → **ordena los ads**

- **Bid CPC**: CPC máximo que fija manualmente el anunciante.
- **pCTR**: probabilidad de click estimada por ML.

### ¿Quién gana y cuánto paga?
- **Gana el mayor score.**
- **El precio pagado lo determina la regla de la subasta**, y no es necesariamente igual al bid.
- **Second price auction ajustada por pCTR** (resultado de teoría de juegos): el ganador paga lo mínimo necesario para seguir ganando, es decir, lo que corresponde a la segunda mayor oferta.

  *Complemento:* precio por click del ganador = (bid₂ × pCTR₂) / pCTR₁
  - Ejemplo: A tiene bid 2 y pCTR 0,05 (score 0,10). B tiene bid 3 y pCTR 0,02 (score 0,06). Gana A y paga 0,06 / 0,05 = **1,20** por click, menos que su bid de 2.

---

## 6. Pacing

- **Pacing** es administrar el presupuesto del anunciante: ¿cómo distribuirlo a lo largo del día?
- Regula la **participación** en subastas y/o las **ofertas**.
- Bid manual -> bid automatico

---

## Próxima clase
¿Cómo aproximar la probabilidad de click? → **Modelos pCTR** (notebook [02_train_pctr_taobao.ipynb](notebooks/02_train_pctr_taobao.ipynb))
