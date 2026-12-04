Hoy:
 -Marketpkace, Funnel, metricas
 -Exploracion de datos
 -Bidding, Ranking, Pacing

Actores (marketplace quienes traen la publicidad): Usuario Plataforma Anunciante
Objetivos de campana

impresion: #gente usando la red (cada vez que se le mostro la publicidad a una persona)

Funnel 
upper -> awareness (impressions): que la gente te conozca
traffic (se me mide por clicks)
lower -> purchases (conversions): lograr que compren (mas dificil pero lo que mas ingreso da)

EVENTOS Y METRICAS
Impresion -> clicks -> conversion

Metricas de clicks:
CTR (clicks to rate) = #clicks / #impresiones       CLICK THROUGH RATe
CPC (gasto) = costo por click

Metricas de conversion:
CVR= conversiones / clicks
CPA= gasto / inversiones

CTR observado al pCTR (P())


target: nos importa si clickeo o no

adgroup (Ad ID): grupo de ads 
pid(placemente dentro de la plataforma): segun donde va se adapta el formato de la publicidad

que datos tenemos del usuario?

Como saben algunos de tus datos? Puedo haberlo dado el usuario, o puede deducirse con ML

Data quality checks: EDA

Problema de los clicks -> DESBALANCEO (problema tipico)

esta click y noclick: solo nos quedamos con una de las 2

recordar placeholder!!

6. When: day and hour -> Seasonality
Por dias, por la hora del dia

7. Where (plaement) depende de como trabaja cada red social (dependiendo el lugar, depende el tamano del ad y por lo tanto el tamano del ctr)

Users by number of impressions (picos a veces aparecen en multiplos de 3, que es la cantidad normal de ads que aparecen)

30 puede ser un usuario que vio 30 veces lo mismo o 30 personas distintas que vieron ese ad una vez
'Muchos que hacen y pocos que hacen mucho'

Vamos a medir por CTR y no por impresiones

QUEREMOS MODELOS QUE PREDIGAN SI UN USUARIO VA A HACER CLICK O NO
Que variables guardamos para el modelo?


Conocemos usuario, contexto pero aun no sabemos que le vamos a mostrar
Para ello vamos a calcular probabilidades in real time
rank_score = pCTR * bid (subasta)

'COLD START PROBLEM'

Con que datos me quedo? Por cuanto tiempo? Esto ayuda/afecta al tiempo de entrenamiento

A mayor impresiones (converge el CTR), al menos 1000
A menor impresiones, mas varia el CTR y muchas veces no nos sirve

Se usan softwares de trackeo entre quien paga el ad y la pagina donde se pone el ad

buckets: forma de discretizar una variable continua

Ranking_score = BID CPC * pCTR -> ORDENA LOS ADS
BIC CPC= CPC maximo manual fijado por adevertiser
pCTR= proba de click estimada por ML

GANA EL MAYOR SCORE. El precio pagado lod etermina la regla de la subasta, no es necesariamente igual al bid

Pagar la segunda mayor subasta (teorema de teoria de juegos) second price option ajustada por pCTR

pacing: administrar el presupuesto, como distribuir a lo largo del dia?
regula l aparticipacion y/o ofertas
Bid manual -> bid automatico

proxima clase: como aproximar la proba del click? Modelos pCTR