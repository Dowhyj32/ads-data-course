##Clase 2
Retrieval y modelos de ranking

Hoy vamos a construir un modelo

Retrieval: candidatos elegibles
Light ranker: Scoring rapido
Heavy ranke: pCTR/pCVR (segun objetivo) CON ESTO VAMOS A TRABAJAR
Auction: Selccion final + delivery (decide que es lo que se meustra)

Clase pasada: observamos datos y obtener CTR
Clase hoy: calcular la probabildad pCTR P(click | usuario, ad, contexto)

Problemas de clasificacion
(En la industria se usan estos 3 modelos de acuerdo al problema)
|Modelos lineales|regresion logistica|Combinacion lineal + sigmoide|
|Modelos de arboles|Decision Tree|LightGBM|Regalas e interacciones no lineales|
|Redes neuronales|MLP, DeepFM|Transformaciones no lineales de features|

Logloss(y, p) funcion de perdida de la regresion logistica
Si Y=1 (CLICK) penaliza p baja (l=log(p))
Si Y=0 (NO CLICK) penaliza p alta (l=-log(1-p))
(Binary cross-entropy)

El modelo predice para cada caso
Sobre la proba fija podemos decidir donde poner el umbral (problema de modelado)
threshold -> podemos cambiarlo sin volver a entrenar (modelo fijo)

Que metricas vamos a usar?
matriz de confusion
clase positiva: click, threshold paranvertir pcTR en clase predicha. De aqui deducimos las metricas que evaluan a nuestro modelo

Accuracy (intuitiva)

mas usadas:
Precision (de los predichos cuantos fueron reales?).  (TP / (TP + FP))
Recall (de los reales, cuantos detectamos?)           (TP / (TP + FN))
F1: nos permite comparar las ultimas 2 a la vez. evalua el modelo y nos dice que tan equilibrado esta. mientras mas cercano a 1 mejor

ROC (r over curve) y AUC (area under curve)
Vamos a querer ver el area bajo la curva
ROC CURVA: false positiva rate vs true positive rate

se hace entrenamiento OFFLINE y ONLINE

Modelos pCTR
Regresion logistica: baseline probabilistcio: simple, rapido e interpetrable
GBDT/LIGHTGBM: no linealides e interacciones en datos tabulares

Simpre voy a tratar de amntener la misma logica online y offline

Como modelamos?
Separando en dias para TRAIN - VAL - TEST
TRAIN: ajustamos lo parametros
VAL: eleccion hiperparametros y threshold
TEST: evalvuacion final sin reajustar

EVITAR LEAKAGE
Solo usar features conocidas


Como preparamos los datos?
Valores faltantes
Clipping (valores defazados: los eliminamos o reescalamos??)

Codificacion de features

queremos que el modelo no este sesgado por los dias (seasonality) por eso se usan ventanas grandes (60 dias)

que features elegimos? las necesitamos para el momento online donde debemos calcular instantaneo

las plataformas pueden ver las cosas con las que interactua el usuario dentro de ella (publicaciones)

con los embbedings vamos a representar los contenidos/data de los posts

la regresion logistica agrega regularizacion
lo usamos para evitar overfitting

queremos logloss bajo; auc lo mas cercano a 1
AUC en 0,5 es aleaotorio

con validacion elegimos el threshold (usando regularizacion)

las diferencias entre las metricas son pequenas pero representan un cambio
importa tambien la cantidad de positivos

modelos de conversiones (problema muy complicado)
pCTR vs pCVR

conversiones: registrarte en la pagina; agregar al carrito; comprar

PROXIMA CLASE: MODELADO ONLINE
chusmear papers sugeridos