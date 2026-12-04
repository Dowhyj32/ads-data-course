## Clase 3
# MLOps, Feature Engineering y experimentacion

Produccion y evidencia

En la clase anterior nos dedicamos a la calibracion y entrenamiento offline
Hoy vamos a ver como hacerlo online/en produccion, experimentar con trafico real

Paper: Sculley et al. NIPS 2015: Hidden Technical Debt in ML Systems

Deploy in production
Monitor & maintain system

Monitoring(infraestructura y serving; datos y modelos): tasa de predicciones correctas
datos faltantes en features
latencia del servidor
sever load 
fraction of non/null outputs
fraction os missing input values

Data drift: cambios de distribucion en la data. Un chequeo es ver que no cambien.
primero fijo la feature
para chequear, se hace reentrenamiento siempre manteniendo las features

Experimentacion: mandar trafico real

Feature engineering: hacer features nuevas

batch feature (mas normal xq es mas barato)
streaming feature 

Se puede calcular CTR batch (de manera offline)
CTR(D-1) = clicks / impresiones dia anterior
condiciones: 
1
2
3

del diario al serving

temporalidad y consistencia


Backfill: reconstruir historia (vamos a ver como se hace)
Coverage: en cuantas impresiones esta la feature?

Versionado y owner

Herramientes (BigQuery, AWS, Cloud)
Contruimos particiones diarias en las tablas xq los comportamientos pueden cambiar bastante (pueden aparecer en varias dias pero no 2 veces o mas en el mismo dia)
Para usar menos espacio, puedo filtrar por si estuvo activo el usuario o no

Airflow: herramienta que orquestra workflows, ejecuta y monitorea pipelines de datos

Check
Compute
Check
Post

