"""Funciones auxiliares para las secciones 4.a y 4.b del TP integrador de pCTR."""

import numpy as np
import pandas as pd


def resumen_entidad(filas, feature, claves):
    """Cada entidad tiene un unico valor de la feature dentro del periodo?

    filas: impresiones de un periodo (train o valid).
    feature: nombre de la columna a analizar.
    claves: columnas que identifican a la entidad, por ejemplo ["user"].
    """
    con_valor = filas.dropna(subset=[feature])
    valores_distintos = con_valor.groupby(claves, observed=True)[feature].nunique()
    return {
        "entidades": len(valores_distintos),
        "% con valor constante": (valores_distintos == 1).mean(),
        "max. valores distintos": valores_distintos.max(),
    }


def valores_por_entidad(filas, feature, claves):
    """Un valor por entidad: cada entidad cuenta una vez aunque tenga miles de impresiones."""
    return filas.dropna(subset=[feature]).groupby(claves, observed=True)[feature].first()


def tabla_ctr(filas, grupos):
    """Impresiones, clicks y CTR para cada grupo (los denominadores quedan a la vista).

    grupos: una columna (Series) con el grupo de cada impresion.
    """
    tabla = filas.groupby(grupos, observed=False, dropna=False)["click"].agg(
        impresiones="size", clicks="sum")
    tabla["CTR"] = tabla["clicks"] / tabla["impresiones"]
    return tabla


def cortes_en_grupos(filas_train, feature):
    """Cortes que dividen train en 10 grupos con la misma cantidad de impresiones.

    Los extremos pasan a -inf e inf para que cualquier valor de otro periodo
    caiga en algun bucket. Se calculan SOLO con train.
    """
    cortes = np.unique(filas_train[feature].quantile(np.linspace(0, 1, 11)).to_numpy())
    cortes[0], cortes[-1] = -np.inf, np.inf
    return cortes


def asignar_bucket(filas, feature, cortes):
    """Asigna cada impresion a su bucket; los valores faltantes quedan en el bucket "faltante"."""
    buckets = pd.cut(filas[feature], cortes)
    return buckets.cat.add_categories("faltante").fillna("faltante").rename(feature)


def tabla_validacion(configuraciones, ajustar, evaluar, filas_valid, modelo_base):
    """Entrena y evalua cada configuracion; devuelve una tabla con metricas y diferencias contra el baseline.

    configuraciones: diccionario {nombre: lista de features agregadas}. La primera debe ser el baseline.
    ajustar: funcion que entrena un modelo con una lista de features (fit_logistic).
    evaluar: funcion que calcula las metricas (evaluate).
    filas_valid: impresiones de validacion (las mismas para todas las configuraciones).
    modelo_base: modelo ya entrenado con las features originales (original_model).
    """
    resultados = {}
    for nombre, features in configuraciones.items():
        modelo = ajustar(features) if features else modelo_base
        metricas = evaluar(modelo, filas_valid, features)
        resultados[nombre] = {"features agregadas": ", ".join(features) or "(ninguna)", **metricas}

    tabla = pd.DataFrame.from_dict(resultados, orient="index")
    base = tabla.iloc[0]  # la primera configuracion es el baseline
    tabla["Δ Log loss"] = tabla["Log loss"] - base["Log loss"]
    tabla["Δ ROC-AUC"] = tabla["ROC-AUC"] - base["ROC-AUC"]
    tabla["Δ AP"] = tabla["Average precision"] - base["Average precision"]
    return tabla
