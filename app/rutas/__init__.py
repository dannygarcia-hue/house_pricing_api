"""Routers del API.

`salud` está montado en la raíz porque las pruebas de vida y preparación no se versionan:
un orquestador que las consulta no debe tener que saber en qué versión va el contrato.
El router de predicciones se montará bajo `PREFIJO_API` (`/api/v1` por defecto).
"""
