"""Routers del API.

`salud` está montado en la raíz porque las pruebas de vida y preparación no se versionan:
un orquestador que las consulta no debe tener que saber en qué versión va el contrato.
`saludo` también está en la raíz: es un ejemplo de ruta, no parte del contrato de
negocio. `predicciones` sí va bajo `PREFIJO_API` (`/api/v1` por defecto), porque su
contrato es el que cambia cuando cambia el modelo.
"""
