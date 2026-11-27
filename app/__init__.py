"""Servicio HTTP que expone el modelo de precios de vivienda.

El modelo no se guarda en este repositorio: se carga del Model Registry de MLflow por
alias (`champion` por defecto), de modo que promover un challenger no exige redesplegar
el servicio. La lógica de validación y de control de calidad se importa del paquete
`house_pricing`, no se reimplementa aquí.
"""

__version__ = "0.1.0"
