"""Punto de entrada del API.

Se usa una fábrica (`crear_app`) en lugar de construir la aplicación al importar el
módulo: así las pruebas pueden crear instancias con distinta configuración sin pelear
con el estado global, y `uvicorn app.main:app` sigue funcionando igual.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.configuracion import obtener_configuracion
from app.dependencias import cargar_modelo
from app.errores import RegistroNoAlcanzable, registrar_manejadores
from app.observabilidad import configurar_logging, registrar_middleware
from app.rutas import predicciones, salud, saludo

registro = logging.getLogger(__name__)

DESCRIPCION = """
Predicción de precios de vivienda en línea.

El modelo se obtiene del Model Registry de MLflow por alias, de modo que promover un
challenger a champion no requiere redesplegar este servicio.

`POST /api/v1/predict_one_row` predice el precio de una vivienda a partir de su fila
cruda completa del dataset de Ames; el pipeline se queda solo con las columnas que
necesita. Los endpoints de operación —`/health`, `/ready` y `/version`— van en la raíz y
no se versionan.
"""


@asynccontextmanager
async def ciclo_de_vida(app: FastAPI) -> AsyncIterator[None]:
    """Arranque y apagado del servicio.

    Con `CARGAR_MODELO_AL_INICIO` activado, el modelo se deserializa aquí para que el
    primer cliente no pague los segundos de carga. Un fallo al cargar **no** aborta el
    arranque: se registra y el servicio queda en pie reportándose como no listo en
    `/ready`, que es más diagnosticable que un contenedor en bucle de reinicio.

    Args:
        app: La aplicación que arranca.
    """
    config = obtener_configuracion()
    registro.info(
        "%s %s · registro=%s · modelo=%s",
        config.nombre,
        config.version,
        config.mlflow_uri,
        config.modelo_uri,
    )
    if config.cargar_modelo_al_inicio:
        try:
            cargar_modelo()
        except RegistroNoAlcanzable as error:
            registro.error("carga anticipada fallida: %s", error.detalle or error.mensaje)
    yield
    registro.info("%s detenido", config.nombre)


def crear_app() -> FastAPI:
    """Construye la aplicación de FastAPI.

    Returns:
        La aplicación con su logging, middleware, manejadores de error y rutas.
    """
    config = obtener_configuracion()
    configurar_logging(config)

    app = FastAPI(
        title="House Pricing API",
        version=config.version,
        description=DESCRIPCION,
        lifespan=ciclo_de_vida,
    )

    if config.origenes_permitidos:
        # Sin CORS por defecto: un API que se expone en línea no debería abrirse a
        # cualquier origen por omisión. Se habilita declarando ORIGENES_PERMITIDOS.
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(config.origenes_permitidos),
            allow_methods=["GET", "POST"],
            allow_headers=["*"],
        )

    registrar_middleware(app)
    registrar_manejadores(app)
    app.include_router(salud.router)
    app.include_router(saludo.router)
    app.include_router(predicciones.router, prefix=config.prefijo_api)
    return app


app = crear_app()
