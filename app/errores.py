"""Errores del servicio y su traducción a códigos HTTP.

El mapeo no se inventa aquí: las excepciones de `house_pricing.modeling.predict` ya
fueron diseñadas para esto.

| Excepción            | HTTP | Significado                                      |
|----------------------|------|--------------------------------------------------|
| `EntradaInvalida`    | 422  | El cliente mandó algo que no cumple el contrato  |
| `SalidaIncoherente`  | 500  | El modelo produjo algo implausible               |
| `ModeloNoDisponible` | 503  | No se pudo obtener el modelo; reintentar después |

A eso se suman dos errores propios del servicio: `RegistroNoAlcanzable`, cuando MLflow
no responde, y `BibliotecaNoDisponible`, cuando el paquete `house_pricing` no está
instalado. Los dos son 503: el proceso está vivo pero no puede atender predicciones.

La importación de `house_pricing` se hace de forma tolerante: si el paquete no está
instalado, el servicio todavía arranca y responde `/health`, y `/ready` lo reporta como
no listo. Es la diferencia entre un contenedor que falla con un diagnóstico claro y uno
que muere en el arranque sin decir por qué.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.esquemas import RespuestaError

registro = logging.getLogger(__name__)


class ErrorDeServicio(Exception):
    """Error propio del API, ya traducido a HTTP."""

    def __init__(self, codigo: str, mensaje: str, http: int, detalle: str | None = None) -> None:
        super().__init__(mensaje)
        self.codigo = codigo
        self.mensaje = mensaje
        self.http = http
        self.detalle = detalle


class RegistroNoAlcanzable(ErrorDeServicio):
    """No se pudo consultar el Model Registry de MLflow."""

    def __init__(self, detalle: str | None = None) -> None:
        super().__init__(
            codigo="registro_no_alcanzable",
            mensaje="No se pudo consultar el registro de modelos",
            http=503,
            detalle=detalle,
        )


class BibliotecaNoDisponible(ErrorDeServicio):
    """El paquete `house_pricing` no está instalado en este entorno.

    Sin él no hay validación de entrada ni control de calidad de la salida, y el
    servicio no debe predecir: reimplementar esa lógica aquí es justo lo que el diseño
    evita. Los endpoints de operación siguen respondiendo.
    """

    def __init__(self, detalle: str | None = None) -> None:
        super().__init__(
            codigo="biblioteca_no_disponible",
            mensaje="El paquete house_pricing no está instalado en el servicio",
            http=503,
            detalle=detalle,
        )


def _respuesta(codigo: str, mensaje: str, http: int, detalle: str | None) -> JSONResponse:
    """Construye la respuesta de error con la forma única del API."""
    cuerpo = RespuestaError(codigo=codigo, mensaje=mensaje, detalle=detalle)
    return JSONResponse(status_code=http, content=cuerpo.model_dump())


def registrar_manejadores(app: FastAPI) -> None:
    """Registra los manejadores de excepción en la aplicación.

    Args:
        app: La aplicación de FastAPI sobre la que se registran.
    """

    @app.exception_handler(ErrorDeServicio)
    async def _manejar_error_de_servicio(_: Request, exc: ErrorDeServicio) -> JSONResponse:
        registro.warning("%s: %s", exc.codigo, exc.detalle or exc.mensaje)
        return _respuesta(exc.codigo, exc.mensaje, exc.http, exc.detalle)

    try:
        from house_pricing.modeling.predict import (
            EntradaInvalida,
            ModeloNoDisponible,
            SalidaIncoherente,
        )
    except ImportError as error:  # pragma: no cover - depende del entorno
        registro.warning(
            "house_pricing no está instalado (%s): los manejadores de sus excepciones "
            "no se registraron y /ready reportará el servicio como no listo",
            error,
        )
        return

    @app.exception_handler(EntradaInvalida)
    async def _manejar_entrada_invalida(_: Request, exc: Exception) -> JSONResponse:
        registro.info("entrada inválida: %s", exc)
        return _respuesta("entrada_invalida", "La entrada no cumple el contrato", 422, str(exc))

    @app.exception_handler(SalidaIncoherente)
    async def _manejar_salida_incoherente(_: Request, exc: Exception) -> JSONResponse:
        registro.error("salida incoherente: %s", exc)
        return _respuesta("salida_incoherente", "La predicción no es plausible", 500, str(exc))

    @app.exception_handler(ModeloNoDisponible)
    async def _manejar_modelo_no_disponible(_: Request, exc: Exception) -> JSONResponse:
        registro.error("modelo no disponible: %s", exc)
        return _respuesta("modelo_no_disponible", "El modelo no está disponible", 503, str(exc))
