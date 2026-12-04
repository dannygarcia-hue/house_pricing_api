"""Errores del servicio y su traducción a códigos HTTP.

El mapeo no se inventa aquí: las excepciones de `house_pricing.modeling.predict` ya
fueron diseñadas para esto.

| Excepción            | HTTP | Significado                                      |
|----------------------|------|--------------------------------------------------|
| `EntradaInvalida`    | 422  | El cliente mandó algo que no cumple el contrato  |
| `SalidaIncoherente`  | 500  | El modelo produjo algo implausible               |
| `ModeloNoDisponible` | 503  | No se pudo obtener el modelo; reintentar después |

A eso se suman tres errores propios del servicio: `RegistroNoAlcanzable`, cuando MLflow
no responde, y `BibliotecaNoDisponible`, cuando el paquete `house_pricing` no está
instalado —los dos son 503, porque el proceso está vivo pero no puede atender
predicciones—, y `LoteDemasiadoGrande`, que es un 422 del contrato de entrada.

**El 422 lo produce Pydantic, no `EntradaInvalida`.** El esquema del endpoint valida el
cuerpo completo antes de que el pipeline vea nada, así que en la práctica el rechazo
viene de `RequestValidationError`, y `EntradaInvalida` queda como red de seguridad para
el caso en que el pipeline pida una columna que el esquema no cubre. Por eso los dos se
traducen a la misma forma y al mismo `codigo`: el cliente no debe tener que distinguir
quién de los dos lo rechazó. Sin ese manejador, FastAPI responde con su forma por
omisión —`{"detail": [...]}` con el cuerpo entero repetido en `input`— que no es la que
el API declara en su OpenAPI.

La importación de `house_pricing` se hace de forma tolerante: si el paquete no está
instalado, el servicio todavía arranca y responde `/health`, y `/ready` lo reporta como
no listo. Es la diferencia entre un contenedor que falla con un diagnóstico claro y uno
que muere en el arranque sin decir por qué.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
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


_MAXIMO_DE_CAMPOS_EN_EL_DETALLE = 10


def _resumir_errores(errores: Sequence[Mapping[str, Any]]) -> str:
    """Resume los errores de validación de Pydantic en una línea legible.

    Deliberadamente **no** incluye la clave `input` que trae cada error de Pydantic: en
    este API es la fila completa de la vivienda, y devolverla multiplicaría el tamaño de
    la respuesta para reflejarle al cliente lo que él mismo acaba de mandar.

    Args:
        errores: Lo que devuelve `RequestValidationError.errors()`.

    Returns:
        Los campos que fallaron con su motivo, separados por `; `, recortados a
        `_MAXIMO_DE_CAMPOS_EN_EL_DETALLE` para que una petición vacía no produzca un
        detalle con las 80 columnas.
    """
    partes: list[str] = []
    for error in errores[:_MAXIMO_DE_CAMPOS_EN_EL_DETALLE]:
        ubicacion = ".".join(str(t) for t in error.get("loc", ()) if t != "body")
        partes.append(f"{ubicacion or '(cuerpo)'}: {error.get('msg', 'valor inválido')}")
    resumen = "; ".join(partes)
    omitidos = len(errores) - _MAXIMO_DE_CAMPOS_EN_EL_DETALLE
    if omitidos > 0:
        resumen += f"; y {omitidos} campo(s) más"
    return resumen


class LoteDemasiadoGrande(ErrorDeServicio):
    """El lote trae más filas de las que el servicio acepta en una petición.

    Es un 422 y no un 413 a propósito: para este API el tamaño del lote es parte del
    contrato de entrada, igual que las columnas, así que comparte código de estado con
    el resto de las violaciones del contrato. Lo que distingue el caso es el `codigo`,
    que es lo que el cliente debe mirar para enrutar.

    **No es una protección de memoria completa.** El cuerpo ya fue leído y deserializado
    cuando esta cota se comprueba, así que acota el trabajo del modelo, no el del
    servidor HTTP. Un límite real al tamaño del cuerpo va en el proxy o en la capa ASGI,
    y pertenece al pendiente de autenticación y límite de tasa (§7 del CLAUDE.md).
    """

    def __init__(self, recibidas: int, maximo: int) -> None:
        super().__init__(
            codigo="lote_demasiado_grande",
            mensaje="El lote trae más filas de las que el servicio acepta",
            http=422,
            detalle=(
                f"se recibieron {recibidas} filas y el máximo es {maximo}; "
                "partir el lote o ajustar MAXIMO_DE_FILAS en el servicio"
            ),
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

    @app.exception_handler(RequestValidationError)
    async def _manejar_cuerpo_invalido(_: Request, exc: RequestValidationError) -> JSONResponse:
        detalle = _resumir_errores(exc.errors())
        registro.info("cuerpo inválido: %s", detalle)
        return _respuesta("entrada_invalida", "La entrada no cumple el contrato", 422, detalle)

    # Lo que sigue depende de `house_pricing`. Se registra después y no antes a propósito:
    # si el paquete falta, este manejador ya quedó puesto y el 422 conserva su forma.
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
