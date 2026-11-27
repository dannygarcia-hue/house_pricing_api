"""Esquemas de entrada y salida del API.

Por ahora solo los de operación (salud, preparación, versión). Los esquemas de
predicción se agregan junto con el endpoint, derivados de
`data/processed/features_seleccionadas.yaml` del proyecto de modelado para que el
contrato del API y las columnas que el pipeline espera no puedan desincronizarse.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class MetadatosModelo(BaseModel):
    """Identidad del modelo que el servicio está sirviendo."""

    nombre: str = Field(description="Nombre del modelo en el Model Registry")
    alias: str = Field(description="Alias consultado, p. ej. champion")
    version: str = Field(description="Versión concreta a la que resuelve el alias")
    uri: str = Field(description="URI del registro, p. ej. models:/house_pricing@champion")
    cargado: bool = Field(description="Si el modelo ya está cargado en memoria")


class RespuestaSalud(BaseModel):
    """Prueba de vida. No consulta dependencias externas a propósito."""

    estado: Literal["ok"]
    servicio: str
    version: str


class RespuestaPreparacion(BaseModel):
    """Prueba de preparación: el servicio puede atender predicciones."""

    estado: Literal["listo", "no_listo"]
    registro_alcanzable: bool
    modelo: MetadatosModelo | None = None
    detalle: str | None = Field(
        default=None, description="Motivo, cuando el servicio no está listo"
    )


class RespuestaVersion(BaseModel):
    """Versión del servicio, del entorno y del modelo servido."""

    servicio: str
    version: str
    python: str
    dependencias: dict[str, str]
    modelo: MetadatosModelo | None = None


class RespuestaError(BaseModel):
    """Forma única de los errores del API, para que el cliente no adivine."""

    codigo: str = Field(description="Identificador estable del error")
    mensaje: str = Field(description="Descripción legible")
    detalle: str | None = None
