"""Esquemas de entrada y salida del API.

Tres grupos: los de operación (salud, preparación, versión), los del endpoint de
ejemplo `/saludar` y los de predicción.

El esquema de entrada de la predicción **no se escribe a mano**: se genera con
`pydantic.create_model` a partir de la tabla de `app.columnas`, porque tres de las 79
columnas del dataset empiezan por dígito (`1stFlrSF`, `2ndFlrSF`, `3SsnPorch`) y no son
identificadores válidos de Python. Generarlo también evita 79 declaraciones repetidas en
las que la única información es el nombre y el tipo.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, create_model, field_serializer, field_validator
from pydantic.fields import FieldInfo

from app.columnas import COLUMNA_ID, COLUMNAS_CRUDAS


def _iso_8601_utc(valor: datetime) -> str:
    """Normaliza una estampa de tiempo para el JSON de salida.

    Se emite en UTC, con sufijo `Z` y resolución de segundos: los microsegundos no
    aportan nada en una respuesta HTTP y el `+00:00` que sale por omisión es más ruidoso
    de leer. Lo usan todos los esquemas que llevan estampa, para que el API no tenga dos
    formatos de fecha distintos.

    Args:
        valor: La estampa, con o sin zona declarada. Sin zona se asume UTC.

    Returns:
        La estampa en ISO 8601, p. ej. `2026-11-26T20:14:05Z`.
    """
    if valor.tzinfo is None:
        valor = valor.replace(tzinfo=UTC)
    return valor.astimezone(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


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


class PeticionSaludo(BaseModel):
    """Cuerpo de `POST /saludar`.

    El campo se llama `nombre` en el código y `name` en el JSON: la convención del repo
    es código en español y contrato HTTP en inglés. El alias lo mantiene en un solo
    lugar en vez de repartir la traducción por la ruta.
    """

    model_config = ConfigDict(extra="forbid")

    nombre: str = Field(
        alias="name",
        min_length=1,
        max_length=100,
        description="Nombre de la persona a saludar",
        examples=["Danny"],
    )

    @field_validator("nombre")
    @classmethod
    def _sin_espacios_sobrantes(cls, valor: str) -> str:
        """Recorta los espacios y rechaza un nombre que solo los contenía.

        Args:
            valor: El nombre tal como llegó en el cuerpo.

        Returns:
            El nombre sin espacios al inicio ni al final.

        Raises:
            ValueError: Si al recortarlo no queda nada.
        """
        recortado = valor.strip()
        if not recortado:
            raise ValueError("el nombre no puede estar vacío")
        return recortado


class RespuestaSaludo(BaseModel):
    """Respuesta de `POST /saludar`: el saludo y cuándo se atendió."""

    mensaje: str = Field(
        description="Saludo construido con el nombre recibido",
        examples=["Hola Danny, un saludo"],
    )
    estampa_de_tiempo: datetime = Field(
        description="Momento en que se atendió la petición, en UTC (ISO 8601)",
        examples=["2026-11-26T20:14:05Z"],
    )

    @field_serializer("estampa_de_tiempo")
    def _serializar_estampa(self, valor: datetime) -> str:
        """Emite la estampa en ISO 8601 UTC. Ver `_iso_8601_utc`."""
        return _iso_8601_utc(valor)


def _campos_de_la_fila_cruda() -> dict[str, tuple[Any, FieldInfo]]:
    """Traduce la tabla de `app.columnas` a definiciones de campo de Pydantic.

    Las 79 columnas de la vivienda quedan **obligatorias pero anulables**: la clave
    tiene que venir en el JSON, y su valor puede ser `null`. Es el contrato que
    corresponde al dataset real, donde columnas como `Alley`, `PoolQC` o `FireplaceQu`
    están vacías en la mayoría de las filas sin que eso sea un error: el pipeline las
    imputa. Exigir la clave obliga a mandar la fila completa; permitir el nulo no obliga
    a inventar un valor.

    `Id` es la excepción: es opcional porque identifica la petición, no la vivienda.

    Returns:
        El mapa de nombre de campo a `(tipo, FieldInfo)` que espera `create_model`.
    """
    campos: dict[str, tuple[Any, FieldInfo]] = {
        COLUMNA_ID: (
            int | None,
            Field(
                default=None,
                description=(
                    "Identificador de la fila en el dataset. Opcional; el modelo no lo "
                    "usa y se devuelve tal cual para casar la petición con su respuesta."
                ),
                examples=[1461],
            ),
        )
    }
    for columna in COLUMNAS_CRUDAS:
        tipo: Any = float | None if columna.numerica else str | None
        campos[columna.nombre] = (tipo, Field(description=columna.descripcion))
    return campos


#: Cuerpo de `POST /predict_one_row`: una fila cruda del dataset de Ames.
PeticionPrediccion = create_model(
    "PeticionPrediccion",
    __doc__=(
        "Una fila cruda del dataset de Ames, con las 79 columnas de la vivienda.\n\n"
        "Se exige la fila completa aunque el modelo use solo 30 columnas: el filtrado "
        "es trabajo del pipeline (`validar_entrada`), no del contrato del API, de modo "
        "que promover un champion ajustado con otras features no cambie este esquema. "
        "Cada clave debe venir en el JSON; su valor puede ser `null` cuando el dato no "
        "existe, y el pipeline lo imputa."
    ),
    # `extra="forbid"`: una clave mal escrita es un 422 explícito en vez de una columna
    # que el pipeline no encuentra y un error mucho más adentro.
    __config__=ConfigDict(extra="forbid"),
    **_campos_de_la_fila_cruda(),
)


class RespuestaPrediccion(BaseModel):
    """Respuesta de `POST /predict_one_row`: el precio estimado y su trazabilidad."""

    uuid: UUID = Field(
        description=(
            "Identificador único de esta predicción, generado por el servicio. Sirve "
            "para referirse a este resultado en el log y en una auditoría posterior."
        ),
        examples=["3f2b9c1e-5d47-4a8e-9b0f-7c6d2e1a4b58"],
    )
    Id: int | None = Field(
        default=None,
        description="El `Id` que mandó el cliente, o nulo si no mandó ninguno.",
        examples=[1461],
    )
    SalePrice: float = Field(
        description=(
            "Precio de venta estimado, en dólares, redondeado a centavos. Lleva el "
            "nombre de la variable objetivo del dataset. Conviene leerlo junto al error "
            "esperado del modelo, unos 20 042 USD de RMSE: no es una cifra exacta."
        ),
        examples=[117930.89],
    )
    timestamp: datetime = Field(
        description="Momento en que se solicitó la predicción, en UTC (ISO 8601).",
        examples=["2026-11-26T20:08:34Z"],
    )

    @field_serializer("timestamp")
    def _serializar_timestamp(self, valor: datetime) -> str:
        """Emite la estampa en ISO 8601 UTC. Ver `_iso_8601_utc`."""
        return _iso_8601_utc(valor)
