"""Esquemas de entrada y salida del API.

Tres grupos: los de operación (salud, preparación, versión), los del endpoint de
ejemplo `/saludar` y los de predicción, que cubren tanto una fila
(`PeticionPrediccion` / `RespuestaPrediccion`) como un lote (`PeticionLote` /
`RespuestaLote`). El lote reutiliza el esquema de una fila como elemento de su lista,
así que el contrato de una vivienda está escrito una sola vez.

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


class PeticionLote(BaseModel):
    """Cuerpo de `POST /predict_multiple_rows`: varias filas crudas en una petición.

    Es un objeto con la clave `rows` y no un arreglo pelado en la raíz para que se
    puedan agregar campos después —un alias de modelo, un identificador de lote— sin
    cambiar la forma del cuerpo ni versionar el contrato otra vez.

    La validación es **todo o nada**: si una sola fila no cumple el contrato, la petición
    entera se rechaza con 422 y no se predice nada. Es coherente con
    `/predict_one_row` y evita que el API acepte a medias algo que viola su contrato; el
    detalle del error nombra el índice de cada fila que falló, de modo que el cliente
    sepa exactamente qué corregir. La tolerancia por fila es para la **salida**, donde
    el problema no es del cliente sino del modelo.
    """

    model_config = ConfigDict(extra="forbid")

    rows: list[PeticionPrediccion] = Field(  # type: ignore[valid-type]
        min_length=1,
        description=(
            "Las filas a predecir, una vivienda por elemento, cada una con las 79 "
            "columnas crudas del dataset de Ames y un `Id` opcional. El máximo de "
            "filas por petición lo fija el servicio (`MAXIMO_DE_FILAS`, 500 por "
            "omisión) y pasarse es un 422 con `codigo` `lote_demasiado_grande`."
        ),
    )


class ResultadoDeFila(BaseModel):
    """El resultado de una fila del lote: su precio, o el motivo por el que no lo tiene.

    `SalePrice` y `motivo` son mutuamente excluyentes: exactamente uno de los dos es
    nulo. Un precio nulo nunca es un cero ni un valor de relleno, para que un cliente
    descuidado no pueda sumarlo por accidente.
    """

    indice: int = Field(
        description=(
            "Posición de esta fila en el `rows` que se mandó, empezando en 0. Es la "
            "forma de volver a la fila original cuando no se mandó `Id`."
        ),
        examples=[0],
    )
    Id: int | None = Field(
        default=None,
        description="El `Id` que mandó el cliente para esta fila, o nulo si no mandó.",
        examples=[1461],
    )
    SalePrice: float | None = Field(
        default=None,
        description=(
            "Precio de venta estimado en dólares, redondeado a centavos, o **nulo** si "
            "la predicción no superó el control de calidad. En ese caso el porqué está "
            "en `motivo`."
        ),
        examples=[117930.89],
    )
    motivo: str | None = Field(
        default=None,
        description=(
            "Nulo cuando la fila está bien. Si no, qué comprobación falló: `nula`, "
            "`no_finita`, `no_positiva` o `fuera_de_rango`, separadas por comas si "
            "falló más de una."
        ),
        examples=[None],
    )


class ResumenDelLote(BaseModel):
    """Recuento del lote, para no tener que recorrer los resultados para saber cómo fue."""

    recibidas: int = Field(description="Cuántas filas traía la petición.", examples=[500])
    coherentes: int = Field(
        description="Cuántas filas tienen un precio utilizable.", examples=[499]
    )
    incoherentes: int = Field(
        description="Cuántas filas volvieron con `SalePrice` nulo.", examples=[1]
    )
    motivos: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "Cuántas filas falló cada comprobación de calidad. Vacío si todas están "
            "bien. Una fila que falla dos comprobaciones cuenta en las dos."
        ),
        examples=[{"fuera_de_rango": 1}],
    )


class RespuestaLote(BaseModel):
    """Respuesta de `POST /predict_multiple_rows`.

    Devuelve 200 aunque alguna fila no tenga precio: el lote se procesó, y qué filas
    salieron mal está en `resultados` y contado en `resumen`. Un error de verdad —el
    contrato incumplido, el registro caído, el pipeline perdiendo filas— no llega aquí,
    sale como 422, 500 o 503 con la forma de `RespuestaError`.
    """

    uuid: UUID = Field(
        description=(
            "Identificador único de este lote, generado por el servicio. Es uno por "
            "petición, no uno por fila: en el log identifica la llamada completa."
        ),
        examples=["3f2b9c1e-5d47-4a8e-9b0f-7c6d2e1a4b58"],
    )
    resultados: list[ResultadoDeFila] = Field(
        description=(
            "Un elemento por fila recibida, en el mismo orden en que llegaron. Siempre "
            "tiene la misma longitud que el `rows` de la petición."
        )
    )
    resumen: ResumenDelLote = Field(description="Recuento de cómo salió el lote.")
    timestamp: datetime = Field(
        description="Momento en que se solicitó el lote, en UTC (ISO 8601).",
        examples=["2026-12-03T20:08:34Z"],
    )

    @field_serializer("timestamp")
    def _serializar_timestamp(self, valor: datetime) -> str:
        """Emite la estampa en ISO 8601 UTC. Ver `_iso_8601_utc`."""
        return _iso_8601_utc(valor)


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
