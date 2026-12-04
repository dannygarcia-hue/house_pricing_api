"""Endpoint de predicción: `POST /predict_one_row`.

Predice el precio de **una** vivienda. El cuerpo es una fila cruda completa del dataset
de Ames —las 79 columnas, igual que vienen de `data/raw/test.csv`— y el pipeline del
modelo se queda solo con las que necesita.

**Quién filtra y por qué no lo hace el API.** El filtrado lo hace
`house_pricing.modeling.predict.validar_entrada`, que descarta las columnas sobrantes y,
más importante, **reordena** las que se quedan al orden del ajuste. Eso no es cosmético:
varios transformadores del pipeline operan por posición, así que unas columnas
desordenadas producirían predicciones plausibles y equivocadas, el peor tipo de error
porque no se nota. El API no reimplementa nada de eso: importa la función que ya se
probó en el proyecto de modelado.

**Por qué la ruta va versionada.** `/health`, `/ready` y `/version` viven en la raíz
porque un orquestador no debe saber en qué versión va el contrato. Las predicciones sí
se versionan, bajo `PREFIJO_API`, porque su contrato es el que cambia. La URL completa es
`/api/v1/predict_one_row`.

Se usa el modo `estricto=True` de la biblioteca: si la predicción no supera el control
de calidad —nula, no finita, no positiva o fuera del rango plausible de 10 000 a
1 500 000 USD— se lanza `SalidaIncoherente`, que `app.errores` traduce a 500. Un
endpoint debe negarse a devolver un número roto, no entregarlo marcado; esa segunda
opción es para un proceso por lotes que no deba caerse por una fila.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Annotated, Any
from uuid import uuid4

from fastapi import APIRouter, Depends, status

from app.dependencias import (
    ModeloServido,
    modelo_de_biblioteca,
    obtener_modelo,
    predecir_registros_de_biblioteca,
)
from app.esquemas import PeticionPrediccion, RespuestaError, RespuestaPrediccion

registro = logging.getLogger(__name__)

router = APIRouter(tags=["predicción"])


@router.post(
    "/predict_one_row",
    response_model=RespuestaPrediccion,
    status_code=status.HTTP_200_OK,
    summary="Predice el precio de una vivienda",
    description=(
        "Recibe una fila cruda del dataset de Ames con sus 79 columnas y devuelve el "
        "precio de venta estimado en dólares.\n\n"
        "El cuerpo debe traer **todas** las claves; su valor puede ser `null` cuando el "
        "dato no existe, y el pipeline lo imputa. De las 79 columnas, el modelo usa 30: "
        "el resto las descarta el pipeline, no el contrato de este endpoint.\n\n"
        "La respuesta lleva un `uuid` propio de la predicción, el precio y la estampa de "
        "tiempo en que se solicitó."
    ),
    responses={
        422: {"model": RespuestaError, "description": "El cuerpo no cumple el contrato"},
        500: {"model": RespuestaError, "description": "La predicción no es plausible"},
        503: {"model": RespuestaError, "description": "El modelo no está disponible"},
    },
)
def predict_one_row(
    peticion: PeticionPrediccion,  # type: ignore[valid-type]
    servido: Annotated[ModeloServido, Depends(obtener_modelo)],
) -> RespuestaPrediccion:
    """Predice el precio de una vivienda a partir de su fila cruda.

    Args:
        peticion: La fila cruda, con las 79 columnas de la vivienda y un `Id` opcional.
        servido: El modelo del registro, inyectado por FastAPI y compartido entre
            peticiones. Si el registro no responde, la dependencia falla con 503 antes
            de entrar aquí.

    Returns:
        El identificador de la predicción, el `Id` recibido, el precio en dólares y la
        estampa de tiempo de la solicitud.

    Raises:
        EntradaInvalida: Si al pipeline le falta una columna que necesita. `app.errores`
            la traduce a 422.
        SalidaIncoherente: Si la predicción no supera el control de calidad. Se traduce
            a 500.
        BibliotecaNoDisponible: Si `house_pricing` no está instalado. Se traduce a 503.
    """
    predecir_registros = predecir_registros_de_biblioteca()

    solicitado_en = datetime.now(UTC)
    identificador = uuid4()

    # Se manda el registro completo, `Id` incluido: el filtrado es trabajo del pipeline
    # y así queda en el log cuántas columnas descartó.
    fila: dict[str, Any] = peticion.model_dump()
    id_cliente = fila.get("Id")

    resultado = predecir_registros([fila], modelo=modelo_de_biblioteca(servido), estricto=True)[0]

    registro.info(
        "predicción %s · Id=%s · %.2f USD · modelo %s@%s v%s",
        identificador,
        id_cliente,
        resultado["SalePrice"],
        servido.nombre,
        servido.alias,
        servido.version,
    )

    return RespuestaPrediccion(
        uuid=identificador,
        Id=id_cliente,
        SalePrice=round(float(resultado["SalePrice"]), 2),
        timestamp=solicitado_en,
    )
