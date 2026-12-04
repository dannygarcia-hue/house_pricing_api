"""Endpoints de predicción: `POST /predict_one_row` y `POST /predict_multiple_rows`.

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

**Los dos modos de la biblioteca, uno por endpoint.** `/predict_one_row` usa
`estricto=True`: si la predicción no supera el control de calidad —nula, no finita, no
positiva o fuera del rango plausible de 10 000 a 1 500 000 USD— se lanza
`SalidaIncoherente`, que `app.errores` traduce a 500. Con una sola fila no hay nada que
salvar: la respuesta completa sería ese número roto.

`/predict_multiple_rows` usa `estricto=False`, que es justo para lo que existe ese modo.
Abortar un lote de 500 por una fila rara descarta 499 predicciones buenas y, peor, deja
al cliente sin saber cuál falló. Así que cada fila vuelve con su precio **o** con el
motivo por el que no lo tiene, y el 200 significa "el lote se procesó", no "todo salió
bien" —para eso está `resumen`.

Lo que **no** cambia entre los dos es el contrato de entrada: en los dos es todo o nada.
Una fila mal formada es un error del cliente, y aceptar a medias una petición que viola
el contrato se lo esconde. La tolerancia por fila es para la salida, donde el problema
no es del cliente sino del modelo.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Annotated, Any
from uuid import uuid4

from fastapi import APIRouter, Depends, status

from app.configuracion import obtener_configuracion
from app.dependencias import (
    ModeloServido,
    modelo_de_biblioteca,
    obtener_modelo,
    predecir_registros_de_biblioteca,
)
from app.errores import LoteDemasiadoGrande
from app.esquemas import (
    PeticionLote,
    PeticionPrediccion,
    RespuestaError,
    RespuestaLote,
    RespuestaPrediccion,
    ResultadoDeFila,
    ResumenDelLote,
)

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


def _resumir_lote(resultados: list[ResultadoDeFila]) -> ResumenDelLote:
    """Cuenta cómo salió el lote a partir de los resultados por fila.

    Args:
        resultados: Un elemento por fila recibida, ya construido.

    Returns:
        El recuento, con las filas incoherentes desglosadas por motivo. Una fila que
        falló dos comprobaciones cuenta en las dos, así que la suma de `motivos` puede
        ser mayor que `incoherentes`.
    """
    motivos: dict[str, int] = {}
    incoherentes = 0
    for resultado in resultados:
        if resultado.motivo is None:
            continue
        incoherentes += 1
        for causa in (parte.strip() for parte in resultado.motivo.split(",")):
            if causa:
                motivos[causa] = motivos.get(causa, 0) + 1

    return ResumenDelLote(
        recibidas=len(resultados),
        coherentes=len(resultados) - incoherentes,
        incoherentes=incoherentes,
        motivos=motivos,
    )


@router.post(
    "/predict_multiple_rows",
    response_model=RespuestaLote,
    status_code=status.HTTP_200_OK,
    summary="Predice el precio de varias viviendas en una petición",
    description=(
        "Recibe un objeto con la clave `rows`, una vivienda por elemento, y devuelve un "
        "resultado por fila en el mismo orden.\n\n"
        "**La entrada es todo o nada.** Si una sola fila no cumple el contrato, la "
        "petición entera se rechaza con 422 y no se predice nada; el detalle nombra el "
        "índice de cada fila que falló. El máximo de filas lo fija el servicio "
        "(`MAXIMO_DE_FILAS`, 500 por omisión).\n\n"
        "**La salida se marca por fila.** Una predicción que no supera el control de "
        "calidad vuelve con `SalePrice` nulo y su `motivo`, sin invalidar las demás. Por "
        "eso un 200 significa que el lote se procesó, no que todas las filas salieron "
        "bien: eso se lee en `resumen`."
    ),
    responses={
        422: {
            "model": RespuestaError,
            "description": "El cuerpo no cumple el contrato, o el lote trae demasiadas filas",
        },
        500: {"model": RespuestaError, "description": "El pipeline perdió o duplicó filas"},
        503: {"model": RespuestaError, "description": "El modelo no está disponible"},
    },
)
def predict_multiple_rows(
    peticion: PeticionLote,
    servido: Annotated[ModeloServido, Depends(obtener_modelo)],
) -> RespuestaLote:
    """Predice el precio de varias viviendas en una sola llamada.

    Args:
        peticion: El lote, con una fila cruda por elemento de `rows`.
        servido: El modelo del registro, inyectado por FastAPI y compartido entre
            peticiones. Si el registro no responde, la dependencia falla con 503 antes
            de entrar aquí.

    Returns:
        Un resultado por fila recibida, en el mismo orden, más el recuento del lote.

    Raises:
        LoteDemasiadoGrande: Si `rows` trae más filas que `MAXIMO_DE_FILAS`. Es un 422.
        EntradaInvalida: Si al pipeline le falta una columna que necesita. Se traduce
            a 422.
        SalidaIncoherente: Si el pipeline pierde o duplica filas. Es la única
            comprobación de calidad que no admite matices, porque rompe la
            correspondencia entre lo que entró y lo que salió, así que aborta el lote
            con un 500 en vez de marcar filas.
        BibliotecaNoDisponible: Si `house_pricing` no está instalado. Se traduce a 503.
    """
    config = obtener_configuracion()
    if len(peticion.rows) > config.maximo_de_filas:
        raise LoteDemasiadoGrande(len(peticion.rows), config.maximo_de_filas)

    predecir_registros = predecir_registros_de_biblioteca()

    solicitado_en = datetime.now(UTC)
    identificador = uuid4()

    filas: list[dict[str, Any]] = [fila.model_dump() for fila in peticion.rows]

    # `estricto=False`: las filas incoherentes vuelven marcadas en vez de abortar el
    # lote. Ver el docstring del módulo.
    crudos = predecir_registros(filas, modelo=modelo_de_biblioteca(servido), estricto=False)

    resultados = [
        ResultadoDeFila(
            indice=indice,
            Id=fila.get("Id"),
            # Un precio que no superó el control de calidad no se entrega: ni el número
            # ni un cero de relleno, que un cliente descuidado podría sumar.
            SalePrice=round(float(crudo["SalePrice"]), 2) if crudo["coherente"] else None,
            motivo=crudo["motivo"] or None,
        )
        for indice, (fila, crudo) in enumerate(zip(filas, crudos, strict=True))
    ]

    resumen = _resumir_lote(resultados)

    registro.info(
        "lote %s · %d fila(s) · %d coherente(s) · %d incoherente(s) %s · modelo %s@%s v%s",
        identificador,
        resumen.recibidas,
        resumen.coherentes,
        resumen.incoherentes,
        resumen.motivos or "",
        servido.nombre,
        servido.alias,
        servido.version,
    )

    return RespuestaLote(
        uuid=identificador,
        resultados=resultados,
        resumen=resumen,
        timestamp=solicitado_en,
    )
