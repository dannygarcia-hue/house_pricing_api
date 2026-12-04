"""Endpoint de ejemplo: `POST /saludar`.

Sirve para aprender la forma de una ruta de este servicio —cuerpo validado por Pydantic,
respuesta tipada, esquema en OpenAPI— sin depender del Model Registry ni del paquete
`house_pricing`. No consulta nada externo, así que funciona en un clon recién hecho.

Va en la raíz y no bajo `PREFIJO_API` porque no forma parte del contrato de negocio del
API: lo versionado son las predicciones.
"""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, status

from app.esquemas import PeticionSaludo, RespuestaError, RespuestaSaludo

router = APIRouter(tags=["ejemplo"])

PLANTILLA_SALUDO = "Hola {nombre}, un saludo"


@router.post(
    "/saludar",
    response_model=RespuestaSaludo,
    status_code=status.HTTP_200_OK,
    summary="Saluda al nombre recibido",
    description=(
        "Devuelve un saludo construido con el campo `name` del cuerpo, junto con la "
        "estampa de tiempo en que se atendió la petición (UTC, ISO 8601). Es un ejemplo: "
        "no toca el modelo ni el registro."
    ),
    responses={
        422: {"model": RespuestaError, "description": "El cuerpo no cumple el contrato"},
    },
)
def saludar(peticion: PeticionSaludo) -> RespuestaSaludo:
    """Construye el saludo y lo fecha.

    Args:
        peticion: Cuerpo con el nombre a saludar, bajo la clave `name`.

    Returns:
        El saludo y el momento en que se atendió la petición.
    """
    return RespuestaSaludo(
        mensaje=PLANTILLA_SALUDO.format(nombre=peticion.nombre),
        estampa_de_tiempo=datetime.now(UTC),
    )
