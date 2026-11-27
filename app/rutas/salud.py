"""Endpoints de operación: vida, preparación y versión.

La distinción entre `/health` y `/ready` no es decorativa. Un orquestador que use la
prueba de vida para reiniciar el contenedor y la de preparación para decidir si le manda
tráfico necesita que la primera **no** dependa del registro de modelos: si MLflow se
cae, lo correcto es dejar de enviar tráfico, no reiniciar el servicio en bucle.
"""

from __future__ import annotations

import importlib.metadata as metadatos
import sys

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.configuracion import obtener_configuracion
from app.dependencias import metadatos_modelo
from app.errores import RegistroNoAlcanzable
from app.esquemas import RespuestaPreparacion, RespuestaSalud, RespuestaVersion

router = APIRouter(tags=["operación"])

PAQUETES_REPORTADOS = ("fastapi", "mlflow", "scikit-learn", "house_pricing")


def _versiones_instaladas() -> dict[str, str]:
    """Versiones de las dependencias que determinan el comportamiento del servicio."""
    versiones: dict[str, str] = {}
    for paquete in PAQUETES_REPORTADOS:
        try:
            versiones[paquete] = metadatos.version(paquete)
        except metadatos.PackageNotFoundError:
            versiones[paquete] = "no instalado"
    return versiones


@router.get(
    "/health",
    response_model=RespuestaSalud,
    summary="Prueba de vida",
    description="Responde si el proceso está en pie. No consulta ninguna dependencia.",
)
def salud() -> RespuestaSalud:
    """Prueba de vida del proceso."""
    config = obtener_configuracion()
    return RespuestaSalud(estado="ok", servicio=config.nombre, version=config.version)


@router.get(
    "/ready",
    response_model=RespuestaPreparacion,
    summary="Prueba de preparación",
    description=(
        "Consulta el Model Registry para confirmar que el alias configurado resuelve a "
        "una versión. Devuelve 503 cuando el servicio no puede atender predicciones."
    ),
    responses={503: {"model": RespuestaPreparacion, "description": "Servicio no listo"}},
)
def preparacion() -> RespuestaPreparacion | JSONResponse:
    """Prueba de preparación: ¿puede este proceso atender una predicción?"""
    try:
        modelo = metadatos_modelo()
    except RegistroNoAlcanzable as error:
        cuerpo = RespuestaPreparacion(
            estado="no_listo",
            registro_alcanzable=False,
            modelo=None,
            detalle=error.detalle or error.mensaje,
        )
        return JSONResponse(status_code=503, content=cuerpo.model_dump())
    return RespuestaPreparacion(estado="listo", registro_alcanzable=True, modelo=modelo)


@router.get(
    "/version",
    response_model=RespuestaVersion,
    summary="Versión del servicio y del modelo",
    description=(
        "Identifica qué está corriendo: versión del servicio, de Python, de las "
        "dependencias que importan y del modelo al que resuelve el alias. Si el "
        "registro no responde, `modelo` viene nulo y el resto se reporta igual."
    ),
)
def version() -> RespuestaVersion:
    """Versión del servicio, del entorno y del modelo servido."""
    config = obtener_configuracion()
    try:
        modelo = metadatos_modelo()
    except RegistroNoAlcanzable:
        modelo = None
    return RespuestaVersion(
        servicio=config.nombre,
        version=config.version,
        python=sys.version.split()[0],
        dependencias=_versiones_instaladas(),
        modelo=modelo,
    )
