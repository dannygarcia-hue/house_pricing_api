"""Logging y trazas de petición.

Dos decisiones heredadas del proyecto de modelado y adaptadas a un servicio:

- El log va a **stdout** por defecto, no a un archivo. En el script de inferencia el
  archivo con estampa de tiempo era lo correcto porque cada ejecución era un evento
  aislado; en un proceso de larga vida dentro de un contenedor, el recolector de logs
  lee stdout. `CARPETA_LOGS` permite recuperar el comportamiento de archivo.
- Cada petición lleva un identificador que viaja en la respuesta (`X-Request-ID`), para
  poder cruzar lo que vio el cliente con lo que quedó en el log.
"""

from __future__ import annotations

import logging
import sys
import time
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime

from fastapi import FastAPI, Request, Response

from app.configuracion import Configuracion

FORMATO = "%(asctime)s %(levelname)-8s %(name)s · %(message)s"

registro = logging.getLogger("app.peticiones")


def configurar_logging(config: Configuracion) -> None:
    """Configura el logging del proceso.

    Args:
        config: Configuración del servicio; de ahí salen el nivel y la carpeta opcional.
    """
    manejadores: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]

    if config.carpeta_logs is not None:
        config.carpeta_logs.mkdir(parents=True, exist_ok=True)
        estampa = datetime.now().strftime("%Y%m%d-%H%M%S")
        archivo = config.carpeta_logs / f"api_{estampa}.log"
        manejadores.append(logging.FileHandler(archivo, encoding="utf-8"))

    logging.basicConfig(
        level=getattr(logging, config.nivel_log, logging.INFO),
        format=FORMATO,
        handlers=manejadores,
        force=True,
    )


def registrar_middleware(app: FastAPI) -> None:
    """Agrega el middleware que identifica y cronometra cada petición.

    Args:
        app: La aplicación de FastAPI sobre la que se registra.
    """

    @app.middleware("http")
    async def _trazar(
        peticion: Request, siguiente: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        identificador = peticion.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        inicio = time.perf_counter()
        respuesta = await siguiente(peticion)
        milisegundos = (time.perf_counter() - inicio) * 1000
        respuesta.headers["X-Request-ID"] = identificador
        registro.info(
            "%s %s -> %s en %.1f ms [%s]",
            peticion.method,
            peticion.url.path,
            respuesta.status_code,
            milisegundos,
            identificador,
        )
        return respuesta
