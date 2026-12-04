"""Configuración del servicio, leída de variables de entorno.

Se usa `os.getenv` en lugar de `pydantic-settings` a propósito: todo lo que este
servicio necesita ya viene instalado con FastAPI y MLflow, y una dependencia menos es
una dependencia menos que fijar, auditar y reconstruir en la imagen.

Ninguna variable es obligatoria: los valores por defecto apuntan al repositorio
`house_pricing` ubicado como carpeta hermana, que es la disposición de desarrollo.
En un despliegue real se define al menos `MLFLOW_TRACKING_URI`.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app import __version__

#: Raíz de este repositorio (la carpeta que contiene `app/`).
RAIZ = Path(__file__).resolve().parent.parent

#: Repositorio del proyecto de modelado, asumido como carpeta hermana en desarrollo.
REPO_MODELADO = RAIZ.parent / "house_pricing"

NOMBRE_SERVICIO = "house_pricing_api"


def _bandera(nombre: str, por_defecto: bool) -> bool:
    """Lee una variable de entorno booleana de forma tolerante."""
    valor = os.getenv(nombre)
    if valor is None:
        return por_defecto
    return valor.strip().lower() in {"1", "true", "si", "sí", "yes", "on"}


def _entero(nombre: str, por_defecto: int, minimo: int = 1) -> int:
    """Lee una variable de entorno entera, ignorando un valor inservible.

    Una variable mal escrita no debe tumbar el arranque ni, peor, desactivar en
    silencio un límite: se registra el descarte y se usa el valor por defecto.

    Args:
        nombre: Nombre de la variable de entorno.
        por_defecto: Valor a usar si no está definida o no sirve.
        minimo: Valor mínimo aceptable; por debajo se descarta.

    Returns:
        El entero configurado, o `por_defecto`.
    """
    valor = os.getenv(nombre, "").strip()
    if not valor:
        return por_defecto
    try:
        numero = int(valor)
    except ValueError:
        logging.getLogger(__name__).warning(
            "%s=%r no es un entero: se usa %d", nombre, valor, por_defecto
        )
        return por_defecto
    if numero < minimo:
        logging.getLogger(__name__).warning(
            "%s=%d es menor que el mínimo %d: se usa %d", nombre, numero, minimo, por_defecto
        )
        return por_defecto
    return numero


def _lista(nombre: str) -> tuple[str, ...]:
    """Lee una variable de entorno con valores separados por comas."""
    valor = os.getenv(nombre, "").strip()
    if not valor:
        return ()
    return tuple(parte.strip() for parte in valor.split(",") if parte.strip())


def _uri_mlflow_por_defecto() -> str:
    """URI de seguimiento apuntando al `mlflow.db` del repositorio hermano."""
    return f"sqlite:///{(REPO_MODELADO / 'mlflow.db').as_posix()}"


@dataclass(frozen=True)
class Configuracion:
    """Parámetros del servicio. Inmutable: se lee una vez y no cambia en caliente."""

    nombre: str
    version: str
    prefijo_api: str
    mlflow_uri: str
    modelo_registrado: str
    modelo_alias: str
    nivel_log: str
    carpeta_logs: Path | None
    cargar_modelo_al_inicio: bool
    origenes_permitidos: tuple[str, ...]
    maximo_de_filas: int

    @property
    def modelo_uri(self) -> str:
        """URI del modelo en el registro, resuelta por alias y no por versión fija."""
        return f"models:/{self.modelo_registrado}@{self.modelo_alias}"


@lru_cache(maxsize=1)
def obtener_configuracion() -> Configuracion:
    """Devuelve la configuración del proceso, memorizada.

    Se memoriza para que el valor sea el mismo en toda la vida del proceso. Las pruebas
    que necesiten otra configuración deben limpiar la caché con
    `obtener_configuracion.cache_clear()`.

    Returns:
        La configuración efectiva del servicio.
    """
    carpeta_logs = os.getenv("CARPETA_LOGS", "").strip()
    return Configuracion(
        nombre=NOMBRE_SERVICIO,
        version=__version__,
        prefijo_api=os.getenv("PREFIJO_API", "/api/v1"),
        mlflow_uri=os.getenv("MLFLOW_TRACKING_URI", _uri_mlflow_por_defecto()),
        modelo_registrado=os.getenv("MODELO_REGISTRADO", "house_pricing"),
        modelo_alias=os.getenv("MODELO_ALIAS", "champion"),
        nivel_log=os.getenv("NIVEL_LOG", "INFO").upper(),
        carpeta_logs=Path(carpeta_logs) if carpeta_logs else None,
        # Desactivado por defecto: así el contenedor responde a /health de inmediato y
        # el arranque no depende de que el registro esté disponible. En producción
        # conviene activarlo para que el primer cliente no pague los ~4 s de carga.
        cargar_modelo_al_inicio=_bandera("CARGAR_MODELO_AL_INICIO", False),
        origenes_permitidos=_lista("ORIGENES_PERMITIDOS"),
        # Cota del lote de `/predict_multiple_rows`. Existe por una razón concreta: el
        # API es público y no tiene autenticación ni límite de tasa, así que sin cota
        # una sola petición puede agotar la memoria del proceso. 500 filas de 79
        # columnas son unos pocos MB y se predicen en décimas de segundo.
        maximo_de_filas=_entero("MAXIMO_DE_FILAS", 500),
    )
