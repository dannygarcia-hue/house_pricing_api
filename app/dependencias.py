"""Obtención del modelo desde el Model Registry de MLflow.

El servicio no conoce rutas de archivos `.joblib`: consulta un **alias** del registro.
Promover un challenger a champion es mover el alias, sin tocar ni redesplegar el API.

`mlflow` se importa dentro de las funciones, no al cargar el módulo. Importarlo cuesta
segundos y arrastra medio stack científico; así `/health` responde aunque el registro no
exista y el arranque del contenedor no depende de esa importación.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from app.configuracion import Configuracion, obtener_configuracion
from app.errores import RegistroNoAlcanzable
from app.esquemas import MetadatosModelo

registro = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModeloServido:
    """Modelo cargado en memoria junto con su identidad en el registro."""

    modelo: Any
    nombre: str
    alias: str
    version: str
    uri: str
    segundos_de_carga: float


def _version_del_alias(config: Configuracion) -> str:
    """Resuelve a qué versión apunta el alias configurado.

    Es una consulta de metadatos: no descarga ni deserializa el modelo, así que sirve
    para la prueba de preparación sin pagar el costo de la carga.

    Args:
        config: Configuración del servicio.

    Returns:
        El número de versión como texto, tal como lo devuelve el registro.

    Raises:
        RegistroNoAlcanzable: Si el registro no responde o el alias no existe.
    """
    try:
        from mlflow.tracking import MlflowClient

        cliente = MlflowClient(tracking_uri=config.mlflow_uri, registry_uri=config.mlflow_uri)
        version = cliente.get_model_version_by_alias(config.modelo_registrado, config.modelo_alias)
    # Cualquier fallo aquí significa lo mismo para el cliente: el registro no responde.
    except Exception as error:
        raise RegistroNoAlcanzable(
            f"{type(error).__name__} al consultar "
            f"{config.modelo_registrado}@{config.modelo_alias} en {config.mlflow_uri}"
        ) from error
    return str(version.version)


def modelo_esta_cargado() -> bool:
    """Indica si el modelo ya está en memoria, sin provocar su carga."""
    return cargar_modelo.cache_info().currsize > 0


def metadatos_modelo() -> MetadatosModelo:
    """Describe el modelo que el servicio serviría ahora mismo.

    Returns:
        Los metadatos del modelo al que resuelve el alias configurado.

    Raises:
        RegistroNoAlcanzable: Si el registro no responde o el alias no existe.
    """
    config = obtener_configuracion()
    return MetadatosModelo(
        nombre=config.modelo_registrado,
        alias=config.modelo_alias,
        version=_version_del_alias(config),
        uri=config.modelo_uri,
        cargado=modelo_esta_cargado(),
    )


@lru_cache(maxsize=1)
def cargar_modelo() -> ModeloServido:
    """Carga el modelo del registro y lo deja en memoria para el resto del proceso.

    Está memorizado porque deserializar el pipeline completo cuesta unos 4 segundos y
    predecir mil filas menos de medio segundo: un servicio que cargue por petición
    desperdicia dos órdenes de magnitud.

    El artefacto trae el paquete `house_pricing` dentro (`code_paths`), así que la clase
    propia del pipeline se reconstruye sin que el servicio la tenga instalada.

    Returns:
        El modelo cargado con su identidad en el registro.

    Raises:
        RegistroNoAlcanzable: Si el registro no responde o el modelo no se puede cargar.
    """
    config = obtener_configuracion()
    version = _version_del_alias(config)
    inicio = time.perf_counter()
    try:
        import mlflow

        mlflow.set_tracking_uri(config.mlflow_uri)
        mlflow.set_registry_uri(config.mlflow_uri)
        modelo = mlflow.sklearn.load_model(config.modelo_uri)
    # Se traduce a 503 en la capa HTTP: el servicio no puede atender, pero sigue vivo.
    except Exception as error:
        raise RegistroNoAlcanzable(
            f"{type(error).__name__} al cargar {config.modelo_uri}: {error}"
        ) from error
    segundos = time.perf_counter() - inicio
    registro.info(
        "modelo cargado: %s version %s (alias %s) en %.2f s",
        config.modelo_registrado,
        version,
        config.modelo_alias,
        segundos,
    )
    return ModeloServido(
        modelo=modelo,
        nombre=config.modelo_registrado,
        alias=config.modelo_alias,
        version=version,
        uri=config.modelo_uri,
        segundos_de_carga=segundos,
    )


def obtener_modelo() -> ModeloServido:
    """Dependencia de FastAPI para inyectar el modelo en una ruta.

    El endpoint de predicción la usará con `Depends(obtener_modelo)`. Es una función
    aparte de `cargar_modelo` para que la ruta no dependa de la caché directamente y las
    pruebas puedan sustituirla con `app.dependency_overrides`.

    Returns:
        El modelo cargado con su identidad en el registro.
    """
    return cargar_modelo()
