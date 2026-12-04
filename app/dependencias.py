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
from pathlib import Path
from typing import Any

from app.configuracion import Configuracion, obtener_configuracion
from app.errores import BibliotecaNoDisponible, RegistroNoAlcanzable
from app.esquemas import MetadatosModelo

registro = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModeloServido:
    """Modelo cargado en memoria junto con su identidad en el registro.

    Attributes:
        modelo: El `Pipeline` de scikit-learn ajustado, de columnas crudas a `log1p`.
        nombre: Nombre del modelo registrado.
        alias: Alias consultado, p. ej. `champion`.
        version: Versión concreta a la que resolvió el alias.
        uri: URI del registro con la que se cargó.
        features: Las columnas que el modelo espera, en el orden en que se ajustó. Salen
            del propio artefacto, no de un archivo de este repositorio.
        segundos_de_carga: Lo que costó deserializarlo, para el log.
    """

    modelo: Any
    nombre: str
    alias: str
    version: str
    uri: str
    features: tuple[str, ...]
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


def _features_del_modelo(config: Configuracion, modelo: Any) -> tuple[str, ...]:
    """Averigua qué columnas espera el modelo, preguntándole al modelo.

    El orden importa: varios transformadores del pipeline operan por posición una vez
    dentro, de modo que unas columnas desordenadas darían predicciones plausibles y
    equivocadas. Por eso no se reconstruye la lista desde este repositorio.

    Se prefiere la **firma** que MLflow guardó con el artefacto, que es el contrato
    declarado y sobrevive aunque el modelo deje de ser un pipeline de scikit-learn. Si
    no la tuviera, se cae a `feature_names_in_`, que scikit-learn expone al ajustarse.

    Args:
        config: Configuración del servicio, de donde sale la URI del modelo.
        modelo: El objeto ya cargado del registro.

    Returns:
        Los nombres de las columnas de entrada, en el orden del ajuste.

    Raises:
        RegistroNoAlcanzable: Si el artefacto no declara sus columnas por ninguna de
            las dos vías, en cuyo caso no se puede validar la entrada con seguridad.
    """
    try:
        import mlflow

        firma = mlflow.models.get_model_info(config.modelo_uri).signature
        if firma is not None and firma.inputs is not None:
            return tuple(columna.name for columna in firma.inputs)
    # Se captura amplio a propósito: da igual por qué no se pudo leer la firma —no
    # existe, el archivo está corrupto, MLflow cambió de API—, porque abajo queda el
    # camino de scikit-learn y, si ese tampoco responde, se lanza un error explícito.
    except Exception as error:  # noqa: BLE001
        registro.warning("no se pudo leer la firma de %s: %s", config.modelo_uri, error)

    nombres = getattr(modelo, "feature_names_in_", None)
    if nombres is not None:
        return tuple(str(nombre) for nombre in nombres)

    raise RegistroNoAlcanzable(
        f"el artefacto {config.modelo_uri} no declara sus columnas de entrada ni en la "
        "firma de MLflow ni en feature_names_in_: no se puede validar la entrada"
    )


def _modulo_de_prediccion() -> Any:
    """Importa `house_pricing.modeling.predict`, traduciendo su ausencia a un 503.

    La importación es tardía y tolerante por el mismo motivo que en `app.errores`: si el
    paquete no está instalado, el servicio debe seguir en pie respondiendo `/health` y
    reportando el problema, no morir al arrancar. Toda la biblioteca entra por aquí, así
    que el fallo se traduce en un solo lugar.

    Returns:
        El módulo `house_pricing.modeling.predict`.

    Raises:
        BibliotecaNoDisponible: Si el paquete no está instalado.
    """
    try:
        from house_pricing.modeling import predict
    except ImportError as error:
        raise BibliotecaNoDisponible(
            f"no se pudo importar house_pricing.modeling.predict: {error}"
        ) from error
    return predict


def predecir_registros_de_biblioteca() -> Any:
    """Devuelve la función `predecir_registros` del proyecto de modelado.

    Es la que valida la entrada, predice y verifica la calidad de la salida. El servicio
    la importa en vez de reimplementarla: una copia aquí se desincronizaría del proyecto
    que la probó.

    Returns:
        `house_pricing.modeling.predict.predecir_registros`.

    Raises:
        BibliotecaNoDisponible: Si el paquete `house_pricing` no está instalado.
    """
    return _modulo_de_prediccion().predecir_registros


def modelo_de_biblioteca(servido: ModeloServido) -> Any:
    """Adapta el modelo del registro al contrato que espera `house_pricing`.

    La biblioteca del proyecto de modelado recibe un `ModeloCargado`, que es la ficha
    que acompaña al `.joblib` de ese repositorio. Aquí el modelo viene del registro de
    MLflow, así que se construye la misma ficha con los datos del registro. Es la pieza
    que permite **reutilizar** `predecir_registros` —con su validación de entrada y su
    control de calidad— en lugar de reimplementarla, que es lo que el diseño prohíbe.

    Args:
        servido: El modelo cargado del registro.

    Returns:
        Un `house_pricing.modeling.predict.ModeloCargado` envolviendo ese pipeline.

    Raises:
        BibliotecaNoDisponible: Si el paquete `house_pricing` no está instalado.
    """
    return _modulo_de_prediccion().ModeloCargado(
        pipeline=servido.modelo,
        nombre=servido.nombre,
        configuracion=f"alias {servido.alias}, versión {servido.version}",
        ajustado_con=f"registro de MLflow ({servido.uri})",
        features=list(servido.features),
        error_esperado={},
        # `ruta` solo se usa en los mensajes de log de la biblioteca. El modelo no vino
        # de un archivo, así que se pone la URI del registro, que es su procedencia real.
        ruta=Path(servido.uri),
    )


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
    features = _features_del_modelo(config, modelo)
    registro.info(
        "modelo cargado: %s version %s (alias %s) en %.2f s · %d features",
        config.modelo_registrado,
        version,
        config.modelo_alias,
        segundos,
        len(features),
    )
    return ModeloServido(
        modelo=modelo,
        nombre=config.modelo_registrado,
        alias=config.modelo_alias,
        version=version,
        uri=config.modelo_uri,
        features=features,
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
