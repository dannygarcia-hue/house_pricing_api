"""Fixtures de las pruebas.

La configuración del servicio está memorizada a propósito (§ `obtener_configuracion`),
así que cada cliente de prueba limpia las cachés antes de construir la aplicación. Sin
eso, la primera prueba que toque el entorno decidiría la configuración de todas.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.configuracion import obtener_configuracion
from app.dependencias import cargar_modelo
from app.main import crear_app


def _limpiar_cachés() -> None:
    """Olvida la configuración y el modelo memorizados del proceso."""
    obtener_configuracion.cache_clear()
    cargar_modelo.cache_clear()


@pytest.fixture
def cliente() -> Iterator[TestClient]:
    """Cliente con la configuración que dicte el entorno actual."""
    _limpiar_cachés()
    with TestClient(crear_app()) as cliente_de_prueba:
        yield cliente_de_prueba
    _limpiar_cachés()


@pytest.fixture
def cliente_sin_registro(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[TestClient]:
    """Cliente apuntado a un registro inexistente, para probar la degradación.

    No basta con un archivo que no exista: MLflow crearía la base y el fallo sería otro.
    Se apunta a una ruta cuyo directorio padre no existe, de modo que la conexión falle
    de forma inmediata y determinista.
    """
    inexistente = tmp_path_factory.mktemp("registro") / "no" / "existe.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{inexistente.as_posix()}")
    _limpiar_cachés()
    with TestClient(crear_app()) as cliente_de_prueba:
        yield cliente_de_prueba
    _limpiar_cachés()


@pytest.fixture
def registro_disponible(cliente: TestClient) -> bool:
    """Indica si el Model Registry responde en este entorno."""
    return cliente.get("/ready").status_code == 200
