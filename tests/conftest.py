"""Fixtures de las pruebas.

La configuración del servicio está memorizada a propósito (§ `obtener_configuracion`),
así que cada cliente de prueba limpia las cachés antes de construir la aplicación. Sin
eso, la primera prueba que toque el entorno decidiría la configuración de todas.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.configuracion import obtener_configuracion
from app.dependencias import ModeloServido, cargar_modelo, obtener_modelo
from app.main import crear_app
from app.rutas import predicciones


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


@pytest.fixture
def cliente_con_maximo_de_dos(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """Cliente con `MAXIMO_DE_FILAS=2`, para probar la cota sin mandar 501 filas."""
    monkeypatch.setenv("MAXIMO_DE_FILAS", "2")
    _limpiar_cachés()
    with TestClient(crear_app()) as cliente_de_prueba:
        yield cliente_de_prueba
    _limpiar_cachés()


#: Modelo de mentira, para las pruebas que sustituyen la predicción. No se usa para
#: nada: la función de predicción también está sustituida, así que nunca se invoca.
_MODELO_FALSO = ModeloServido(
    modelo=object(),
    nombre="modelo_falso",
    alias="champion",
    version="0",
    uri="models:/modelo_falso@champion",
    features=("GrLivArea",),
    segundos_de_carga=0.0,
)


def _crudo(coherente: bool, motivo: str = "") -> dict[str, Any]:
    """Un resultado con la forma que devuelve `predecir_registros` de la biblioteca."""
    return {
        "SalePrice": 117930.89,
        "prediccion_log": 11.6779,
        "coherente": coherente,
        "motivo": motivo,
    }


def _cliente_con_resultados(
    monkeypatch: pytest.MonkeyPatch,
    resultados: Callable[[int], list[dict[str, Any]]],
) -> Iterator[TestClient]:
    """Cliente cuyo modelo y función de predicción están sustituidos.

    Sirve para ejercitar lo que el endpoint de lote **agrega** —marcar cada fila y
    contar el lote— sin depender del registro y sin tener que encontrar datos reales que
    produzcan una predicción incoherente, que con este modelo no existen.

    Args:
        monkeypatch: El parcheador de pytest.
        resultados: Dado el número de filas recibidas, los resultados crudos que la
            biblioteca devolvería.

    Yields:
        El cliente de prueba, ya con la dependencia del modelo sustituida.
    """

    def predecir_registros_falso(
        registros: list[dict[str, Any]], *, modelo: Any = None, estricto: bool = True
    ) -> list[dict[str, Any]]:
        return resultados(len(registros))

    monkeypatch.setattr(predicciones, "modelo_de_biblioteca", lambda servido: object())
    monkeypatch.setattr(
        predicciones, "predecir_registros_de_biblioteca", lambda: predecir_registros_falso
    )

    _limpiar_cachés()
    app = crear_app()
    app.dependency_overrides[obtener_modelo] = lambda: _MODELO_FALSO
    with TestClient(app) as cliente_de_prueba:
        yield cliente_de_prueba
    app.dependency_overrides.clear()
    _limpiar_cachés()


@pytest.fixture
def cliente_con_prediccion_falsa(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """La segunda fila del lote sale fuera de rango; las demás, bien."""
    yield from _cliente_con_resultados(
        monkeypatch,
        lambda cuantas: [
            _crudo(indice != 1, "" if indice != 1 else "fuera_de_rango")
            for indice in range(cuantas)
        ],
    )


@pytest.fixture
def cliente_con_prediccion_de_dos_motivos(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[TestClient]:
    """Toda fila falla dos comprobaciones a la vez, que la biblioteca une con coma."""
    yield from _cliente_con_resultados(
        monkeypatch,
        lambda cuantas: [_crudo(False, "nula, no_positiva") for _ in range(cuantas)],
    )
