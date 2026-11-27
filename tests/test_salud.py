"""Pruebas de los endpoints de operación.

Las que dependen del Model Registry se saltan solas cuando no está disponible: un clon
recién hecho no tiene `mlflow.db`, y una suite que falle por eso no distingue entre
"el código está mal" y "falta el registro".
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


class TestSalud:
    """`/health` no debe depender de nada externo."""

    def test_responde_ok(self, cliente: TestClient) -> None:
        respuesta = cliente.get("/health")
        assert respuesta.status_code == 200
        cuerpo = respuesta.json()
        assert cuerpo["estado"] == "ok"
        assert cuerpo["servicio"] == "house_pricing_api"
        assert cuerpo["version"]

    def test_responde_ok_sin_registro(self, cliente_sin_registro: TestClient) -> None:
        """La prueba de vida sigue en verde aunque el registro no exista."""
        assert cliente_sin_registro.get("/health").status_code == 200

    def test_incluye_identificador_de_peticion(self, cliente: TestClient) -> None:
        respuesta = cliente.get("/health")
        assert respuesta.headers["X-Request-ID"]

    def test_respeta_el_identificador_del_cliente(self, cliente: TestClient) -> None:
        respuesta = cliente.get("/health", headers={"X-Request-ID": "abc123"})
        assert respuesta.headers["X-Request-ID"] == "abc123"


class TestPreparacion:
    """`/ready` sí depende del registro, y debe decirlo con 503."""

    def test_sin_registro_devuelve_503(self, cliente_sin_registro: TestClient) -> None:
        respuesta = cliente_sin_registro.get("/ready")
        assert respuesta.status_code == 503
        cuerpo = respuesta.json()
        assert cuerpo["estado"] == "no_listo"
        assert cuerpo["registro_alcanzable"] is False
        assert cuerpo["modelo"] is None
        assert cuerpo["detalle"]

    def test_con_registro_devuelve_el_modelo(
        self, cliente: TestClient, registro_disponible: bool
    ) -> None:
        if not registro_disponible:
            pytest.skip("el Model Registry no está disponible en este entorno")
        cuerpo = cliente.get("/ready").json()
        assert cuerpo["estado"] == "listo"
        assert cuerpo["registro_alcanzable"] is True
        assert cuerpo["modelo"]["alias"] == "champion"
        assert cuerpo["modelo"]["version"].isdigit()
        assert cuerpo["modelo"]["uri"] == "models:/house_pricing@champion"


class TestVersion:
    """`/version` debe identificar qué está corriendo, con o sin registro."""

    def test_reporta_servicio_y_dependencias(self, cliente: TestClient) -> None:
        cuerpo = cliente.get("/version").json()
        assert cuerpo["servicio"] == "house_pricing_api"
        assert cuerpo["python"].startswith("3.")
        assert set(cuerpo["dependencias"]) >= {"fastapi", "mlflow", "house_pricing"}

    def test_sin_registro_reporta_modelo_nulo(self, cliente_sin_registro: TestClient) -> None:
        respuesta = cliente_sin_registro.get("/version")
        assert respuesta.status_code == 200
        assert respuesta.json()["modelo"] is None


class TestDocumentacion:
    """El esquema de OpenAPI es parte del contrato del servicio."""

    def test_openapi_se_genera(self, cliente: TestClient) -> None:
        esquema = cliente.get("/openapi.json").json()
        assert esquema["info"]["title"] == "House Pricing API"
        assert set(esquema["paths"]) >= {"/health", "/ready", "/version"}
