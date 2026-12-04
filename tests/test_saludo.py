"""Pruebas del endpoint de ejemplo `POST /saludar`.

Ninguna necesita el Model Registry: la ruta no lo consulta, y por eso también se prueba
con el cliente apuntado a un registro inexistente.
"""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi.testclient import TestClient


class TestSaludar:
    """El caso feliz y la forma exacta de la respuesta."""

    def test_devuelve_el_saludo_con_el_nombre(self, cliente: TestClient) -> None:
        respuesta = cliente.post("/saludar", json={"name": "Danny"})
        assert respuesta.status_code == 200
        assert respuesta.json()["mensaje"] == "Hola Danny, un saludo"

    def test_recorta_los_espacios_del_nombre(self, cliente: TestClient) -> None:
        cuerpo = cliente.post("/saludar", json={"name": "  Danny  "}).json()
        assert cuerpo["mensaje"] == "Hola Danny, un saludo"

    def test_funciona_sin_registro(self, cliente_sin_registro: TestClient) -> None:
        """El ejemplo no depende de MLflow, así que responde 200 igual."""
        respuesta = cliente_sin_registro.post("/saludar", json={"name": "Danny"})
        assert respuesta.status_code == 200


class TestEstampaDeTiempo:
    """La estampa es parte del contrato: formato fijo, en UTC y del momento actual."""

    def test_formato_iso_8601_en_utc(self, cliente: TestClient) -> None:
        estampa = cliente.post("/saludar", json={"name": "Danny"}).json()["estampa_de_tiempo"]
        assert estampa.endswith("Z")
        assert len(estampa) == 20  # 2026-11-26T20:14:05Z, sin microsegundos
        assert datetime.fromisoformat(estampa).tzinfo is not None

    def test_corresponde_al_momento_de_la_peticion(self, cliente: TestClient) -> None:
        antes = datetime.now(UTC).replace(microsecond=0)
        estampa = cliente.post("/saludar", json={"name": "Danny"}).json()["estampa_de_tiempo"]
        despues = datetime.now(UTC)
        assert antes <= datetime.fromisoformat(estampa) <= despues


class TestEntradaInvalida:
    """Un cuerpo que no cumple el contrato debe fallar con 422, no con 500."""

    def test_sin_el_campo_name(self, cliente: TestClient) -> None:
        assert cliente.post("/saludar", json={}).status_code == 422

    def test_nombre_vacio(self, cliente: TestClient) -> None:
        assert cliente.post("/saludar", json={"name": ""}).status_code == 422

    def test_nombre_de_solo_espacios(self, cliente: TestClient) -> None:
        assert cliente.post("/saludar", json={"name": "   "}).status_code == 422

    def test_clave_en_espanol_no_se_acepta(self, cliente: TestClient) -> None:
        """El contrato HTTP es `name`; `nombre` es el nombre interno, no el público."""
        assert cliente.post("/saludar", json={"nombre": "Danny"}).status_code == 422

    def test_campo_extra_no_se_acepta(self, cliente: TestClient) -> None:
        respuesta = cliente.post("/saludar", json={"name": "Danny", "edad": 30})
        assert respuesta.status_code == 422

    def test_get_no_esta_permitido(self, cliente: TestClient) -> None:
        assert cliente.get("/saludar").status_code == 405


class TestDocumentacion:
    """La ruta debe aparecer en OpenAPI con `name` como clave del cuerpo."""

    def test_aparece_en_openapi(self, cliente: TestClient) -> None:
        esquema = cliente.get("/openapi.json").json()
        assert "/saludar" in esquema["paths"]
        propiedades = esquema["components"]["schemas"]["PeticionSaludo"]["properties"]
        assert set(propiedades) == {"name"}
