"""Pruebas de `POST /api/v1/predict_one_row`.

Las que necesitan el Model Registry se saltan solas: un clon recién hecho no tiene
`mlflow.db`, y una suite que falle por eso no distingue entre "el código está mal" y
"falta el registro". Lo que no depende del registro —el contrato de entrada, los 422 y
la degradación a 503— corre siempre.

`FILA_CRUDA` es la primera fila real de `data/raw/test.csv` (Id 1461), copiada aquí a
propósito: la prueba no debe depender de que el repositorio de modelado esté presente
con sus datos crudos. Con el champion v1 esa fila vale 117 930.89 USD, cifra que no se
afirma como exacta porque mover el alias la cambiaría de forma legítima.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from app.columnas import NOMBRES_CRUDOS

RUTA = "/api/v1/predict_one_row"

#: Una vivienda real del test de Kaggle: 79 columnas más el `Id`, con los nulos que
#: trae el dataset (`Alley`, `MasVnrType`, `FireplaceQu`, `PoolQC`, `MiscFeature`).
FILA_CRUDA: dict[str, Any] = {
    "Id": 1461,
    "MSSubClass": 20.0,
    "MSZoning": "RH",
    "LotFrontage": 80.0,
    "LotArea": 11622.0,
    "Street": "Pave",
    "Alley": None,
    "LotShape": "Reg",
    "LandContour": "Lvl",
    "Utilities": "AllPub",
    "LotConfig": "Inside",
    "LandSlope": "Gtl",
    "Neighborhood": "NAmes",
    "Condition1": "Feedr",
    "Condition2": "Norm",
    "BldgType": "1Fam",
    "HouseStyle": "1Story",
    "OverallQual": 5.0,
    "OverallCond": 6.0,
    "YearBuilt": 1961.0,
    "YearRemodAdd": 1961.0,
    "RoofStyle": "Gable",
    "RoofMatl": "CompShg",
    "Exterior1st": "VinylSd",
    "Exterior2nd": "VinylSd",
    "MasVnrType": None,
    "MasVnrArea": 0.0,
    "ExterQual": "TA",
    "ExterCond": "TA",
    "Foundation": "CBlock",
    "BsmtQual": "TA",
    "BsmtCond": "TA",
    "BsmtExposure": "No",
    "BsmtFinType1": "Rec",
    "BsmtFinSF1": 468.0,
    "BsmtFinType2": "LwQ",
    "BsmtFinSF2": 144.0,
    "BsmtUnfSF": 270.0,
    "TotalBsmtSF": 882.0,
    "Heating": "GasA",
    "HeatingQC": "TA",
    "CentralAir": "Y",
    "Electrical": "SBrkr",
    "1stFlrSF": 896.0,
    "2ndFlrSF": 0.0,
    "LowQualFinSF": 0.0,
    "GrLivArea": 896.0,
    "BsmtFullBath": 0.0,
    "BsmtHalfBath": 0.0,
    "FullBath": 1.0,
    "HalfBath": 0.0,
    "BedroomAbvGr": 2.0,
    "KitchenAbvGr": 1.0,
    "KitchenQual": "TA",
    "TotRmsAbvGrd": 5.0,
    "Functional": "Typ",
    "Fireplaces": 0.0,
    "FireplaceQu": None,
    "GarageType": "Attchd",
    "GarageYrBlt": 1961.0,
    "GarageFinish": "Unf",
    "GarageCars": 1.0,
    "GarageArea": 730.0,
    "GarageQual": "TA",
    "GarageCond": "TA",
    "PavedDrive": "Y",
    "WoodDeckSF": 140.0,
    "OpenPorchSF": 0.0,
    "EnclosedPorch": 0.0,
    "3SsnPorch": 0.0,
    "ScreenPorch": 120.0,
    "PoolArea": 0.0,
    "PoolQC": None,
    "Fence": "MnPrv",
    "MiscFeature": None,
    "MiscVal": 0.0,
    "MoSold": 6.0,
    "YrSold": 2010.0,
    "SaleType": "WD",
    "SaleCondition": "Normal",
}

# Los límites de plausibilidad de la biblioteca, que el control de calidad aplica.
PRECIO_MINIMO = 10_000.0
PRECIO_MAXIMO = 1_500_000.0


def _sin(clave: str) -> dict[str, Any]:
    """La fila cruda sin una de sus claves, para probar el contrato."""
    return {k: v for k, v in FILA_CRUDA.items() if k != clave}


class TestContratoDeEntrada:
    """El cuerpo debe traer la fila completa. No necesita el registro: falla antes."""

    def test_la_fila_cruda_tiene_las_79_columnas_y_el_id(self) -> None:
        """Guarda de la propia prueba: si el fixture se desfasa, lo demás no significa."""
        assert set(FILA_CRUDA) == {*NOMBRES_CRUDOS, "Id"}
        assert len(NOMBRES_CRUDOS) == 79

    def test_falta_una_columna_es_422(self, cliente: TestClient) -> None:
        respuesta = cliente.post(RUTA, json=_sin("GrLivArea"))
        assert respuesta.status_code == 422

    def test_falta_una_columna_que_el_modelo_no_usa_tambien_es_422(
        self, cliente: TestClient
    ) -> None:
        """El contrato es la fila completa, aunque `PoolQC` no entre al modelo."""
        assert cliente.post(RUTA, json=_sin("PoolQC")).status_code == 422

    def test_una_clave_desconocida_es_422(self, cliente: TestClient) -> None:
        """`extra="forbid"`: una clave mal escrita se detecta aquí, no dentro del pipeline."""
        cuerpo = {**FILA_CRUDA, "GrLivAra": 896.0}
        assert cliente.post(RUTA, json=cuerpo).status_code == 422

    def test_cuerpo_vacio_es_422(self, cliente: TestClient) -> None:
        assert cliente.post(RUTA, json={}).status_code == 422

    def test_un_tipo_equivocado_es_422(self, cliente: TestClient) -> None:
        cuerpo = {**FILA_CRUDA, "GrLivArea": "ochocientos noventa y seis"}
        assert cliente.post(RUTA, json=cuerpo).status_code == 422

    def test_get_no_esta_permitido(self, cliente: TestClient) -> None:
        assert cliente.get(RUTA).status_code == 405

    def test_no_esta_montado_en_la_raiz(self, cliente: TestClient) -> None:
        """Las predicciones se versionan: la raíz no debe exponer este contrato."""
        assert cliente.post("/predict_one_row", json=FILA_CRUDA).status_code == 404


class TestFormaDelError:
    """Un 422 debe tener la forma que el API declara, no la de FastAPI por omisión.

    Estas pruebas existen por un defecto real: la ruta declaraba `RespuestaError` en su
    OpenAPI, pero sin un manejador de `RequestValidationError` el servicio contestaba
    con el `{"detail": [...]}` de FastAPI. Afirmar solo el código de estado no lo
    detectó, porque el 422 siempre fue el correcto; lo que no cuadraba era el cuerpo.
    """

    def test_el_cuerpo_tiene_las_tres_claves_del_contrato(self, cliente: TestClient) -> None:
        cuerpo = cliente.post(RUTA, json=_sin("GrLivArea")).json()
        assert set(cuerpo) == {"codigo", "mensaje", "detalle"}

    def test_el_codigo_es_estable(self, cliente: TestClient) -> None:
        """El cliente enruta por `codigo`, así que es parte del contrato."""
        cuerpo = cliente.post(RUTA, json=_sin("GrLivArea")).json()
        assert cuerpo["codigo"] == "entrada_invalida"

    def test_no_devuelve_la_forma_de_fastapi(self, cliente: TestClient) -> None:
        assert "detail" not in cliente.post(RUTA, json=_sin("GrLivArea")).json()

    def test_el_detalle_nombra_el_campo_que_falla(self, cliente: TestClient) -> None:
        cuerpo = cliente.post(RUTA, json=_sin("GrLivArea")).json()
        assert "GrLivArea" in cuerpo["detalle"]

    def test_el_detalle_no_repite_el_cuerpo_recibido(self, cliente: TestClient) -> None:
        """Pydantic trae la fila entera en `input`; devolverla es ruido, no diagnóstico."""
        cuerpo = cliente.post(RUTA, json=_sin("GrLivArea")).json()
        assert "RH" not in cuerpo["detalle"]
        assert "NAmes" not in cuerpo["detalle"]

    def test_el_detalle_de_un_cuerpo_vacio_esta_recortado(self, cliente: TestClient) -> None:
        """Un `{}` falla en las 79 columnas: el detalle no debe enumerarlas todas."""
        cuerpo = cliente.post(RUTA, json={}).json()
        assert "más" in cuerpo["detalle"]
        assert len(cuerpo["detalle"]) < 1_000

    def test_el_mismo_contrato_rige_en_la_ruta_de_ejemplo(self, cliente: TestClient) -> None:
        """La forma del error es del API, no de un endpoint."""
        respuesta = cliente.post("/saludar", json={})
        assert respuesta.status_code == 422
        assert set(respuesta.json()) == {"codigo", "mensaje", "detalle"}

    def test_lo_que_devuelve_coincide_con_lo_que_declara(self, cliente: TestClient) -> None:
        """El OpenAPI dice `RespuestaError` para el 422; esto lo comprueba de verdad."""
        esquema = cliente.get("/openapi.json").json()
        declarado = esquema["paths"][RUTA]["post"]["responses"]["422"]["content"][
            "application/json"
        ]["schema"]["$ref"]
        assert declarado.endswith("/RespuestaError")

        propiedades = set(esquema["components"]["schemas"]["RespuestaError"]["properties"])
        assert propiedades == set(cliente.post(RUTA, json=_sin("GrLivArea")).json())


class TestSinRegistro:
    """Si MLflow no responde, el endpoint debe degradarse con 503, no reventar."""

    def test_devuelve_503(self, cliente_sin_registro: TestClient) -> None:
        respuesta = cliente_sin_registro.post(RUTA, json=FILA_CRUDA)
        assert respuesta.status_code == 503
        cuerpo = respuesta.json()
        assert cuerpo["codigo"] in {"registro_no_alcanzable", "biblioteca_no_disponible"}
        assert cuerpo["detalle"]

    def test_el_503_tiene_prioridad_sobre_el_422(self, cliente_sin_registro: TestClient) -> None:
        """FastAPI resuelve `Depends` antes de validar el cuerpo, así que con el registro
        caído incluso un cuerpo vacío responde 503 y no 422.

        Es el orden deseable: «el servicio no puede predecir ahora» es más accionable
        para el cliente que «además tu cuerpo está mal», y le dice que reintente en vez
        de ponerse a corregir el JSON. Con el registro en pie, el mismo cuerpo da 422
        (ver `TestContratoDeEntrada`).
        """
        assert cliente_sin_registro.post(RUTA, json={}).status_code == 503


class TestPrediccion:
    """El caso feliz. Necesita el registro."""

    @pytest.fixture
    def respuesta(self, cliente: TestClient, registro_disponible: bool) -> dict[str, Any]:
        if not registro_disponible:
            pytest.skip("el Model Registry no está disponible en este entorno")
        resultado = cliente.post(RUTA, json=FILA_CRUDA)
        assert resultado.status_code == 200, resultado.text
        return dict(resultado.json())

    def test_devuelve_las_cuatro_claves(self, respuesta: dict[str, Any]) -> None:
        assert set(respuesta) == {"uuid", "Id", "SalePrice", "timestamp"}

    def test_el_precio_es_plausible(self, respuesta: dict[str, Any]) -> None:
        precio = respuesta["SalePrice"]
        assert isinstance(precio, float)
        assert PRECIO_MINIMO < precio < PRECIO_MAXIMO

    def test_el_precio_viene_redondeado_a_centavos(self, respuesta: dict[str, Any]) -> None:
        assert respuesta["SalePrice"] == round(respuesta["SalePrice"], 2)

    def test_devuelve_el_id_que_se_mando(self, respuesta: dict[str, Any]) -> None:
        assert respuesta["Id"] == 1461

    def test_el_uuid_es_valido(self, respuesta: dict[str, Any]) -> None:
        assert UUID(respuesta["uuid"]).version == 4

    def test_la_estampa_es_iso_8601_en_utc(self, respuesta: dict[str, Any]) -> None:
        estampa = respuesta["timestamp"]
        assert estampa.endswith("Z")
        assert len(estampa) == 20  # 2026-11-26T20:08:34Z, sin microsegundos
        momento = datetime.fromisoformat(estampa)
        assert momento.tzinfo is not None
        assert abs((datetime.now(UTC) - momento).total_seconds()) < 120

    def test_sin_id_lo_devuelve_nulo(self, cliente: TestClient, registro_disponible: bool) -> None:
        if not registro_disponible:
            pytest.skip("el Model Registry no está disponible en este entorno")
        cuerpo = cliente.post(RUTA, json=_sin("Id")).json()
        assert cuerpo["Id"] is None
        assert cuerpo["SalePrice"] > PRECIO_MINIMO

    def test_cada_llamada_trae_un_uuid_distinto(
        self, cliente: TestClient, registro_disponible: bool
    ) -> None:
        if not registro_disponible:
            pytest.skip("el Model Registry no está disponible en este entorno")
        primera = cliente.post(RUTA, json=FILA_CRUDA).json()
        segunda = cliente.post(RUTA, json=FILA_CRUDA).json()
        assert primera["uuid"] != segunda["uuid"]
        # La misma vivienda debe valer lo mismo: el modelo es determinista.
        assert primera["SalePrice"] == segunda["SalePrice"]

    def test_los_nulos_del_dataset_no_son_un_error(self, respuesta: dict[str, Any]) -> None:
        """`Alley`, `MasVnrType`, `FireplaceQu`, `PoolQC` y `MiscFeature` vienen nulos."""
        assert respuesta["SalePrice"] > PRECIO_MINIMO


class TestFiltradoDeColumnas:
    """Lo que el encargo pide: el API recibe las 79 y el pipeline se queda con las suyas."""

    def test_las_features_del_modelo_estan_declaradas(
        self, cliente: TestClient, registro_disponible: bool
    ) -> None:
        """Guarda contra desincronización: si un champion nuevo pide una columna que
        este API no declara, esta prueba falla antes de que lo haga un cliente."""
        if not registro_disponible:
            pytest.skip("el Model Registry no está disponible en este entorno")
        from app.dependencias import cargar_modelo

        features = set(cargar_modelo().features)
        assert features <= set(NOMBRES_CRUDOS), features - set(NOMBRES_CRUDOS)

    def test_el_modelo_usa_menos_columnas_de_las_que_recibe(
        self, cliente: TestClient, registro_disponible: bool
    ) -> None:
        """Si el modelo usara las 79, el filtrado no estaría demostrando nada."""
        if not registro_disponible:
            pytest.skip("el Model Registry no está disponible en este entorno")
        from app.dependencias import cargar_modelo

        assert len(cargar_modelo().features) < len(NOMBRES_CRUDOS)


class TestDocumentacion:
    """El esquema de OpenAPI es parte del contrato del servicio."""

    def test_la_ruta_aparece_bajo_el_prefijo(self, cliente: TestClient) -> None:
        esquema = cliente.get("/openapi.json").json()
        assert RUTA in esquema["paths"]
        assert "post" in esquema["paths"][RUTA]

    def test_el_esquema_declara_las_79_columnas_y_el_id(self, cliente: TestClient) -> None:
        esquema = cliente.get("/openapi.json").json()
        propiedades = esquema["components"]["schemas"]["PeticionPrediccion"]["properties"]
        assert set(propiedades) == {*NOMBRES_CRUDOS, "Id"}

    def test_las_columnas_con_nombre_de_digito_conservan_su_nombre(
        self, cliente: TestClient
    ) -> None:
        """`1stFlrSF` y compañía no son identificadores de Python, pero sí claves JSON."""
        esquema = cliente.get("/openapi.json").json()
        propiedades = esquema["components"]["schemas"]["PeticionPrediccion"]["properties"]
        assert {"1stFlrSF", "2ndFlrSF", "3SsnPorch"} <= set(propiedades)

    def test_cada_columna_lleva_descripcion(self, cliente: TestClient) -> None:
        esquema = cliente.get("/openapi.json").json()
        propiedades = esquema["components"]["schemas"]["PeticionPrediccion"]["properties"]
        sin_descripcion = [
            nombre for nombre, campo in propiedades.items() if not campo.get("description")
        ]
        assert not sin_descripcion

    def test_el_id_es_el_unico_campo_opcional(self, cliente: TestClient) -> None:
        esquema = cliente.get("/openapi.json").json()
        requeridos = set(esquema["components"]["schemas"]["PeticionPrediccion"]["required"])
        assert requeridos == set(NOMBRES_CRUDOS)
