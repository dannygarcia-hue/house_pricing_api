"""Pruebas de `POST /api/v1/predict_one_row` y `POST /api/v1/predict_multiple_rows`.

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
from app.configuracion import obtener_configuracion

RUTA = "/api/v1/predict_one_row"
RUTA_LOTE = "/api/v1/predict_multiple_rows"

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


def _lote(cuantas: int) -> dict[str, Any]:
    """Un lote de `cuantas` copias de la fila cruda, con `Id` correlativo.

    Las filas son la misma vivienda: lo que se prueba es el contrato del lote y el
    recuento, no la variedad de los datos. El `Id` cambia para poder comprobar que cada
    resultado vuelve emparejado con su fila.
    """
    return {"rows": [{**FILA_CRUDA, "Id": 1461 + i} for i in range(cuantas)]}


class TestContratoDelLote:
    """El cuerpo es un objeto con `rows`, y la entrada es todo o nada."""

    def test_el_cuerpo_no_puede_ser_un_arreglo_pelado(self, cliente: TestClient) -> None:
        """El contrato es un objeto, para poder crecer sin cambiar de forma."""
        assert cliente.post(RUTA_LOTE, json=[FILA_CRUDA]).status_code == 422

    def test_la_lista_vacia_es_422(self, cliente: TestClient) -> None:
        """Un lote sin filas no es un lote: la biblioteca tampoco lo acepta."""
        assert cliente.post(RUTA_LOTE, json={"rows": []}).status_code == 422

    def test_una_clave_de_mas_en_la_raiz_es_422(self, cliente: TestClient) -> None:
        """`extra="forbid"`: `{"rows": [...], "modo": "rapido"}` no se acepta en silencio."""
        cuerpo = {**_lote(1), "modo": "rapido"}
        assert cliente.post(RUTA_LOTE, json=cuerpo).status_code == 422

    def test_una_fila_mala_rechaza_el_lote_entero(self, cliente: TestClient) -> None:
        """Todo o nada: no se predice ninguna de las tres."""
        cuerpo = _lote(3)
        del cuerpo["rows"][1]["GrLivArea"]
        respuesta = cliente.post(RUTA_LOTE, json=cuerpo)
        assert respuesta.status_code == 422
        assert "resultados" not in respuesta.json()

    def test_el_detalle_nombra_el_indice_de_la_fila_mala(self, cliente: TestClient) -> None:
        """Sin el índice, el cliente no sabe cuál de las 500 filas corregir."""
        cuerpo = _lote(3)
        del cuerpo["rows"][1]["GrLivArea"]
        detalle = cliente.post(RUTA_LOTE, json=cuerpo).json()["detalle"]
        assert "rows.1.GrLivArea" in detalle

    def test_el_error_tiene_la_forma_del_api(self, cliente: TestClient) -> None:
        cuerpo = cliente.post(RUTA_LOTE, json={"rows": []}).json()
        assert set(cuerpo) == {"codigo", "mensaje", "detalle"}
        assert cuerpo["codigo"] == "entrada_invalida"

    def test_una_clave_desconocida_en_una_fila_es_422(self, cliente: TestClient) -> None:
        cuerpo = {"rows": [{**FILA_CRUDA, "GrLivAra": 896.0}]}
        assert cliente.post(RUTA_LOTE, json=cuerpo).status_code == 422

    def test_get_no_esta_permitido(self, cliente: TestClient) -> None:
        assert cliente.get(RUTA_LOTE).status_code == 405

    def test_no_esta_montado_en_la_raiz(self, cliente: TestClient) -> None:
        assert cliente.post("/predict_multiple_rows", json=_lote(1)).status_code == 404


class TestLimiteDelLote:
    """La cota de filas por petición, que existe porque el API no tiene límite de tasa."""

    def test_el_maximo_por_defecto_son_500(self) -> None:
        obtener_configuracion.cache_clear()
        try:
            assert obtener_configuracion().maximo_de_filas == 500
        finally:
            obtener_configuracion.cache_clear()

    def test_pasarse_del_maximo_es_422_con_su_propio_codigo(
        self, cliente_con_maximo_de_dos: TestClient
    ) -> None:
        """El `codigo` distingue este caso de una fila mal formada."""
        respuesta = cliente_con_maximo_de_dos.post(RUTA_LOTE, json=_lote(3))
        assert respuesta.status_code == 422
        cuerpo = respuesta.json()
        assert cuerpo["codigo"] == "lote_demasiado_grande"
        assert "3" in cuerpo["detalle"] and "2" in cuerpo["detalle"]

    def test_justo_en_el_maximo_se_acepta(
        self, cliente_con_maximo_de_dos: TestClient, registro_disponible: bool
    ) -> None:
        """La cota es inclusiva: 2 filas con máximo 2 debe pasar."""
        if not registro_disponible:
            pytest.skip("requiere el Model Registry")
        assert cliente_con_maximo_de_dos.post(RUTA_LOTE, json=_lote(2)).status_code == 200

    def test_un_maximo_invalido_no_desactiva_el_limite(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`MAXIMO_DE_FILAS=cero` no debe dejar el servicio sin cota."""
        monkeypatch.setenv("MAXIMO_DE_FILAS", "cero")
        obtener_configuracion.cache_clear()
        try:
            assert obtener_configuracion().maximo_de_filas == 500
        finally:
            obtener_configuracion.cache_clear()

    def test_un_maximo_de_cero_se_descarta(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Un máximo de 0 haría el endpoint inservible: se ignora."""
        monkeypatch.setenv("MAXIMO_DE_FILAS", "0")
        obtener_configuracion.cache_clear()
        try:
            assert obtener_configuracion().maximo_de_filas == 500
        finally:
            obtener_configuracion.cache_clear()


class TestPrediccionDeLote:
    """El camino feliz. Necesita el registro."""

    @pytest.fixture
    def respuesta(self, cliente: TestClient, registro_disponible: bool) -> dict[str, Any]:
        if not registro_disponible:
            pytest.skip("requiere el Model Registry")
        respuesta = cliente.post(RUTA_LOTE, json=_lote(3))
        assert respuesta.status_code == 200, respuesta.text
        return respuesta.json()

    def test_devuelve_un_resultado_por_fila(self, respuesta: dict[str, Any]) -> None:
        assert len(respuesta["resultados"]) == 3

    def test_los_indices_van_en_orden_desde_cero(self, respuesta: dict[str, Any]) -> None:
        """El orden es parte del contrato: el cliente empareja por posición."""
        assert [r["indice"] for r in respuesta["resultados"]] == [0, 1, 2]

    def test_cada_fila_vuelve_con_su_id(self, respuesta: dict[str, Any]) -> None:
        assert [r["Id"] for r in respuesta["resultados"]] == [1461, 1462, 1463]

    def test_todos_los_precios_son_plausibles(self, respuesta: dict[str, Any]) -> None:
        for resultado in respuesta["resultados"]:
            assert PRECIO_MINIMO <= resultado["SalePrice"] <= PRECIO_MAXIMO

    def test_una_fila_coherente_no_trae_motivo(self, respuesta: dict[str, Any]) -> None:
        """`SalePrice` y `motivo` son mutuamente excluyentes."""
        for resultado in respuesta["resultados"]:
            assert resultado["motivo"] is None

    def test_el_resumen_cuadra_con_los_resultados(self, respuesta: dict[str, Any]) -> None:
        resumen = respuesta["resumen"]
        assert resumen == {"recibidas": 3, "coherentes": 3, "incoherentes": 0, "motivos": {}}

    def test_el_uuid_es_del_lote_y_es_valido(self, respuesta: dict[str, Any]) -> None:
        assert UUID(respuesta["uuid"])

    def test_la_estampa_es_iso_8601_en_utc(self, respuesta: dict[str, Any]) -> None:
        estampa = respuesta["timestamp"]
        assert estampa.endswith("Z")
        assert datetime.strptime(estampa, "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=UTC
        ) <= datetime.now(UTC)

    def test_un_lote_de_una_fila_funciona(
        self, cliente: TestClient, registro_disponible: bool
    ) -> None:
        if not registro_disponible:
            pytest.skip("requiere el Model Registry")
        respuesta = cliente.post(RUTA_LOTE, json=_lote(1))
        assert respuesta.status_code == 200
        assert len(respuesta.json()["resultados"]) == 1

    def test_da_el_mismo_precio_que_el_endpoint_de_una_fila(
        self, cliente: TestClient, registro_disponible: bool
    ) -> None:
        """Dos caminos al mismo modelo no pueden dar dos precios para la misma vivienda."""
        if not registro_disponible:
            pytest.skip("requiere el Model Registry")
        una = cliente.post(RUTA, json=FILA_CRUDA).json()["SalePrice"]
        lote = cliente.post(RUTA_LOTE, json={"rows": [FILA_CRUDA]}).json()
        assert lote["resultados"][0]["SalePrice"] == una

    def test_sin_id_el_resultado_lo_devuelve_nulo(
        self, cliente: TestClient, registro_disponible: bool
    ) -> None:
        """Sin `Id`, el `indice` es la única forma de volver a la fila original."""
        if not registro_disponible:
            pytest.skip("requiere el Model Registry")
        respuesta = cliente.post(RUTA_LOTE, json={"rows": [_sin("Id")]}).json()
        assert respuesta["resultados"][0]["Id"] is None
        assert respuesta["resultados"][0]["indice"] == 0


class TestCalidadPorFila:
    """Una predicción incoherente marca su fila y no invalida las demás.

    Los datos reales no producen predicciones fuera de rango, así que el caso se fuerza
    sustituyendo la función de la biblioteca. Sin esto, la rama que distingue una fila
    coherente de una que no lo es no se ejecutaría nunca en la suite, que es justo la
    lógica que este endpoint agrega. No necesita el registro: el modelo se sustituye.
    """

    def test_la_fila_mala_vuelve_sin_precio_y_con_motivo(
        self, cliente_con_prediccion_falsa: TestClient
    ) -> None:
        resultados = cliente_con_prediccion_falsa.post(RUTA_LOTE, json=_lote(3)).json()[
            "resultados"
        ]
        assert resultados[1]["SalePrice"] is None
        assert resultados[1]["motivo"] == "fuera_de_rango"

    def test_las_filas_buenas_conservan_su_precio(
        self, cliente_con_prediccion_falsa: TestClient
    ) -> None:
        """Lo que justifica `estricto=False`: no se descartan las predicciones buenas."""
        resultados = cliente_con_prediccion_falsa.post(RUTA_LOTE, json=_lote(3)).json()[
            "resultados"
        ]
        assert resultados[0]["SalePrice"] == 117930.89
        assert resultados[2]["SalePrice"] == 117930.89
        assert resultados[0]["motivo"] is None

    def test_el_lote_sigue_siendo_200(self, cliente_con_prediccion_falsa: TestClient) -> None:
        """Un 200 significa "el lote se procesó", no "todas las filas salieron bien"."""
        assert cliente_con_prediccion_falsa.post(RUTA_LOTE, json=_lote(3)).status_code == 200

    def test_el_resumen_cuenta_las_incoherentes(
        self, cliente_con_prediccion_falsa: TestClient
    ) -> None:
        resumen = cliente_con_prediccion_falsa.post(RUTA_LOTE, json=_lote(3)).json()["resumen"]
        assert resumen["recibidas"] == 3
        assert resumen["coherentes"] == 2
        assert resumen["incoherentes"] == 1

    def test_el_resumen_desglosa_los_motivos(
        self, cliente_con_prediccion_falsa: TestClient
    ) -> None:
        resumen = cliente_con_prediccion_falsa.post(RUTA_LOTE, json=_lote(3)).json()["resumen"]
        assert resumen["motivos"] == {"fuera_de_rango": 1}

    def test_una_fila_con_dos_motivos_cuenta_en_los_dos(
        self, cliente_con_prediccion_de_dos_motivos: TestClient
    ) -> None:
        """`motivo` llega como "nula, no_positiva": el recuento debe separarlos."""
        cuerpo = cliente_con_prediccion_de_dos_motivos.post(RUTA_LOTE, json=_lote(1)).json()
        assert cuerpo["resumen"]["motivos"] == {"nula": 1, "no_positiva": 1}
        assert cuerpo["resumen"]["incoherentes"] == 1
        assert cuerpo["resultados"][0]["motivo"] == "nula, no_positiva"


class TestDocumentacionDelLote:
    """Lo que el OpenAPI declara tiene que ser lo que la ruta hace."""

    def test_la_ruta_aparece_bajo_el_prefijo(self, cliente: TestClient) -> None:
        assert RUTA_LOTE in cliente.get("/openapi.json").json()["paths"]

    def test_el_lote_reutiliza_el_esquema_de_una_fila(self, cliente: TestClient) -> None:
        """Si el contrato de una vivienda se escribiera dos veces, se desincronizaría."""
        esquema = cliente.get("/openapi.json").json()
        rows = esquema["components"]["schemas"]["PeticionLote"]["properties"]["rows"]
        assert rows["items"]["$ref"].endswith("/PeticionPrediccion")

    def test_declara_la_forma_de_error_del_api(self, cliente: TestClient) -> None:
        esquema = cliente.get("/openapi.json").json()
        for codigo in ("422", "500", "503"):
            referencia = esquema["paths"][RUTA_LOTE]["post"]["responses"][codigo]["content"][
                "application/json"
            ]["schema"]["$ref"]
            assert referencia.endswith("/RespuestaError")

    def test_el_precio_del_resultado_admite_nulo(self, cliente: TestClient) -> None:
        """Un cliente que lea el esquema debe saber que puede venir sin precio."""
        esquema = cliente.get("/openapi.json").json()
        precio = esquema["components"]["schemas"]["ResultadoDeFila"]["properties"]["SalePrice"]
        assert {"type": "null"} in precio["anyOf"]
