"""Las 79 columnas crudas del dataset de Ames, que son el contrato de entrada del API.

El endpoint de predicción recibe la **fila cruda completa**, igual que viene de
`data/raw/test.csv`, y el pipeline del modelo se queda solo con las columnas que
necesita. Por eso aquí están las 79 y no las 30 que el modelo usa: el filtrado lo hace
`house_pricing.modeling.predict.validar_entrada`, no el esquema del API.

**Por qué la tabla está escrita aquí y no se lee de un archivo.** Las dos fuentes
posibles —`data/raw/test.csv` y `data/processed/features_seleccionadas.yaml`— viven en
el repositorio de modelado, que es una carpeta hermana en desarrollo y no existe dentro
de un contenedor. Un esquema que dependiera de ellas se rompería al desplegar. El
dataset de Ames, en cambio, es un conjunto público y cerrado: sus columnas no cambian.

Lo que sí se consulta en caliente es **qué columnas necesita el modelo**, que sale de la
firma del modelo registrado en MLflow (ver `app.dependencias`). Así, si se promueve un
champion ajustado con otras features, el servicio usa las nuevas sin tocar código. La
prueba `test_las_features_del_modelo_estan_declaradas` vigila que ese subconjunto siga
cabiendo en estas 79.

Los tipos salen de los datos, no de una suposición: las 36 numéricas son enteras en el
CSV, pero se declaran como `float` porque es lo que declara la firma del modelo
(`double`) y lo que el pipeline vio al ajustarse. Las descripciones son traducción del
diccionario oficial `data/raw/data_description.txt`.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ColumnaCruda:
    """Una columna del dataset crudo, tal como el API la recibe.

    Attributes:
        nombre: El nombre exacto del CSV. Tres empiezan por dígito (`1stFlrSF`,
            `2ndFlrSF`, `3SsnPorch`) y no son identificadores válidos de Python, así que
            el esquema se genera con `pydantic.create_model` en vez de declararse con
            `class`.
        numerica: `True` si el valor es un número, `False` si es texto categórico.
        descripcion: Qué mide la columna, para el esquema de OpenAPI.
    """

    nombre: str
    numerica: bool
    descripcion: str


def _n(nombre: str, descripcion: str) -> ColumnaCruda:
    """Declara una columna numérica."""
    return ColumnaCruda(nombre=nombre, numerica=True, descripcion=descripcion)


def _c(nombre: str, descripcion: str) -> ColumnaCruda:
    """Declara una columna categórica (texto)."""
    return ColumnaCruda(nombre=nombre, numerica=False, descripcion=descripcion)


#: Las 79 columnas crudas, en el orden del CSV, para que quien copie una fila del
#: dataset encuentre el mismo orden en `/docs`. `Id` no está aquí: no describe la
#: vivienda, se declara aparte en el esquema y es opcional.
COLUMNAS_CRUDAS: tuple[ColumnaCruda, ...] = (
    _n("MSSubClass", "Tipo de vivienda involucrada en la venta"),
    _c("MSZoning", "Clasificación general de zonificación"),
    _n("LotFrontage", "Pies lineales de calle que colindan con la propiedad"),
    _n("LotArea", "Tamaño del lote en pies cuadrados"),
    _c("Street", "Tipo de acceso vial a la propiedad"),
    _c("Alley", "Tipo de acceso por callejón. Nulo cuando no hay callejón"),
    _c("LotShape", "Forma general de la propiedad"),
    _c("LandContour", "Planitud del terreno"),
    _c("Utilities", "Tipo de servicios públicos disponibles"),
    _c("LotConfig", "Configuración del lote"),
    _c("LandSlope", "Pendiente del terreno"),
    _c("Neighborhood", "Ubicación física dentro de los límites de la ciudad de Ames"),
    _c("Condition1", "Proximidad a vías o condiciones del entorno"),
    _c("Condition2", "Segunda proximidad, cuando hay más de una"),
    _c("BldgType", "Tipo de edificación"),
    _c("HouseStyle", "Estilo de la vivienda"),
    _n("OverallQual", "Calidad general de materiales y acabados, de 1 a 10"),
    _n("OverallCond", "Condición general de la vivienda, de 1 a 10"),
    _n("YearBuilt", "Año de construcción original"),
    _n("YearRemodAdd", "Año de remodelación, igual al de construcción si no hubo"),
    _c("RoofStyle", "Tipo de techo"),
    _c("RoofMatl", "Material del techo"),
    _c("Exterior1st", "Revestimiento exterior de la casa"),
    _c("Exterior2nd", "Segundo revestimiento exterior, cuando hay más de un material"),
    _c("MasVnrType", "Tipo de revestimiento de mampostería. Nulo cuando no hay"),
    _n("MasVnrArea", "Área de revestimiento de mampostería en pies cuadrados"),
    _c("ExterQual", "Calidad del material exterior"),
    _c("ExterCond", "Condición actual del material exterior"),
    _c("Foundation", "Tipo de cimentación"),
    _c("BsmtQual", "Altura del sótano. Nulo cuando no hay sótano"),
    _c("BsmtCond", "Condición general del sótano. Nulo cuando no hay sótano"),
    _c("BsmtExposure", "Muros del sótano a nivel de jardín o con salida"),
    _c("BsmtFinType1", "Calidad del área terminada del sótano"),
    _n("BsmtFinSF1", "Pies cuadrados terminados de tipo 1 en el sótano"),
    _c("BsmtFinType2", "Calidad de la segunda área terminada del sótano"),
    _n("BsmtFinSF2", "Pies cuadrados terminados de tipo 2 en el sótano"),
    _n("BsmtUnfSF", "Pies cuadrados sin terminar del sótano"),
    _n("TotalBsmtSF", "Pies cuadrados totales del sótano"),
    _c("Heating", "Tipo de calefacción"),
    _c("HeatingQC", "Calidad y condición de la calefacción"),
    _c("CentralAir", "Aire acondicionado central: Y o N"),
    _c("Electrical", "Sistema eléctrico"),
    _n("1stFlrSF", "Pies cuadrados del primer piso"),
    _n("2ndFlrSF", "Pies cuadrados del segundo piso"),
    _n("LowQualFinSF", "Pies cuadrados terminados de baja calidad, todos los pisos"),
    _n("GrLivArea", "Área habitable sobre el nivel del suelo, en pies cuadrados"),
    _n("BsmtFullBath", "Baños completos en el sótano"),
    _n("BsmtHalfBath", "Medios baños en el sótano"),
    _n("FullBath", "Baños completos sobre el nivel del suelo"),
    _n("HalfBath", "Medios baños sobre el nivel del suelo"),
    _n("BedroomAbvGr", "Dormitorios sobre el nivel del suelo, sin contar el sótano"),
    _n("KitchenAbvGr", "Cocinas sobre el nivel del suelo"),
    _c("KitchenQual", "Calidad de la cocina"),
    _n("TotRmsAbvGrd", "Habitaciones sobre el nivel del suelo, sin contar baños"),
    _c("Functional", "Funcionalidad de la vivienda; se asume típica salvo deducciones"),
    _n("Fireplaces", "Número de chimeneas"),
    _c("FireplaceQu", "Calidad de la chimenea. Nulo cuando no hay chimenea"),
    _c("GarageType", "Ubicación del garaje. Nulo cuando no hay garaje"),
    _n("GarageYrBlt", "Año en que se construyó el garaje"),
    _c("GarageFinish", "Acabado interior del garaje"),
    _n("GarageCars", "Capacidad del garaje en número de autos"),
    _n("GarageArea", "Tamaño del garaje en pies cuadrados"),
    _c("GarageQual", "Calidad del garaje"),
    _c("GarageCond", "Condición del garaje"),
    _c("PavedDrive", "Entrada pavimentada"),
    _n("WoodDeckSF", "Área de terraza de madera en pies cuadrados"),
    _n("OpenPorchSF", "Área de porche abierto en pies cuadrados"),
    _n("EnclosedPorch", "Área de porche cerrado en pies cuadrados"),
    _n("3SsnPorch", "Área de porche de tres estaciones en pies cuadrados"),
    _n("ScreenPorch", "Área de porche con mosquitero en pies cuadrados"),
    _n("PoolArea", "Área de la piscina en pies cuadrados"),
    _c("PoolQC", "Calidad de la piscina. Nulo cuando no hay piscina"),
    _c("Fence", "Calidad de la cerca. Nulo cuando no hay cerca"),
    _c("MiscFeature", "Característica adicional no cubierta por otras columnas"),
    _n("MiscVal", "Valor en dólares de la característica adicional"),
    _n("MoSold", "Mes de venta, de 1 a 12"),
    _n("YrSold", "Año de venta"),
    _c("SaleType", "Tipo de venta"),
    _c("SaleCondition", "Condición de la venta"),
)

#: Nombre de la columna identificadora del dataset. No describe la vivienda y el modelo
#: no la usa; el API la acepta de forma opcional y la devuelve para que el cliente pueda
#: casar la petición con su respuesta.
COLUMNA_ID = "Id"

#: Los nombres de las 79, en el orden del CSV.
NOMBRES_CRUDOS: tuple[str, ...] = tuple(columna.nombre for columna in COLUMNAS_CRUDAS)
