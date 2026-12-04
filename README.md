# house_pricing_api

Servicio HTTP que expone en línea el modelo de predicción de precios de vivienda
entrenado en [house_pricing](https://github.com/dannygarcia-hue/house_pricing).

**Estado:** funcional. El servicio levanta, expone sus endpoints de operación
(`/health`, `/ready`, `/version`), su documentación OpenAPI y dos endpoints de
predicción: **`POST /api/v1/predict_one_row`** para una vivienda y **`POST
/api/v1/predict_multiple_rows`** para un lote, los dos a partir de la fila cruda del
dataset de Ames.

## Cómo obtiene el modelo

El modelo no vive en este repositorio ni se copia a la imagen. Se carga del **Model
Registry de MLflow por alias**:

```
models:/house_pricing@champion
```

Esto tiene una consecuencia operativa concreta: **promover un challenger a champion es
mover un alias en el registro**, sin editar código, sin reconstruir la imagen y sin
redesplegar el servicio. Basta reiniciar el proceso —o esperar a que caduque su caché—
para que empiece a servir la versión nueva.

La validación de entrada y el control de calidad de las predicciones se importan del
paquete `house_pricing`, no se reimplementan aquí. El contrato de la biblioteca es el
mismo que ya usan el script de consola y las pruebas de ese proyecto.

---

## Requisitos previos

1. **Python 3.11** en un entorno conda. Por ahora se reutiliza `env_house_pricing`,
   que ya trae FastAPI, uvicorn y MLflow (llegaron con `mlflow`).
2. **El repositorio `house_pricing` como carpeta hermana** de este:

   ```
   Clase_Cloud/
   ├── house_pricing/        <- proyecto de modelado
   └── house_pricing_api/    <- este repositorio
   ```

3. **El registro de MLflow ya construido.** El archivo `house_pricing/mlflow.db` no está
   versionado: lo genera el notebook de modelado. Si no existe, hay que reconstruirlo:

   ```bash
   cd ../house_pricing
   conda run -n env_house_pricing --no-capture-output jupyter nbconvert \
     --to notebook --execute --inplace notebooks/4.0-dg-modelado.ipynb
   ```

   Son unos 10 minutos. El detalle está en el README y en `DOCKER.md` de ese repositorio.

---

## Puesta en marcha

```bash
# 1. Entorno
conda activate env_house_pricing

# 2. Dependencias (incluye el paquete del proyecto de modelado, en modo editable)
pip install -r requirements.txt
pip install -e ../house_pricing

# 3. Configuración: solo si hace falta cambiar algún valor por defecto
cp .env.ejemplo .env

# 4. Levantar el servicio
uvicorn app.main:app --reload --port 8000
```

O con los atajos del Makefile: `make instalar`, `make servir`, `make ayuda`.

> **Importante:** ejecutar siempre con el entorno activado. Invocar directamente el
> `python.exe` del entorno mata el proceso sin excepción de Python en cuanto
> scikit-learn toca BLAS. Desde terminal, la forma segura es
> `conda run -n env_house_pricing --no-capture-output <comando>`.

### Comprobar que quedó bien

```bash
curl http://localhost:8000/health
curl http://localhost:8000/ready
curl http://localhost:8000/version
```

La documentación interactiva queda en <http://localhost:8000/docs> y el esquema en
<http://localhost:8000/openapi.json>.

> La **primera** llamada a `/ready` tarda unos 7 segundos: ahí se importa MLflow y se
> abre la base del registro. Las siguientes bajan a decenas de milisegundos. Es el
> argumento para poner `CARGAR_MODELO_AL_INICIO=true` en producción y pagar ese costo
> —más los ~4 s de deserializar el modelo— durante el arranque, no en la cara del
> primer cliente.

---

## Endpoints

| Método | Ruta | Qué hace |
|---|---|---|
| GET | `/health` | Prueba de vida. No consulta nada externo: responde 200 mientras el proceso esté en pie. |
| GET | `/ready` | Prueba de preparación. Consulta el registro y devuelve **503** si el alias no resuelve. |
| GET | `/version` | Versión del servicio, de Python, de las dependencias que importan y del modelo servido. |
| GET | `/docs` · `/openapi.json` | Documentación y esquema, generados por FastAPI. |
| POST | `/api/v1/predict_one_row` | Predice el precio de **una** vivienda. Cuerpo: la fila cruda con sus 79 columnas. |
| POST | `/api/v1/predict_multiple_rows` | Predice un **lote**. Cuerpo: `{"rows": [...]}`, hasta 500 filas. |
| POST | `/saludar` | Ejemplo de ruta. No toca el modelo ni el registro, así que funciona en un clon recién hecho. |

### Predecir

El cuerpo es la fila cruda **completa**, igual que viene de `data/raw/test.csv`: las 79
columnas más un `Id` opcional. Un valor puede ir en `null` cuando el dato no existe —el
pipeline lo imputa—, pero la clave tiene que estar. De esas 79 columnas el modelo usa
30: el resto las descarta el pipeline, no el contrato del endpoint.

```bash
curl -s -X POST localhost:8000/api/v1/predict_one_row \
  -H "Content-Type: application/json" \
  --data-binary @ejemplos/una_fila.json
```

```json
{
  "uuid": "4af0d320-ad52-4670-9a62-f809f0babc94",
  "Id": 1461,
  "SalePrice": 117930.89,
  "timestamp": "2026-12-04T00:35:27Z"
}
```

La **primera** petición tarda unos 7 segundos: ahí se importa MLflow, se abre la base y
se carga el modelo. Las siguientes, décimas de segundo.

El filtrado y el **reordenado** de las columnas los hace la biblioteca del proyecto de
modelado, no este servicio. No es un detalle de estilo: varios transformadores del
pipeline operan por posición, así que unas columnas desordenadas darían predicciones
plausibles y equivocadas, el peor tipo de error porque no se nota.

### Predecir un lote

El cuerpo es un objeto con la clave `rows`, una vivienda por elemento y hasta 500 filas
(`MAXIMO_DE_FILAS`). Cada fila tiene el mismo contrato que en `/predict_one_row`.

```bash
curl -s -X POST localhost:8000/api/v1/predict_multiple_rows \
  -H "Content-Type: application/json" \
  --data-binary @ejemplos/lote_3_filas.json
```

```json
{
  "uuid": "fcb2ac3a-0c1f-410f-918d-d856b30f5eb1",
  "resultados": [
    { "indice": 0, "Id": 1461, "SalePrice": 117930.89, "motivo": null },
    { "indice": 1, "Id": 1462, "SalePrice": 154461.27, "motivo": null },
    { "indice": 2, "Id": 1463, "SalePrice": null, "motivo": "fuera_de_rango" }
  ],
  "resumen": {
    "recibidas": 3, "coherentes": 2, "incoherentes": 1,
    "motivos": { "fuera_de_rango": 1 }
  },
  "timestamp": "2026-12-04T00:49:32Z"
}
```

Los resultados vienen **en el mismo orden** que las filas enviadas y siempre son tantos
como filas se mandaron, así que se pueden emparejar por posición; `indice` lo hace
explícito para cuando no se manda `Id`.

**La entrada es todo o nada.** Si una sola fila no cumple el contrato, la petición entera
se rechaza con 422 y no se predice nada; el detalle nombra la fila, por ejemplo
`rows.4.GrLivArea: Field required`. Una fila mal formada es un error del cliente, y
aceptar a medias una petición que viola el contrato se lo esconde.

**La salida se marca por fila.** Una predicción que no supera el control de calidad vuelve
con `SalePrice` en `null` y su `motivo`, sin invalidar las demás: abortar un lote de 500
por una fila rara descarta 499 predicciones buenas. Por eso un **200 significa que el
lote se procesó, no que todas las filas salieron bien** — eso se lee en `resumen`. Un
`SalePrice` nulo nunca es un cero de relleno, para que no se pueda sumar por accidente.

Medido en esta máquina con las primeras 500 filas de `data/raw/test.csv` (798 KB de
JSON): **7.1 s la primera llamada** —ahí se carga el modelo— y **0.22 s las siguientes**.

### Cuerpos de ejemplo

En [`ejemplos/`](ejemplos/) hay tres cuerpos listos para pegar en Postman o pasar a
`curl`, con las tres primeras viviendas reales de `data/raw/test.csv`:

| Archivo | Endpoint | Respuesta |
|---|---|---|
| [`una_fila.json`](ejemplos/una_fila.json) | `/predict_one_row` | 200 · 117 930.89 USD |
| [`lote_3_filas.json`](ejemplos/lote_3_filas.json) | `/predict_multiple_rows` | 200 · tres precios |
| [`lote_con_error.json`](ejemplos/lote_con_error.json) | `/predict_multiple_rows` | 422 · le falta `GrLivArea` a la fila 1 |

El tercero existe para ver el **todo o nada**: es el mismo lote con una columna borrada
de la segunda fila, y ninguna de las tres se predice.

Dos detalles que se notan al armar un cuerpo a mano desde el CSV. Los `null` son
intencionales —`Alley`, `MasVnrType`, `FireplaceQu`, `PoolQC` y `MiscFeature` son `NA`
en el dataset porque esa vivienda no tiene callejón ni chimenea—, y la clave debe estar
presente aunque el valor sea nulo. Y las columnas numéricas van como número, no como
texto: `"MSSubClass": 20.0`, no `"20"`. En el CSV todo es texto, así que es el error más
fácil de cometer.

En Postman: método **POST**, pestaña **Body** → **raw** → **JSON**, y pegar el contenido;
o **binary** y seleccionar el archivo, que evita pegar 80 claves.

### Errores

Todos tienen la misma forma, para que el cliente no tenga que adivinar:

```json
{ "codigo": "entrada_invalida", "mensaje": "La entrada no cumple el contrato", "detalle": "GrLivArea: Field required" }
```

| HTTP | `codigo` | Cuándo |
|---|---|---|
| 422 | `entrada_invalida` | Al cuerpo le falta una columna, sobra una clave o un valor es de otro tipo. En un lote, el detalle nombra el índice de la fila. |
| 422 | `lote_demasiado_grande` | El lote trae más filas que `MAXIMO_DE_FILAS`. |
| 500 | `salida_incoherente` | La predicción no superó el control de calidad: nula, no finita o fuera del rango plausible (10 000 – 1 500 000 USD). El endpoint se niega a devolver un número roto. |
| 503 | `registro_no_alcanzable` · `modelo_no_disponible` · `biblioteca_no_disponible` | El proceso está vivo pero no puede predecir. Reintentar después. |

La distinción entre `/health` y `/ready` no es decorativa. Un orquestador usa la primera
para decidir si **reinicia** el contenedor y la segunda para decidir si le **manda
tráfico**. Si MLflow se cae, lo correcto es dejar de enviar tráfico, no reiniciar el
servicio en bucle; por eso `/health` no toca el registro.

---

## Configuración

Todo por variables de entorno, con valores por defecto que funcionan en desarrollo.
Ninguna es obligatoria. La lista completa, comentada, está en
[`.env.ejemplo`](.env.ejemplo).

| Variable | Por defecto | Para qué |
|---|---|---|
| `MLFLOW_TRACKING_URI` | `sqlite:///../house_pricing/mlflow.db` | Backend del registro. En despliegue, la URL del servidor de MLflow. |
| `MODELO_REGISTRADO` | `house_pricing` | Nombre del modelo en el registro. |
| `MODELO_ALIAS` | `champion` | Alias a servir. Cambiarlo a `challenger_1` sirve un challenger sin tocar código. |
| `CARGAR_MODELO_AL_INICIO` | `false` | Deserializar en el arranque (~4 s) en vez de en la primera petición. |
| `PREFIJO_API` | `/api/v1` | Prefijo del router de predicciones. |
| `NIVEL_LOG` | `INFO` | Nivel de logging. |
| `CARPETA_LOGS` | *(vacío)* | Si se define, duplica el log en un archivo con estampa de tiempo. |
| `ORIGENES_PERMITIDOS` | *(vacío)* | Orígenes CORS separados por comas. Vacío = sin CORS. |
| `MAXIMO_DE_FILAS` | `500` | Máximo de filas por petición en `/predict_multiple_rows`. Un valor inservible se descarta. |

---

## Estructura

```
house_pricing_api/
├── app/
│   ├── __init__.py          Versión del servicio
│   ├── main.py              Fábrica de la aplicación, ciclo de vida, montaje de rutas
│   ├── configuracion.py     Variables de entorno -> dataclass inmutable, memorizada
│   ├── dependencias.py      Consulta del alias y carga del modelo (lru_cache)
│   ├── esquemas.py          Modelos Pydantic de entrada y salida
│   ├── columnas.py          Las 79 columnas crudas de Ames, con tipo y descripción
│   ├── errores.py           Excepciones -> códigos HTTP (422 / 500 / 503)
│   ├── observabilidad.py    Logging a stdout y X-Request-ID por petición
│   └── rutas/
│       ├── __init__.py
│       ├── salud.py         /health, /ready, /version
│       ├── saludo.py        /saludar, ruta de ejemplo
│       └── predicciones.py  /api/v1/predict_one_row y /predict_multiple_rows
├── tests/
│   ├── conftest.py          Clientes de prueba, con y sin registro alcanzable
│   ├── test_salud.py        Endpoints de operación
│   ├── test_saludo.py       Ruta de ejemplo
│   └── test_predicciones.py Contrato de entrada, forma del error y predicción
├── ejemplos/                Cuerpos JSON de ejemplo para probar los endpoints
│   ├── una_fila.json
│   ├── lote_3_filas.json
│   └── lote_con_error.json
├── .env.ejemplo             Plantilla de configuración, sin credenciales
├── Makefile                 instalar · servir · probar · lint · verificar
├── pyproject.toml           Configuración de ruff y pytest
├── requirements.txt         Dependencias con versión fijada
└── README.md
```

Por qué así: `app/` es la convención de un servicio de FastAPI, y la separación en
módulos mantiene cada archivo con una sola responsabilidad. El router de predicciones
entrará como `app/rutas/predicciones.py` y se montará bajo `PREFIJO_API`, sin tocar lo
demás.

---

## Pruebas y estilo

```bash
pytest          # o: make probar
make lint       # ruff format --check + ruff check
make format     # aplica formato y correcciones
make verificar  # lint + pruebas
```

Las pruebas que necesitan el Model Registry **se saltan solas** si no está disponible:
un clon recién hecho no tiene `mlflow.db`, y una suite que falle por eso no distingue
entre "el código está mal" y "falta el registro". El resto corre siempre, incluida la
degradación a 503 cuando el registro no responde.

---

## Siguiente paso

1. **Contenedor.** Queda fuera de este paso porque depende de una decisión pendiente:
   `house_pricing` no está publicado en PyPI y su repositorio es privado, así que
   `pip install` dentro de la imagen no funciona sin resolver eso antes. Las tres
   salidas son publicar un wheel en un índice accesible, compartir el contexto de build
   entre los dos repositorios, o apoyarse en que el artefacto de MLflow ya trae el
   paquete dentro (`code_paths`) y no instalar `house_pricing` en la imagen.
2. **Servidor de MLflow con base de datos y almacén de objetos.** SQLite admite un solo
   escritor y el archivo es local: sirve para desarrollo, no para un servicio.

## Problemas conocidos

**`/ready` devuelve 503 con `MlflowException`.** Falta el registro. Revisar que
`house_pricing/mlflow.db` exista; si no, reconstruirlo con el notebook de modelado.

**`ModuleNotFoundError: house_pricing`.** Falta `pip install -e ../house_pricing`. El
servicio arranca igual y `/health` responde —es deliberado, para que el diagnóstico sea
visible en `/ready` y `/version` en vez de un contenedor que muere en el arranque.

**El proceso muere sin excepción de Python.** Es el PATH de DLLs de BLAS: se invocó el
`python.exe` del entorno sin activarlo. Usar `conda run -n env_house_pricing
--no-capture-output`.

**`make: command not found`.** Windows no trae `make`. Se instala con
`conda install -c conda-forge make`, o se invoca a mano lo que cada objetivo envuelve:

```bash
conda run -n env_house_pricing --no-capture-output ruff check .
conda run -n env_house_pricing --no-capture-output python -m pytest
conda run -n env_house_pricing --no-capture-output python -m uvicorn app.main:app --port 8000
```
