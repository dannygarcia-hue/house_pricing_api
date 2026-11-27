# house_pricing_api

Servicio HTTP que expone en línea el modelo de predicción de precios de vivienda
entrenado en [house_pricing](https://github.com/dannygarcia-hue/house_pricing).

**Estado:** esqueleto operativo. El servicio levanta y expone sus endpoints de
operación (`/health`, `/ready`, `/version`) y su documentación OpenAPI. **El endpoint de
predicción todavía no existe**: es el siguiente paso.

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
| POST | `/api/v1/predict` | **Pendiente.** Predicción en línea. |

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
│   ├── errores.py           Excepciones -> códigos HTTP (422 / 500 / 503)
│   ├── observabilidad.py    Logging a stdout y X-Request-ID por petición
│   └── rutas/
│       ├── __init__.py
│       └── salud.py         /health, /ready, /version
├── tests/
│   ├── conftest.py          Clientes de prueba, con y sin registro alcanzable
│   └── test_salud.py        9 pruebas de los endpoints de operación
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

1. **Endpoint `POST /api/v1/predict`.** Esquemas Pydantic derivados de
   `data/processed/features_seleccionadas.yaml` del proyecto de modelado, para que el
   contrato del API y las columnas que el pipeline espera no puedan desincronizarse.
   Modo `estricto=True`, que es el adecuado para un endpoint.
2. **Contenedor.** Queda fuera de este paso porque depende de una decisión pendiente:
   `house_pricing` no está publicado en PyPI y su repositorio es privado, así que
   `pip install` dentro de la imagen no funciona sin resolver eso antes. Las tres
   salidas son publicar un wheel en un índice accesible, compartir el contexto de build
   entre los dos repositorios, o apoyarse en que el artefacto de MLflow ya trae el
   paquete dentro (`code_paths`) y no instalar `house_pricing` en la imagen.
3. **Servidor de MLflow con base de datos y almacén de objetos.** SQLite admite un solo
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
