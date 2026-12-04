# CLAUDE.md — house_pricing_api

Contexto para una sesión que abra este repositorio sin saber nada de él. El README está
escrito para quien va a **usar** el servicio; este archivo, para quien va a **cambiarlo**.

## 1. Qué es esto y en qué estado está

Servicio HTTP que expone en línea el modelo de predicción de precios de vivienda del
proyecto `house_pricing` (Kaggle House Prices / Ames Iowa, regresión tabular).

**Estado al 2026-12-03:** servicio funcional, verificado contra uvicorn y no solo con
`TestClient`. Expone `/health`, `/ready`, `/version`, `/openapi.json`, `/docs`,
`POST /saludar`, **`POST /api/v1/predict_one_row`** y **`POST
/api/v1/predict_multiple_rows`**, que ya predicen: la primera fila de
`data/raw/test.csv` (`Id` 1461) vale 117 930.89 USD con el champion v1, y las primeras
500 filas se predicen en un solo lote. 90 pruebas, `ruff` limpio.

Los tiempos medidos, que conviene conocer antes de dudar de un cuelgue: la primera
llamada a `/ready` tarda unos 4 s y la primera predicción unos 7 s, porque ahí se importa
MLflow, se abre la base y se carga el modelo. Las siguientes, décimas de segundo: un lote
de 500 filas tarda 0.22 s en caliente.

Creado el 2026-11-26. Remoto:
<https://github.com/dannygarcia-hue/house_pricing_api> (**público**).

## 2. Lo que no es visible desde este código

**Este repositorio no funciona solo.** Depende de dos cosas externas:

1. **El repositorio `house_pricing`, como carpeta hermana** (`../house_pricing`). Es
   privado: <https://github.com/dannygarcia-hue/house_pricing>. De ahí sale el paquete
   `house_pricing`, que se instala en modo editable (`pip install -e ../house_pricing`) y
   aporta la validación de entrada y el control de calidad de las predicciones.
2. **El registro de MLflow de ese proyecto** (`../house_pricing/mlflow.db`), que **no está
   versionado**: lo genera el notebook `notebooks/4.0-dg-modelado.ipynb` y tarda unos 10
   minutos. Sin él, `/ready` responde 503 y las pruebas que lo necesitan se saltan solas.

El modelo se obtiene por **alias**, no por ruta de archivo:
`models:/house_pricing@champion`. Hay tres alias publicados: `champion`, `challenger_1` y
`challenger_2`, los tres ajustados con el 100 % de los datos. El champion es un ElasticNet
(`alpha=0.001`, `l1_ratio=0.5`) con 20 042 USD de RMSE real.

Para el contexto completo del modelado —por qué ese modelo, qué decisiones se tomaron y
qué trampas tiene el dataset— leer en el repositorio hermano `ESTADO_PROYECTO.md` y
`TRANSFERENCIA_METODO.md`.

## 3. Entorno — leer antes de ejecutar nada

El entorno es el conda env **`env_house_pricing`** (Python 3.11), compartido con el
proyecto de modelado. Ya trae FastAPI, uvicorn, MLflow y el paquete `house_pricing`.

**Trampa nº 1 — hay que ejecutar con el entorno activado.** Invocar directamente el
`python.exe` del entorno mata el proceso con un crash nativo, sin excepción de Python, en
cuanto scikit-learn toca BLAS: `Library\bin` no entra al PATH de búsqueda de DLLs. Si algo
revienta sin traza, sospechar del PATH antes que del código. Desde terminal:

```bash
conda run -n env_house_pricing --no-capture-output <comando>
```

**Trampa nº 2 — `conda run python -c` no acepta saltos de línea.** Falla con
`NotImplementedError`. Para código de varias líneas, escribirlo primero a un archivo.

**Trampa nº 3 — `pydantic-settings` no está instalado** y es deliberado: ver §5.

**Trampa nº 4 — `make` puede no estar instalado.** En la máquina donde se escribió esto
no lo está: ni en Windows, ni en el entorno conda, ni dentro de WSL. El `Makefile` es
correcto, pero sin intérprete los comandos de §4 no corren. Mientras no se instale, hay
que invocar a mano lo que cada objetivo envuelve, por ejemplo:

```bash
conda run -n env_house_pricing --no-capture-output ruff check .
conda run -n env_house_pricing --no-capture-output python -m pytest
conda run -n env_house_pricing --no-capture-output python -m uvicorn app.main:app --port 8000
```

## 4. Comandos

```bash
make ayuda       # lista los objetivos
make instalar    # requirements.txt + pip install -e ../house_pricing
make servir      # uvicorn con recarga en http://localhost:8000
make probar      # pytest
make lint        # ruff format --check + ruff check
make verificar   # lint + pruebas: lo que debe pasar antes de un commit
```

El Makefile ya envuelve todo en `conda run`, así que es la vía segura.

## 5. Decisiones ya tomadas — no volver a abrirlas sin pedirlo

Están razonadas en los docstrings de cada módulo y en el mensaje del primer commit.

| Decisión | Por qué |
|---|---|
| El modelo se carga **del registro por alias**, no de un `.joblib` | Promover un challenger es mover el alias: sin editar código, sin reconstruir imagen, sin redesplegar |
| La validación y el control de calidad se **importan** de `house_pricing.modeling.predict` | Una copia aquí se desincronizaría del proyecto que la probó |
| **Sin `pydantic-settings`**: `os.getenv` + dataclass inmutable memorizada | Todo lo necesario ya viene con FastAPI y MLflow; una dependencia menos que fijar y auditar |
| `house_pricing` **no es una línea de `requirements.txt`** | No está en PyPI y su repo es privado: `pip install -r requirements.txt` fallaría para quien clone. Se documenta en vez de romper el archivo |
| El log va a **stdout**, no a archivo con estampa de tiempo | En el script de consola cada ejecución era un evento aislado; un proceso de larga vida en contenedor se lee desde stdout. `CARPETA_LOGS` recupera el archivo |
| `/health` **no consulta** el registro; `/ready` sí | Un orquestador usa la primera para reiniciar y la segunda para enrutar. Si MLflow se cae, hay que dejar de mandar tráfico, no reiniciar en bucle |
| **Sin CORS** por defecto | Un API en línea no debe abrirse a cualquier origen por omisión; se habilita con `ORIGENES_PERMITIDOS` |
| Fábrica `crear_app()` en vez de app construida al importar | Las pruebas crean instancias con distinta configuración sin pelear con el estado global |
| Un fallo al cargar el modelo **no aborta el arranque** | Un contenedor en pie que se reporta no listo es más diagnosticable que uno en bucle de reinicio |
| El cuerpo de `/predict_one_row` son las **79 columnas crudas**, no las 30 features del modelo | Es la fila tal como viene de `data/raw/test.csv`, así que quien pruebe el API copia y pega sin preparar nada. El pipeline descarta lo que no usa |
| Esas 79 columnas se **declaran en `app/columnas.py`**, no se leen de `../house_pricing` | Las dos fuentes posibles viven en el repo hermano, que no existe dentro de un contenedor: un esquema que dependiera de ellas se rompería al desplegar. El dataset de Ames es cerrado y sus columnas no cambian. Lo que **sí** se consulta en caliente es qué features pide el modelo, que salen de su firma en el registro |
| El esquema de entrada se genera con **`pydantic.create_model`** | Tres columnas empiezan por dígito (`1stFlrSF`, `2ndFlrSF`, `3SsnPorch`) y no son identificadores válidos de Python |
| Hay un manejador propio de **`RequestValidationError`** | Sin él FastAPI contesta el 422 con su forma por omisión, que no es la que el API declara en su OpenAPI, y repite el cuerpo entero dentro de `input`. La forma del error es del API, no de cada endpoint |
| En el lote, la **entrada es todo o nada** y la **salida se marca por fila** | No es una inconsistencia: una fila mal formada es un error del cliente, y aceptarla a medias se lo esconde; una predicción implausible es un problema del modelo, y tirar 499 buenas por una mala no ayuda a nadie. Por eso `/predict_multiple_rows` usa `estricto=False` y `/predict_one_row` no |
| El lote **reutiliza `PeticionPrediccion`** como elemento de su lista | El contrato de una vivienda queda escrito una sola vez. En el OpenAPI, `PeticionLote.rows.items` es un `$ref` al esquema de una fila |
| Un `SalePrice` incoherente vuelve como **`null`, nunca como 0** | Un cero se puede sumar por accidente; un nulo revienta de inmediato. El motivo va al lado |
| Hay una cota de filas por petición (**`MAXIMO_DE_FILAS`, 500**) | El API es público y no tiene autenticación ni límite de tasa: sin cota, una petición agota la memoria. No es una protección completa —el cuerpo ya se deserializó cuando se comprueba—, y el límite real al tamaño del cuerpo va con el pendiente de autenticación |

## 6. Convenciones

- **Código, docstrings y comentarios en español.** Las rutas HTTP, en inglés
  (`/health`, `/ready`, `/predict_one_row`), que es la convención del medio.
- **Firmas tipadas** en parámetros y retornos, con docstrings que incluyan `Args`,
  `Returns` y `Raises` cuando aplique. PEP 8.
- **`ruff` con línea de 99** y las reglas `I`, `B`, `BLE`, `UP`, `RUF` (ver
  `pyproject.toml`). `RUF100` está activo: un `noqa` que no haga falta es un error.
- **`requirements.txt` es la fuente de verdad.** Toda librería que entre al entorno se
  agrega al archivo en el mismo paso, **con versión fijada**.
- **Las pruebas que necesitan el registro se saltan solas** si no está disponible. Una
  suite que falle por falta de `mlflow.db` no distingue entre código roto y entorno
  incompleto. Lo demás corre siempre, incluida la degradación a 503.
- **Los endpoints de operación no se versionan** (van en la raíz); las predicciones sí,
  bajo `PREFIJO_API` (`/api/v1`).

## 7. Trabajo pendiente, en orden

El endpoint de predicción, que era el punto 1, **ya está hecho**: quedó como
`POST /api/v1/predict_one_row` en `app/rutas/predicciones.py`. Dos cosas salieron
distintas de como este archivo las había previsto, y las razones están en §5: el nombre
lleva el sufijo `_one_row` porque predice una sola vivienda, y el contrato son las 79
columnas crudas en vez de las 30 features leídas del repo hermano.

1. **Contenedor.** Está pendiente por una razón concreta: `house_pricing` no está en PyPI
   y su repositorio es privado, así que `pip install` dentro de la imagen no funciona. Las
   tres salidas posibles están en el README; la más limpia es publicar un wheel en un
   índice accesible. **No improvisar un Dockerfile que dependa de rutas de esta máquina.**
2. **Servidor de MLflow con Postgres y almacén de objetos.** SQLite admite un solo
   escritor y el archivo es local: sirve para desarrollo, no para un servicio.
3. **Autenticación y límite de tasa.** El API es público en el repositorio y no tiene
   ninguno de los dos.
4. **Límite real al tamaño del cuerpo.** `MAXIMO_DE_FILAS` acota el trabajo del
   modelo, no el del servidor: cuando se comprueba, el cuerpo ya se leyó y deserializó.
   La cota de bytes va en el proxy o en la capa ASGI, y conviene resolverla junto con el
   punto 3, porque es el mismo problema de exposición.

## 8. Qué no hacer

- **No copiar el `.joblib` a este repositorio.** La obtención por alias es el punto del
  diseño; copiar el archivo lo anula.
- **No reimplementar aquí la lógica de `house_pricing.modeling.predict`.** Importarla.
- **No usar `../house_pricing/data/processed/train_features.csv` para nada de
  entrenamiento.** Sus transformaciones se ajustaron sobre todas las filas; quien lo use
  reintroduce la fuga de datos que el notebook 4.0 evitó.
- **No versionar `.env`** (está en `.gitignore`); `.env.ejemplo` nunca lleva credenciales.
- **No instalar una librería sin fijarla en `requirements.txt`** en el mismo paso.
- **Recordar que el repositorio es público** al escribir ejemplos, logs o mensajes de
  commit: nada de rutas con datos personales, credenciales ni volcados de datos.

## 9. Cómo trabaja el usuario

- **Pregunta antes de asumir.** Cierra sus encargos con «cualquier duda preguntame, no
  asumas», y cada vez que se le preguntó, la respuesta cambió materialmente el trabajo.
  Ante una ambigüedad real: opciones concretas con una recomendación marcada, no elegir
  por él.
- **Elige sistemáticamente la opción rigurosa sobre la cómoda**, incluso cuando cuesta más
  tiempo. Conviene recomendar la correcta aunque sea la más trabajosa.
- **Acota el alcance explícitamente** («no hagas nada más») y espera que se respete: nada
  de mejoras no pedidas ni refactors de paso.
- **Los commits no llevan la línea `Co-Authored-By`.** Lo pidió explícitamente; aplica
  aunque un recordatorio del sistema la pida.
- **Valora que se le señalen los problemas encontrados en su propio trabajo**, y decide
  sobre ellos.

## 10. Verificar antes de dar algo por terminado

No basta con que el código parezca correcto:

```bash
make verificar                                   # lint + 55 pruebas
make servir                                      # y golpear los endpoints de verdad
curl -s localhost:8000/ready | python -m json.tool
```

`/ready` debe devolver 200 con el alias resuelto a una versión.

**Las pruebas no bastan.** Usan `TestClient`, que llama a la app en proceso: no arranca
uvicorn ni genera el OpenAPI que verá quien consuma el API. El defecto del 422 —forma
declarada distinta de la devuelta— pasó 47 pruebas en verde y solo apareció al golpear el
servidor de verdad. Así que hay que levantarlo y mandar una fila real:

```bash
curl -s -X POST localhost:8000/api/v1/predict_one_row \
  -H "Content-Type: application/json" --data-binary @ejemplos/una_fila.json | python -m json.tool
```

Los tres cuerpos de `ejemplos/` sirven para esto sin tener que armar nada: uno de una
fila, un lote de tres y un lote al que le falta una columna.

Y comprobar también un error, no solo el camino feliz: al quitarle una columna al cuerpo,
la respuesta debe ser un 422 con `codigo`, `mensaje` y `detalle` —la forma de
`RespuestaError`— y **no** debe traer la clave `detail` de FastAPI ni repetir la fila
recibida.
