# CLAUDE.md — house_pricing_api

Contexto para una sesión que abra este repositorio sin saber nada de él. El README está
escrito para quien va a **usar** el servicio; este archivo, para quien va a **cambiarlo**.

## 1. Qué es esto y en qué estado está

Servicio HTTP que expone en línea el modelo de predicción de precios de vivienda del
proyecto `house_pricing` (Kaggle House Prices / Ames Iowa, regresión tabular).

**Estado al 2026-11-26:** esqueleto operativo, verificado. Levanta y responde `/health`,
`/ready`, `/version` y `/openapi.json`. **El endpoint de predicción no existe todavía** —
es el siguiente trabajo. 9 pruebas, `ruff` limpio.

Creado el 2026-11-26 en un solo commit. Remoto:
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

## 6. Convenciones

- **Código, docstrings y comentarios en español.** Las rutas HTTP, en inglés
  (`/health`, `/ready`, `/predict`), que es la convención del medio.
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

1. **`POST /api/v1/predict`.** Va en `app/rutas/predicciones.py`, montado con
   `app.include_router(predicciones.router, prefix=config.prefijo_api)` — el punto exacto
   está marcado con un comentario en `app/main.py`. Los esquemas Pydantic deben derivarse
   de `../house_pricing/data/processed/features_seleccionadas.yaml` (30 features), para
   que el contrato del API y las columnas que el pipeline espera no puedan
   desincronizarse. Inyectar el modelo con `Depends(obtener_modelo)`, que ya existe, y
   usar el modo `estricto=True` de la biblioteca, que es el adecuado para un endpoint.
2. **Contenedor.** Está pendiente por una razón concreta: `house_pricing` no está en PyPI
   y su repositorio es privado, así que `pip install` dentro de la imagen no funciona. Las
   tres salidas posibles están en el README; la más limpia es publicar un wheel en un
   índice accesible. **No improvisar un Dockerfile que dependa de rutas de esta máquina.**
3. **Servidor de MLflow con Postgres y almacén de objetos.** SQLite admite un solo
   escritor y el archivo es local: sirve para desarrollo, no para un servicio.
4. **Autenticación y límite de tasa.** El API es público en el repositorio y no tiene
   ninguno de los dos.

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
make verificar                                   # lint + 9 pruebas
make servir                                      # y golpear los endpoints de verdad
curl -s localhost:8000/ready | python -m json.tool
```

`/ready` debe devolver 200 con el alias resuelto a una versión. La **primera** llamada
tarda unos 7 segundos (ahí se importa MLflow y se abre la base); las siguientes, decenas
de milisegundos.
