# Pre-entrega 7: API de producción y monitoreo activo

Esta entrega expone por HTTP el orquestador multi-agente de la pre-entrega 6: un supervisor que delega en un investigador (búsqueda en Chroma) y un analista (cálculos), más síntesis y validación, sobre los manuales de *Nimbus Cloud*, una empresa ficticia. Una API FastAPI encola cada consulta en Redis y responde al instante con un `job_id`. Un worker aparte corre el grafo, con checkpoints de LangGraph en Redis y trazas en Arize Phoenix. Si la consulta pide **emitir una nota de crédito por SLA**, el grafo se pausa hasta que una persona la apruebe. Modelo: `gpt-4o-mini` con `temperature=0`. El grafo está en [`docs/grafo.md`](docs/grafo.md).

## Cómo correrlo

Requisitos: Docker, Python 3.12 y una API key de OpenAI. `requirements.txt` tiene lo necesario para ejecutar y `requirements-dev.txt` lo incluye y suma lo de testeo.

```bash
cp .env.example .env               # completar OPENAI_API_KEY; el resto tiene defaults válidos
docker compose up -d --build       # Redis 8, Phoenix (localhost:6006), API (localhost:8000) y worker
curl localhost:8000/health         # {"redis":"ok"}
```

Si el puerto 8000 está ocupado: `API_PORT=8080 docker compose up -d`. Para correr la API y el worker sin Docker, `docker compose up -d redis phoenix` y después, en un venv con `pip install -r requirements-dev.txt`, `uvicorn app.main:app` y `python -m app.worker` en dos terminales.

```bash
curl -X POST localhost:8000/tasks -H 'Content-Type: application/json' \
  -d '{"consulta": "Un cliente Pyme emitió 13.400 documentos este mes. ¿Cuánto paga de excedente?"}'
# 202 {"job_id":"8873e3ca-…","estado":"PENDING"}
curl localhost:8000/tasks/<job_id>    # estado, respuesta, ruta del grafo, acción pendiente, error
curl -X POST localhost:8000/tasks/<job_id>/approve -H 'Content-Type: application/json' \
  -d '{"aprobado": true, "revisor": "ana", "comentario": "Caída confirmada en el monitoreo."}'
python scripts/carga.py               # las 5 peticiones concurrentes, con costo y p95 de Phoenix
pytest -q && mypy                     # 241 tests sin red ni API key (+1 con Redis real) · tipado strict
```

## Qué hace cada parte

| Archivo | Qué hace |
|---|---|
| [`app/main.py`](app/main.py) | `POST /tasks` (202 + `job_id`), `GET /tasks/{id}`, `POST /tasks/{id}/approve` y `GET /health`. Solo hace llamadas async a Redis; si Redis no responde, devuelve 503 con un mensaje de una línea. |
| [`app/jobs.py`](app/jobs.py) | Estado del trabajo en `trabajo:{id}` (`PENDING → RUNNING → WAITING_APPROVAL → RUNNING → COMPLETED \| FAILED`) y la cola. Las transiciones usan `WATCH`/`MULTI`: de tres aprobaciones simultáneas, una gana y dos reciben 409. |
| [`app/worker.py`](app/worker.py) | 5 consumidores (`asyncio`) toman mensajes con `BLMOVE` hacia una lista de "en proceso". Cualquier excepción del grafo deja el trabajo en `FAILED`. El cliente ve un mensaje fijo (los errores de OpenAI, con su causa) y el detalle queda en el log. El mensaje se confirma cuando el estado quedó guardado, o cuando no hay nada que guardar porque el trabajo venció o ya no se puede leer. |
| [`app/hitl.py`](app/hitl.py) · [`app/graph.py`](app/graph.py) | Grafo de la PE6 + `detectar_accion` → `aprobacion_humana` (`interrupt()`) → `ejecutar_accion`. El checkpointer es `AsyncRedisSaver`, con `thread_id = job_id`. |
| [`app/observability.py`](app/observability.py) | `LangChainInstrumentor` de OpenInference hacia Phoenix. Cada trabajo es una sesión (`session.id = job_id`), así que la pausa y la reanudación quedan juntas. |
| `app/agents/`, `app/validation.py`, … | El orquestador de la PE6, con un solo cambio: la calculadora del analista ahora acota `round` y los resultados de funciones (`round(7, -10**8)` colgaba el proceso). |

**Por qué así.** El grafo corre en otro proceso, así que un trabajo lento no frena a la API. Con 5 trabajos a la vez, `python -m scripts.atraso_event_loop` midió el atraso del event loop del worker: p50 0,3 ms y p99 11,6 ms. El máximo (183 ms) fue al arrancar; durante la carga, no pasó de 24 ms. Si el worker muere a mitad de un trabajo, el mensaje sigue en la lista "en proceso" y el checkpoint en Redis. Lo probé con `docker compose kill worker` en pleno trabajo: al volver, el worker avisó "Recuperados 1 mensajes", siguió desde el último checkpoint sin repetir el primer supervisor y terminó en COMPLETED. La ruta de un trabajo retomado empieza con `↻ retomado`. Si Redis falla al guardar el resultado, se reintenta, y si sigue caído, el mensaje queda en proceso y el trabajo se retoma al reiniciar el worker. Con una API key inválida, el trabajo queda así: `{"estado": "FAILED", "error": "OpenAI rechazó la API key: revisa OPENAI_API_KEY en .env."}`.

**Aprobación humana.** Elegí como acción crítica la emisión de una nota de crédito, porque toca la facturación del cliente. Solo se propone si la consulta la pide, si la respuesta pasó la validación y si su porcentaje coincide con el que da la regla del SLA en [`app/politica_credito.py`](app/politica_credito.py). Esa regla incluye el compromiso de cada plan y el tope del 10 % de Emprende, y un test la compara con el PDF. El detector copia de la consulta la caída y los días del mes. La caída tiene que estar escrita con cifras y su unidad ("2 h 10 min"). Los días también ("30 días"), salvo que salgan del mes que nombra la consulta. La disponibilidad la calcula el código. Primero leía el porcentaje de la etiqueta del tramo que escribía el analista. Para comparar grabé 15 corridas reales y apliqué las dos versiones a los mismos datos; para la nueva volví a llamar solo al detector, sobre la misma consulta y respuesta. Sin contar la validación de la PE6, la versión de la etiqueta propuso 4 notas con un porcentaje equivocado, porque el analista había calculado mal la disponibilidad. La nueva propuso 6 notas, todas correctas, y ninguna en los 3 casos sin crédito. En los otros 6 casos con crédito no propuso nada: en 4 la respuesta no coincidía con el SLA y en 2 el detector no vio el pedido. Esos scripts no quedaron en el repo porque usan la versión anterior. En 15 corridas nuevas de punta a punta con el código final, con la validación incluida, propuso 4 notas, todas con el porcentaje correcto. Cuando no coinciden, la respuesta dice qué fija el SLA. Quien aprueba ve en `parametros.evidencia` la caída, el cálculo y la regla, y verifica lo que el código no puede: el cliente y que la caída informada sea la real. Al aprobar, `Command(resume=decisión)` sigue desde el checkpoint y registra la nota (`SET NX`, así que un reintento no la duplica). Si `APROBACION_TOKEN` está definido, `approve` exige el header `X-Revisor-Token`.

## Resultados: 5 peticiones concurrentes

Salida real de `python scripts/carga.py` (corrida 3):

```
5 peticiones concurrentes a http://localhost:8080: las 5 respondieron 202 en 68 ms en total.
trabajo   estado             segundos  nodos  consulta
db986d0e  COMPLETED              29.7     10  Un cliente del plan Pyme tuvo 2 h 10 min de caída no program…
01055a93  COMPLETED              22.3      8  Un cliente del plan Pyme emitió 13.400 documentos este mes. …
76584913  COMPLETED              25.8      8  Un cliente Pyme envía 1.500 solicitudes por minuto a la API,…
d2400bfc  COMPLETED              33.7     10  Un cliente Pyme abrió un caso SEV2 el viernes a las 16:00. ¿…
bab0cdfc  COMPLETED              20.7      8  ¿Cuántos días pasan los PDF en la clase de almacenamiento es…
Costo por ejecución: promedio 0.002089 USD · máximo 0.002728 · total 0.010443
Latencia de las trazas (Phoenix): p50 25.7 s · p95 32.9 s
```

| Corrida | p50 | p95 | Costo promedio por ejecución | Máximo |
|---|---|---|---|---|
| 1 | 21,0 s | 43,2 s | 0,00244 USD | 0,00432 USD |
| 2 | 25,8 s | 27,1 s | 0,00212 USD | 0,00244 USD |
| 3 | 25,7 s | 32,9 s | 0,00209 USD | 0,00273 USD |

Las 15 ejecuciones terminaron en COMPLETED. Los costos los calcula Phoenix con los precios de `gpt-4o-mini`, que confirmé en la página oficial de OpenAI: 0,15 USD por millón de tokens de entrada, 0,075 los de entrada cacheados y 0,60 los de salida. La UI los redondea a "<$0.01", así que el script los lee por GraphQL. No incluyen los embeddings de las búsquedas: un texto corto por búsqueda a 0,02 USD por millón. En la corrida 1 el script leyó Phoenix antes de que llegara el último lote de spans (informó p95 37,9 s en vez de 43,2 s); ahora espera a que dos lecturas seguidas coincidan.

Capturas en [`screenshots/`](screenshots): [trazas de la corrida](screenshots/01-trazas-carga.png), [detalle de una traza](screenshots/02-detalle-traza.png), [métricas con el p95](screenshots/03-metricas.png), [costo exacto por ejecución](screenshots/04-costo-graphql.png) y [una sesión con la pausa y la aprobación](screenshots/05-sesion-hitl.png).

## Lectura del dashboard

`python scripts/por_nodo.py carga-1 carga-2 carga-3` reúne los pasos del grafo de las 15 trazas:

| Nodo | Pasos | s por paso | % del tiempo | % de los tokens |
|---|---|---|---|---|
| investigador | 15 | 7,99 | 32 % | 21 % |
| analista | 16 | 6,59 | 28 % | 35 % |
| supervisor | 46 | 1,64 | 20 % | 31 % |
| sintetizador | 22 | 3,19 | 19 % | 12 % |
| detectar_accion · validacion | 15 · 22 | 0,21 · 0,01 | 1 % | 1 % |

- **La latencia se concentra en los especialistas.** Dentro del investigador, `buscar_documentos` promedió entre 3 y 7 s según la corrida, contra 1,35 s en las ejecuciones sueltas previas a la carga. Aislé la búsqueda y 5 búsquedas simultáneas tardan 0,3–0,4 s, y el event loop no se bloquea (lo medí), así que no logré atribuir esa diferencia.
- **El analista consume más tokens** (35 %), pero el supervisor lo sigue de cerca (31 %): no razona mucho, sino que se llama tres veces por trabajo y cada vez relee el resumen de los aportes. Acortar ese resumen es la mejora más directa de costo.
- **El p95 depende más de cuántos pasos da una consulta (8 a 14 nodos) que de la concurrencia.** La de excedente tardó 18 s sola y entre 16 y 22 s con otras 4 a la vez; las de 10 nodos, entre 19 y 34 s.

## Limitaciones

- **La aprobación humana se pide en menos de un tercio de los casos.** En las 15 corridas finales (5 consultas que piden emitir, 3 veces cada una), 4 se pausaron con el porcentaje correcto y 2 terminaron sin nota porque la caída no daba crédito. 7 no pasaron la validación de la PE6. El script de esas corridas no guarda la causa. En las corridas en que la miré, el sintetizador había citado "[aporte 2]" o "[cálculo]" como si fueran documentos: es la limitación de corchetes que ya anoté en la PE6. En 1, el porcentaje de la respuesta no coincidía con el SLA, y en otra el detector no vio el pedido de emitir. Varía bastante: en una tanda anterior fallaron 4 validaciones y se pausaron 5.
- **La regla necesita la caída y los días escritos con cifras y su unidad.** No se reconocen "una hora", "media hora", "1 500 minutos" (con espacio de miles), "10 m", "2:10 h" ni "Nov.", y entonces la nota no se propone. Un mes nombrado de paso también fija los días. Al revés, cualquier número con unidad cuenta aunque no sea la caída ("a las 14 h"): por eso quien aprueba ve la caída en la evidencia.
- **Un solo proceso worker.** `recuperar_huerfanos` devuelve a la cola todo lo que está "en proceso" al arrancar; para varios workers haría falta una lista por worker.
- **Sin autenticación ni límite de pedidos**, salvo el token opcional de `approve`: un bucle de `POST /tasks` gasta tokens de OpenAI. Redis no tiene contraseña y Phoenix corre con `PHOENIX_ENABLE_AUTH=false`. Todos los puertos quedan en `127.0.0.1`, así que es solo para uso local.
- La nota de crédito es una clave en Redis, no un sistema de facturación. No hay registro de clientes contra el cual validar el nombre y el plan: eso lo revisa quien aprueba.
- Los trabajos y los checkpoints vencen a los 7 días (`JOB_TTL_S`).

## Extender

- **Otra acción crítica:** suma su `tipo` al `Literal` de `AccionCritica` y escribe cómo se detecta (`crear_nodo_detectar_accion`) y cómo se ejecuta (`crear_nodo_ejecutar_accion`) en `app/hitl.py`. La pausa y la API no cambian.
- **Más workers:** sube `WORKER_CONCURRENCIA` (hasta 20). Para varios procesos, cambia la lista `cola:procesando` por una por worker en `app/jobs.py`.
- **Otro backend de trazas:** `app/observability.py` usa OpenTelemetry; basta con cambiar el `TracerProvider` por uno que exporte a otro colector OTLP.
