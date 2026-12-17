"""Worker: toma tareas de la cola de Redis y corre el grafo, en un proceso aparte de la API.

Uso::

    python -m app.worker

Lanza ``WORKER_CONCURRENCIA`` consumidores (corrutinas) sobre el mismo event loop:
mientras un trabajo espera al modelo, otro avanza. Cada trabajo es un hilo del
checkpointer (``thread_id = job_id``), así que no comparten estado.

Antes de correr un trabajo mira su checkpoint y decide qué hacer, por eso un
mensaje repetido o recuperado tras una caída no repite pasos:

- sin checkpoint → corre el grafo desde el principio;
- pausado en ``aprobacion_humana`` → lo reanuda si el mensaje trae la decisión;
- cortado a mitad → lo retoma desde el último paso completo;
- ya terminado → solo guarda el resultado.

Cualquier excepción del grafo deja el trabajo en ``FAILED`` con un mensaje de una
línea. Si lo que falla es Redis al guardar el resultado, el mensaje no se confirma:
queda en ``cola:procesando`` y el trabajo sigue en RUNNING hasta que se reinicia el
worker, que lo retoma. Un error fuera del grafo también deja el trabajo en FAILED; si ni
eso se puede (un trabajo guardado que ya no se lee), el mensaje se descarta.
"""

from __future__ import annotations

import asyncio
import logging
import signal
import sys
from typing import Any

from langchain_core.runnables import RunnableConfig
import openai
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.base_conocimiento import BaseConocimiento, SinDocumentosError
from app.config import (
    ConfiguracionInvalidaError,
    FaltaVariableError,
    Settings,
    crear_embeddings,
    crear_llm,
    url_sin_credenciales,
)
from app.errores import ERROR_INTERNO, describir_error, error_publico
from app.graph import Ejecucion, Grafo, construir_grafo, ejecutar, limite_de_pasos, reanudar, retomar
from app.hitl import DecisionHumana, RegistroCreditosRedis
from app.jobs import AlmacenTrabajos, Estado, Mensaje, Trabajo, TrabajoInexistenteError
from app.observability import iniciar_observabilidad, sesion

logger = logging.getLogger("worker")

MARCA_RETOMADO = "↻ retomado"  # en la ruta: los nodos que siguen se corrieron después de una caída


async def avanzar(grafo: Grafo, trabajo: Trabajo, mensaje: Mensaje, settings: Settings) -> Ejecucion:
    """Corre, reanuda o retoma el grafo del trabajo según lo que diga su checkpoint."""
    config: RunnableConfig = {"configurable": {"thread_id": trabajo.id}}
    limite = limite_de_pasos(settings)
    estado = await grafo.aget_state(config)
    if not estado.values:
        return await ejecutar(grafo, trabajo.consulta, limite, job_id=trabajo.id)
    if estado.interrupts:
        # La decisión viene en el mensaje "reanudar"; si ese mensaje se perdió (el worker cayó
        # justo después de pausar y alguien aprobó antes de que volviera), queda en el trabajo.
        datos = mensaje.decision if mensaje.tipo == "reanudar" else trabajo.aprobacion
        if datos is not None:
            decision = DecisionHumana.model_validate(datos)
            return await reanudar(grafo, trabajo.id, trabajo.consulta, decision, limite)
        return Ejecucion(consulta=trabajo.consulta, pendiente=dict(estado.interrupts[0].value))
    if estado.next:
        ejecucion = await retomar(grafo, trabajo.id, trabajo.consulta, limite)
        ejecucion.ruta.insert(0, MARCA_RETOMADO)  # lo anterior a la caída no quedó registrado en la ruta
        return ejecucion
    return Ejecucion(consulta=trabajo.consulta)  # ya había terminado: el resultado está en el estado


# Esperas entre reintentos al guardar el estado final si Redis falla un momento.
ESPERAS_REDIS_S: tuple[float, ...] = (0.5, 1.0, 2.0)


async def guardar(almacen: AlmacenTrabajos, job_id: str, desde: Estado | tuple[Estado, ...], hacia: Estado, **campos: Any) -> None:
    """Transición con reintentos ante errores pasajeros de Redis; si sigue fallando, propaga el error."""
    for intento, espera in enumerate((*ESPERAS_REDIS_S, None), start=1):
        try:
            if await almacen.transicionar(job_id, desde, hacia, **campos) is None:
                logger.warning("Trabajo %s: no pasó a %s porque ya no estaba en %s.", job_id, hacia, desde)
            return
        except RedisError as exc:
            if espera is None:
                raise
            logger.warning("Trabajo %s: Redis falló al guardar %s (intento %d): %s", job_id, hacia, intento, describir_error(exc))
            await asyncio.sleep(espera)


async def _procesar(mensaje: Mensaje, almacen: AlmacenTrabajos, grafo: Grafo, settings: Settings) -> None:
    trabajo = await almacen.obtener(mensaje.job_id)
    if trabajo is None or trabajo.estado not in ("PENDING", "RUNNING"):
        logger.warning("Mensaje %s descartado: el trabajo %s ya no está pendiente.", mensaje.tipo, mensaje.job_id)
        return
    if trabajo.estado == "PENDING":
        trabajo = await almacen.transicionar(trabajo.id, "PENDING", "RUNNING") or trabajo
    logger.info("Trabajo %s: %s", trabajo.id, mensaje.tipo)
    try:
        with sesion(trabajo.id, mensaje.tipo):
            ejecucion = await avanzar(grafo, trabajo, mensaje, settings)
        valores: dict[str, Any] = (await grafo.aget_state({"configurable": {"thread_id": trabajo.id}})).values
    except Exception as exc:  # noqa: BLE001 - cualquier falla del grafo debe terminar en FAILED
        if isinstance(exc, openai.APIError):  # error conocido de la API: una línea, sin traceback
            logger.error("Trabajo %s falló: %s", trabajo.id, describir_error(exc))
        else:  # un bug: el traceback queda en el log del worker; el cliente ve un mensaje fijo
            logger.exception("Trabajo %s falló", trabajo.id)
        await guardar(almacen, trabajo.id, ("PENDING", "RUNNING"), "FAILED", error=error_publico(exc))
        return
    campos: dict[str, Any] = {
        "respuesta": valores.get("respuesta_final", ejecucion.respuesta),
        "ruta": [*trabajo.ruta, *ejecucion.ruta],
    }
    if ejecucion.pendiente is not None:
        await guardar(almacen, trabajo.id, "RUNNING", "WAITING_APPROVAL", accion_pendiente=ejecucion.pendiente, **campos)
        logger.info("Trabajo %s: espera aprobación (%s)", trabajo.id, ejecucion.pendiente.get("resumen", ""))
        return
    campos |= {
        "accion_pendiente": None,
        "aprobacion": valores.get("decision_humana"),
        "nota_credito": valores.get("nota_credito"),
    }
    await guardar(almacen, trabajo.id, "RUNNING", "COMPLETED", **campos)
    logger.info("Trabajo %s: COMPLETED en %.1f s", trabajo.id, ejecucion.duracion_s)


async def procesar(mensaje: Mensaje, almacen: AlmacenTrabajos, grafo: Grafo, settings: Settings) -> None:
    """Procesa un mensaje de la cola y deja el trabajo en WAITING_APPROVAL, COMPLETED o FAILED.

    El mensaje se confirma (sale de ``cola:procesando``) cuando el estado quedó guardado, y
    también cuando no hay nada que guardar: el trabajo venció o ya no se puede leer (en ese
    caso queda en el log). Si lo que falla es Redis, el mensaje queda ahí y se retoma al
    reiniciar el worker, que ve en el checkpoint si el grafo ya terminó o se pausó.
    """
    try:
        await _procesar(mensaje, almacen, grafo, settings)
    except TrabajoInexistenteError:
        logger.warning("Trabajo %s venció mientras se procesaba: se descarta.", mensaje.job_id)
    except RedisError as exc:
        logger.error(
            "Trabajo %s: no se pudo guardar su estado en Redis (%s). El mensaje queda en proceso y se retoma al reiniciar.",
            mensaje.job_id,
            describir_error(exc),
        )
        return
    except Exception:  # noqa: BLE001 - un bug fuera del grafo
        logger.exception("Trabajo %s: error inesperado del worker", mensaje.job_id)
        try:
            await guardar(almacen, mensaje.job_id, ("PENDING", "RUNNING"), "FAILED", error=ERROR_INTERNO)
        except RedisError as exc:
            logger.error(
                "Trabajo %s: tampoco se pudo marcar como FAILED (%s); se retoma al reiniciar.", mensaje.job_id, describir_error(exc)
            )
            return
        except TrabajoInexistenteError:
            logger.warning("Trabajo %s venció mientras se procesaba: se descarta.", mensaje.job_id)
        except Exception:  # noqa: BLE001 - p. ej., un trabajo guardado que ya no se puede leer
            # Reintentarlo daría el mismo error en cada arranque: se descarta y queda en el log.
            logger.exception("Trabajo %s: no se pudo marcar como FAILED; se descarta el mensaje.", mensaje.job_id)
    await almacen.confirmar(mensaje)


async def consumir(almacen: AlmacenTrabajos, grafo: Grafo, settings: Settings, parar: asyncio.Event) -> None:
    """Un consumidor: toma mensajes hasta que ``parar`` se activa. Ningún error lo mata."""
    while not parar.is_set():
        try:
            mensaje = await almacen.tomar(timeout_s=1)
            if mensaje is None:
                # Redis ya esperó hasta 1 s en BLMOVE; la pausa garantiza ceder el turno al resto
                # de los consumidores aunque el cliente vuelva sin esperar (fakeredis lo hace).
                await asyncio.sleep(0.05)
                continue
            await procesar(mensaje, almacen, grafo, settings)
        except RedisError as exc:
            logger.error("Error de Redis en el worker: %s. Reintento en 2 s.", describir_error(exc))
            await asyncio.sleep(2)
        except Exception:  # noqa: BLE001 - un consumidor caído frenaría a los demás (gather)
            logger.exception("Error inesperado en un consumidor; sigue con el próximo mensaje.")
            await asyncio.sleep(1)


def abrir_base(settings: Settings) -> BaseConocimiento:
    return BaseConocimiento.abrir(settings.vectorstore_dir, crear_embeddings(settings), settings.embeddings_model)


async def correr_worker(settings: Settings, parar: asyncio.Event) -> None:
    from langgraph.checkpoint.redis.aio import AsyncRedisSaver

    iniciar_observabilidad(settings)
    redis = Redis.from_url(settings.redis_url, decode_responses=True)
    almacen = AlmacenTrabajos(redis, settings.job_ttl_s)
    ttl_min = settings.job_ttl_s / 60
    try:
        async with AsyncRedisSaver(redis_url=settings.redis_url, ttl={"default_ttl": ttl_min, "refresh_on_read": True}) as saver:
            base = await asyncio.to_thread(abrir_base, settings)  # Chroma es síncrono: fuera del event loop
            grafo = construir_grafo(crear_llm(settings), base, settings, saver, RegistroCreditosRedis(redis))
            recuperados = await almacen.recuperar_huerfanos()
            if recuperados:
                logger.info("Recuperados %d mensajes que quedaron a medio procesar.", recuperados)
            logger.info("Worker listo: %d consumidores sobre %s", settings.worker_concurrencia, url_sin_credenciales(settings.redis_url))
            await asyncio.gather(*(consumir(almacen, grafo, settings, parar) for _ in range(settings.worker_concurrencia)))
    finally:
        await redis.aclose()


async def _main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    for ruidoso in ("httpx", "httpx2", "chromadb", "openai", "redisvl"):
        logging.getLogger(ruidoso).setLevel(logging.WARNING)
    parar = asyncio.Event()
    loop = asyncio.get_running_loop()
    for senal in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(senal, parar.set)
    try:
        await correr_worker(Settings.from_env(), parar)
    except (ConfiguracionInvalidaError, FaltaVariableError, SinDocumentosError) as exc:
        print(exc, file=sys.stderr)
        return 1
    except RedisError as exc:
        print(f"No se pudo conectar con Redis ({describir_error(exc)}): revisa REDIS_URL.", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - al arrancar (índice, red, OpenAI): una línea, sin traceback
        print(f"No se pudo iniciar el worker: {describir_error(exc)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(_main()))
