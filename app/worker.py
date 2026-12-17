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

Cualquier excepción deja el trabajo en ``FAILED`` con un mensaje de una línea: el
cliente que hace polling nunca queda esperando para siempre.
"""

from __future__ import annotations

import asyncio
import logging
import signal
import sys
from typing import Any

from langchain_core.runnables import RunnableConfig
from redis.asyncio import Redis
import openai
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
from app.errores import describir_error
from app.graph import Ejecucion, Grafo, construir_grafo, ejecutar, limite_de_pasos, reanudar, retomar
from app.hitl import DecisionHumana, RegistroCreditosRedis
from app.jobs import AlmacenTrabajos, Mensaje, Trabajo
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
        if mensaje.tipo == "reanudar" and mensaje.decision is not None:
            decision = DecisionHumana.model_validate(mensaje.decision)
            return await reanudar(grafo, trabajo.id, trabajo.consulta, decision, limite)
        return Ejecucion(consulta=trabajo.consulta, pendiente=dict(estado.interrupts[0].value))
    if estado.next:
        ejecucion = await retomar(grafo, trabajo.id, trabajo.consulta, limite)
        ejecucion.ruta.insert(0, MARCA_RETOMADO)  # lo anterior a la caída no quedó registrado en la ruta
        return ejecucion
    return Ejecucion(consulta=trabajo.consulta)  # ya había terminado: el resultado está en el estado


async def procesar(mensaje: Mensaje, almacen: AlmacenTrabajos, grafo: Grafo, settings: Settings) -> None:
    """Procesa un mensaje de la cola y deja el trabajo en WAITING_APPROVAL, COMPLETED o FAILED."""
    try:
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
            else:  # un bug: el traceback queda en el log del worker, no en la respuesta de la API
                logger.exception("Trabajo %s falló", trabajo.id)
            await almacen.transicionar(trabajo.id, ("PENDING", "RUNNING"), "FAILED", error=describir_error(exc))
            return
        campos: dict[str, Any] = {
            "respuesta": valores.get("respuesta_final", ejecucion.respuesta),
            "ruta": [*trabajo.ruta, *ejecucion.ruta],
        }
        if ejecucion.pendiente is not None:
            await almacen.transicionar(trabajo.id, "RUNNING", "WAITING_APPROVAL", accion_pendiente=ejecucion.pendiente, **campos)
            logger.info("Trabajo %s: espera aprobación (%s)", trabajo.id, ejecucion.pendiente.get("resumen", ""))
            return
        campos |= {
            "accion_pendiente": None,
            "aprobacion": valores.get("decision_humana"),
            "nota_credito": valores.get("nota_credito"),
        }
        await almacen.transicionar(trabajo.id, "RUNNING", "COMPLETED", **campos)
        logger.info("Trabajo %s: COMPLETED en %.1f s", trabajo.id, ejecucion.duracion_s)
    finally:
        await almacen.confirmar(mensaje)


async def consumir(almacen: AlmacenTrabajos, grafo: Grafo, settings: Settings, parar: asyncio.Event) -> None:
    """Un consumidor: toma mensajes hasta que ``parar`` se activa. Un error de Redis no lo mata."""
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
