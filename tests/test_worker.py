from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable

import httpx2
import openai
import pytest
from fakeredis import FakeAsyncRedis
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.base_conocimiento import BaseConocimiento
from app.config import Settings
from app.graph import Grafo, construir_grafo, ejecutar, limite_de_pasos
from app.hitl import RegistroCreditosRedis
from app.jobs import PROCESANDO, AlmacenTrabajos, Mensaje
from app.worker import MARCA_RETOMADO, consumir, procesar
from tests.fakes import ModeloPorRol, decide
from tests.test_grafo import RESPUESTA_OK, modelo_flujo_feliz
from tests.test_hitl import CONSULTA_EMITIR, PROPUESTA


@pytest.fixture
async def almacen() -> AsyncIterator[AlmacenTrabajos]:
    redis = FakeAsyncRedis(decode_responses=True)
    yield AlmacenTrabajos(redis, ttl_s=3600)
    await redis.flushall()
    await redis.aclose()


def armar(modelo: ModeloPorRol, base: BaseConocimiento, settings: Settings, almacen: AlmacenTrabajos, saver: InMemorySaver) -> Grafo:
    return construir_grafo(modelo, base, settings, checkpointer=saver, registro=RegistroCreditosRedis(almacen.redis))


async def _procesar_siguiente(almacen: AlmacenTrabajos, grafo: Grafo, settings: Settings) -> None:
    mensaje = await almacen.tomar(1)
    assert mensaje is not None
    await procesar(mensaje, almacen, grafo, settings)


async def test_trabajo_exitoso_pasa_a_completed(
    almacen: AlmacenTrabajos, base: BaseConocimiento, settings: Settings
) -> None:
    grafo = armar(modelo_flujo_feliz(), base, settings, almacen, InMemorySaver())
    trabajo = await almacen.crear("Un cliente Pyme tuvo 130 minutos de caída en un mes de 30 días. ¿Qué crédito le corresponde?")
    await _procesar_siguiente(almacen, grafo, settings)

    final = await almacen.obtener(trabajo.id)
    assert final is not None and final.estado == "COMPLETED"
    assert final.respuesta == RESPUESTA_OK and final.ruta[0] == "supervisor" and final.ruta[-1] == "detectar_accion"
    assert final.iniciado is not None and final.terminado is not None and final.error is None
    assert await almacen.redis.llen(PROCESANDO) == 0


def _falla_con(error: Exception) -> Callable[[], AIMessage]:
    def fallar() -> AIMessage:
        raise error

    return fallar


@pytest.mark.parametrize(
    ("modelo", "mensaje"),
    [
        (ModeloPorRol(), "AssertionError: el supervisor guionado se quedó sin decisiones"),
        (
            ModeloPorRol(
                decisiones=[decide("finalizar")],
                por_defecto={
                    "sintetizador": _falla_con(
                        openai.AuthenticationError(
                            "x",
                            response=httpx2.Response(401, request=httpx2.Request("POST", "https://api.openai.com")),
                            body=None,
                        )
                    )
                },
            ),
            "OpenAI rechazó la API key",
        ),
    ],
)
async def test_excepcion_pasa_a_failed_sin_traceback(
    almacen: AlmacenTrabajos,
    base: BaseConocimiento,
    settings: Settings,
    modelo: ModeloPorRol,
    mensaje: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    grafo = armar(modelo, base, settings, almacen, InMemorySaver())
    trabajo = await almacen.crear("Hola")
    await _procesar_siguiente(almacen, grafo, settings)

    final = await almacen.obtener(trabajo.id)
    assert final is not None and final.estado == "FAILED" and final.terminado is not None
    assert final.error is not None and final.error.startswith(mensaje)
    assert "Traceback" not in final.error and "\n" not in final.error
    assert await almacen.redis.llen(PROCESANDO) == 0  # el mensaje se confirma igual
    # En el log del worker: un error de OpenAI va en una línea; un bug, con su traceback.
    registro = next(r for r in caplog.records if r.name == "worker" and "falló" in r.getMessage())
    assert (registro.exc_info is None) == mensaje.startswith("OpenAI")


async def test_trabajo_critico_espera_aprobacion_y_se_completa_al_aprobar(
    almacen: AlmacenTrabajos, base: BaseConocimiento, settings: Settings
) -> None:
    modelo = modelo_flujo_feliz()
    modelo.propuestas = [PROPUESTA]
    grafo = armar(modelo, base, settings, almacen, InMemorySaver())
    trabajo = await almacen.crear(CONSULTA_EMITIR)
    await _procesar_siguiente(almacen, grafo, settings)

    esperando = await almacen.obtener(trabajo.id)
    assert esperando is not None and esperando.estado == "WAITING_APPROVAL"
    assert esperando.accion_pendiente is not None and esperando.accion_pendiente["parametros"]["porcentaje"] == 10
    assert esperando.respuesta == RESPUESTA_OK  # la respuesta ya se puede leer mientras espera
    assert await almacen.redis.get(f"nota_credito:{trabajo.id}") is None

    # Lo que hace POST /tasks/{id}/approve:
    reanudar = Mensaje(job_id=trabajo.id, tipo="reanudar", decision={"aprobado": True, "revisor": "ana"})
    assert await almacen.transicionar(trabajo.id, "WAITING_APPROVAL", "RUNNING", encolar=reanudar) is not None
    await _procesar_siguiente(almacen, grafo, settings)

    final = await almacen.obtener(trabajo.id)
    assert final is not None and final.estado == "COMPLETED" and final.accion_pendiente is None
    assert final.aprobacion == {"aprobado": True, "comentario": "", "revisor": "ana"}
    assert final.nota_credito == f"NC-{trabajo.id[:8].upper()}"
    assert await almacen.redis.get(f"nota_credito:{trabajo.id}") is not None
    assert final.ruta[-2:] == ["aprobacion_humana", "ejecutar_accion"] and "detectar_accion" in final.ruta
    assert final.respuesta is not None and "registrada" in final.respuesta


async def test_huerfano_se_retoma_desde_el_checkpoint(
    almacen: AlmacenTrabajos, base: BaseConocimiento, settings: Settings
) -> None:
    """El worker murió a mitad del grafo: al recuperar el mensaje sigue desde el último paso, sin repetir delegaciones."""
    saver = InMemorySaver()
    consulta = "Un cliente Pyme tuvo 130 minutos de caída en un mes de 30 días. ¿Qué crédito le corresponde?"
    trabajo = await almacen.crear(consulta)
    await almacen.tomar(1)
    await almacen.transicionar(trabajo.id, "PENDING", "RUNNING")
    cortado = modelo_flujo_feliz()
    cortado.guiones["sintetizador"] = []  # "muere" justo antes de redactar
    with pytest.raises(AssertionError):
        await ejecutar(armar(cortado, base, settings, almacen, saver), consulta, limite_de_pasos(settings), job_id=trabajo.id)

    assert await almacen.recuperar_huerfanos() == 1  # lo que hace el worker al arrancar de nuevo
    reintento = ModeloPorRol(guiones={"sintetizador": [AIMessage(RESPUESTA_OK)]})
    await _procesar_siguiente(almacen, armar(reintento, base, settings, almacen, saver), settings)

    final = await almacen.obtener(trabajo.id)
    assert final is not None and final.estado == "COMPLETED" and final.respuesta == RESPUESTA_OK
    assert final.ruta == [MARCA_RETOMADO, "sintetizador", "validacion", "detectar_accion"]
    assert "supervisor" not in reintento.recibidos


async def test_mensaje_de_trabajo_terminado_o_vencido_se_descarta(
    almacen: AlmacenTrabajos, base: BaseConocimiento, settings: Settings
) -> None:
    modelo = ModeloPorRol()  # si corriera el grafo, fallaría por falta de guion
    grafo = armar(modelo, base, settings, almacen, InMemorySaver())
    trabajo = await almacen.crear("Hola")
    await almacen.transicionar(trabajo.id, "PENDING", "FAILED", error="x")
    await _procesar_siguiente(almacen, grafo, settings)
    await almacen.encolar(Mensaje(job_id="vencido", tipo="ejecutar"))
    await _procesar_siguiente(almacen, grafo, settings)
    assert modelo.recibidos == {} and (await almacen.obtener(trabajo.id)).estado == "FAILED"  # type: ignore[union-attr]
    assert await almacen.redis.llen(PROCESANDO) == 0


async def test_cinco_trabajos_corren_en_paralelo(
    almacen: AlmacenTrabajos, base: BaseConocimiento, settings: Settings
) -> None:
    demora = 0.3

    def lento_supervisor() -> object:
        time.sleep(demora)
        return decide("finalizar")

    def lento_sintetizador() -> AIMessage:
        time.sleep(demora)
        return AIMessage("Hola.")

    modelo = ModeloPorRol(por_defecto={"supervisor": lento_supervisor, "sintetizador": lento_sintetizador})  # type: ignore[dict-item]
    grafo = armar(modelo, base, settings, almacen, InMemorySaver())
    trabajos = [await almacen.crear(f"Consulta {i}") for i in range(5)]
    parar = asyncio.Event()
    consumidores = [asyncio.create_task(consumir(almacen, grafo, settings, parar)) for _ in range(5)]
    inicio = time.perf_counter()
    while True:
        estados = [(await almacen.obtener(t.id)).estado for t in trabajos]  # type: ignore[union-attr]
        if all(e == "COMPLETED" for e in estados) or time.perf_counter() - inicio > 10:
            break
        await asyncio.sleep(0.05)
    transcurrido = time.perf_counter() - inicio
    parar.set()
    await asyncio.gather(*consumidores)

    assert estados == ["COMPLETED"] * 5
    # Uno solo tarda ~2 × demora; en fila serían ~10 × demora.
    assert transcurrido < 5 * demora, f"tardó {transcurrido:.2f} s: no corrieron en paralelo"
