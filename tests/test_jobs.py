from __future__ import annotations

import asyncio

import pytest

from app.jobs import COLA, PROCESANDO, AlmacenTrabajos, Mensaje, TrabajoInexistenteError


async def test_crear_deja_pending_y_encola(almacen: AlmacenTrabajos) -> None:
    trabajo = await almacen.crear("¿Qué crédito corresponde?")
    assert trabajo.estado == "PENDING" and trabajo.consulta == "¿Qué crédito corresponde?"
    assert await almacen.obtener(trabajo.id) == trabajo
    assert await almacen.redis.lrange(COLA, 0, -1) == [Mensaje(job_id=trabajo.id, tipo="ejecutar").model_dump_json()]
    assert 0 < await almacen.redis.ttl(f"trabajo:{trabajo.id}") <= 3600


async def test_obtener_inexistente_es_none(almacen: AlmacenTrabajos) -> None:
    assert await almacen.obtener("no-existe") is None


async def test_transicionar_cambia_estado_y_marca_tiempos(almacen: AlmacenTrabajos) -> None:
    trabajo = await almacen.crear("hola")
    corriendo = await almacen.transicionar(trabajo.id, "PENDING", "RUNNING")
    assert corriendo is not None and corriendo.estado == "RUNNING" and corriendo.iniciado is not None
    hecho = await almacen.transicionar(trabajo.id, "RUNNING", "COMPLETED", respuesta="listo", ruta=["supervisor"])
    assert hecho is not None and (hecho.respuesta, hecho.ruta) == ("listo", ["supervisor"])
    assert hecho.terminado is not None and hecho.iniciado == corriendo.iniciado
    assert await almacen.obtener(trabajo.id) == hecho


async def test_transicionar_rechaza_estado_incorrecto(almacen: AlmacenTrabajos) -> None:
    trabajo = await almacen.crear("hola")
    assert await almacen.transicionar(trabajo.id, "WAITING_APPROVAL", "RUNNING") is None
    assert (await almacen.obtener(trabajo.id)).estado == "PENDING"  # type: ignore[union-attr]


async def test_transicionar_inexistente_falla(almacen: AlmacenTrabajos) -> None:
    with pytest.raises(TrabajoInexistenteError):
        await almacen.transicionar("no-existe", "PENDING", "RUNNING")


async def test_transicionar_admite_varios_origenes(almacen: AlmacenTrabajos) -> None:
    trabajo = await almacen.crear("hola")
    await almacen.transicionar(trabajo.id, "PENDING", "RUNNING")
    assert await almacen.transicionar(trabajo.id, ("PENDING", "RUNNING"), "RUNNING") is not None


async def test_transicion_concurrente_solo_gana_una(almacen: AlmacenTrabajos) -> None:
    trabajo = await almacen.crear("hola")
    await almacen.transicionar(trabajo.id, "PENDING", "WAITING_APPROVAL", accion_pendiente={"tipo": "x"})
    await almacen.redis.delete(COLA)
    reanudar = Mensaje(job_id=trabajo.id, tipo="reanudar", decision={"aprobado": True})
    resultados = await asyncio.gather(
        *(almacen.transicionar(trabajo.id, "WAITING_APPROVAL", "RUNNING", encolar=reanudar) for _ in range(5))
    )
    assert sum(r is not None for r in resultados) == 1
    assert await almacen.redis.llen(COLA) == 1  # una sola reanudación encolada


async def test_tomar_y_confirmar_vacian_procesando(almacen: AlmacenTrabajos) -> None:
    trabajo = await almacen.crear("hola")
    mensaje = await almacen.tomar(timeout_s=1)
    assert mensaje == Mensaje(job_id=trabajo.id, tipo="ejecutar")
    assert await almacen.redis.llen(PROCESANDO) == 1
    await almacen.confirmar(mensaje)
    assert await almacen.redis.llen(PROCESANDO) == 0 and await almacen.redis.llen(COLA) == 0


async def test_tomar_respeta_el_orden_de_llegada(almacen: AlmacenTrabajos) -> None:
    primero, segundo = await almacen.crear("uno"), await almacen.crear("dos")
    assert [(await almacen.tomar(1)).job_id for _ in range(2)] == [primero.id, segundo.id]  # type: ignore[union-attr]


async def test_tomar_con_cola_vacia_devuelve_none(almacen: AlmacenTrabajos) -> None:
    assert await almacen.tomar(timeout_s=1) is None


async def test_recuperar_huerfanos_reencola(almacen: AlmacenTrabajos) -> None:
    trabajo = await almacen.crear("hola")
    await almacen.tomar(timeout_s=1)  # el worker lo tomó y murió sin confirmar
    assert await almacen.recuperar_huerfanos() == 1
    assert await almacen.redis.llen(PROCESANDO) == 0
    assert (await almacen.tomar(timeout_s=1)) == Mensaje(job_id=trabajo.id, tipo="ejecutar")


async def test_mensaje_corrupto_se_descarta(almacen: AlmacenTrabajos) -> None:
    await almacen.redis.lpush(COLA, "no es json")
    assert await almacen.tomar(timeout_s=1) is None
    assert await almacen.redis.llen(PROCESANDO) == 0


async def test_confirmar_usa_el_texto_exacto_de_la_cola(almacen: AlmacenTrabajos) -> None:
    # Otro productor pudo serializar el mismo mensaje con otro formato (espacios, orden de claves).
    await almacen.redis.lpush(COLA, '{"tipo": "ejecutar",  "job_id": "abc"}')
    mensaje = await almacen.tomar()
    assert mensaje is not None and mensaje.job_id == "abc"
    await almacen.confirmar(mensaje)
    assert await almacen.redis.llen(PROCESANDO) == 0
