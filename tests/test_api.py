from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest
from fakeredis import FakeAsyncRedis, FakeServer
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.jobs import COLA, AlmacenTrabajos, Mensaje
from app.main import crear_app

ACCION = {"tipo": "emitir_nota_credito", "resumen": "Emitir nota del 10 %", "motivo": "x", "parametros": {}}


@pytest.fixture
async def redis() -> AsyncIterator[FakeAsyncRedis]:
    cliente = FakeAsyncRedis(decode_responses=True)
    yield cliente
    await cliente.flushall()
    await cliente.aclose()


@pytest.fixture
async def cliente(redis: FakeAsyncRedis) -> AsyncIterator[AsyncClient]:
    app = crear_app(Settings(), redis=redis)
    async with app.router.lifespan_context(app), AsyncClient(transport=ASGITransport(app), base_url="http://test") as c:
        yield c


async def _crear_esperando(redis: FakeAsyncRedis) -> str:
    almacen = AlmacenTrabajos(redis, ttl_s=3600)
    trabajo = await almacen.crear("Emite el crédito")
    await almacen.transicionar(trabajo.id, "PENDING", "RUNNING")
    await almacen.transicionar(trabajo.id, "RUNNING", "WAITING_APPROVAL", accion_pendiente=ACCION)
    await redis.delete(COLA)
    return trabajo.id


async def test_post_encola_y_devuelve_job_id_sin_esperar_al_grafo(cliente: AsyncClient, redis: FakeAsyncRedis) -> None:
    respuesta = await cliente.post("/tasks", json={"consulta": "  ¿Qué crédito le corresponde?  "})
    assert respuesta.status_code == 202
    cuerpo = respuesta.json()
    assert cuerpo["estado"] == "PENDING" and respuesta.headers["location"] == f"/tasks/{cuerpo['job_id']}"
    assert await redis.lrange(COLA, 0, -1) == [Mensaje(job_id=cuerpo["job_id"], tipo="ejecutar").model_dump_json()]

    trabajo = (await cliente.get(f"/tasks/{cuerpo['job_id']}")).json()
    assert (trabajo["estado"], trabajo["consulta"], trabajo["respuesta"]) == ("PENDING", "¿Qué crédito le corresponde?", None)


async def test_cinco_post_concurrentes_dan_cinco_trabajos(cliente: AsyncClient, redis: FakeAsyncRedis) -> None:
    respuestas = await asyncio.gather(*(cliente.post("/tasks", json={"consulta": f"Consulta {i}"}) for i in range(5)))
    assert {r.status_code for r in respuestas} == {202}
    assert len({r.json()["job_id"] for r in respuestas}) == 5 and await redis.llen(COLA) == 5


@pytest.mark.parametrize("cuerpo", [{"consulta": ""}, {"consulta": "   "}, {"consulta": "x" * 2001}, {}, {"otra": "cosa"}])
async def test_consulta_invalida_422(cliente: AsyncClient, cuerpo: dict[str, str]) -> None:
    assert (await cliente.post("/tasks", json=cuerpo)).status_code == 422


async def test_get_inexistente_404(cliente: AsyncClient) -> None:
    respuesta = await cliente.get("/tasks/no-existe")
    assert respuesta.status_code == 404 and "no-existe" in respuesta.json()["detail"]


async def test_approve_pasa_a_running_y_encola_la_reanudacion(cliente: AsyncClient, redis: FakeAsyncRedis) -> None:
    job_id = await _crear_esperando(redis)
    respuesta = await cliente.post(f"/tasks/{job_id}/approve", json={"aprobado": True, "revisor": "ana"})
    assert respuesta.status_code == 202 and respuesta.json()["estado"] == "RUNNING"
    mensaje = Mensaje.model_validate_json((await redis.lrange(COLA, 0, -1))[0])
    assert (mensaje.tipo, mensaje.decision) == ("reanudar", {"aprobado": True, "comentario": "", "revisor": "ana"})


async def test_approve_doble_solo_encola_una_vez(cliente: AsyncClient, redis: FakeAsyncRedis) -> None:
    job_id = await _crear_esperando(redis)
    respuestas = await asyncio.gather(
        *(cliente.post(f"/tasks/{job_id}/approve", json={"aprobado": True}) for _ in range(3))
    )
    assert sorted(r.status_code for r in respuestas) == [202, 409, 409]
    assert await redis.llen(COLA) == 1


async def test_approve_fuera_de_espera_409(cliente: AsyncClient) -> None:
    job_id = (await cliente.post("/tasks", json={"consulta": "Hola"})).json()["job_id"]
    respuesta = await cliente.post(f"/tasks/{job_id}/approve", json={"aprobado": True})
    assert respuesta.status_code == 409 and "PENDING" in respuesta.json()["detail"]


async def test_approve_inexistente_404_y_cuerpo_invalido_422(cliente: AsyncClient, redis: FakeAsyncRedis) -> None:
    assert (await cliente.post("/tasks/no-existe/approve", json={"aprobado": True})).status_code == 404
    job_id = await _crear_esperando(redis)
    assert (await cliente.post(f"/tasks/{job_id}/approve", json={"aprobado": "quizás"})).status_code == 422


async def test_health(cliente: AsyncClient) -> None:
    respuesta = await cliente.get("/health")
    assert respuesta.status_code == 200 and respuesta.json() == {"redis": "ok"}


async def test_redis_caido_503_sin_traceback() -> None:
    servidor = FakeServer()
    servidor.connected = False
    app: FastAPI = crear_app(Settings(), redis=FakeAsyncRedis(server=servidor, decode_responses=True))
    async with AsyncClient(transport=ASGITransport(app), base_url="http://test") as c:
        for respuesta in (await c.get("/health"), await c.post("/tasks", json={"consulta": "Hola"}), await c.get("/tasks/x")):
            assert respuesta.status_code == 503
            assert respuesta.json() == {"detail": "No se pudo conectar con Redis: revisa REDIS_URL y que el servicio esté arriba."}


async def test_approve_con_token_exige_el_header(redis: FakeAsyncRedis) -> None:
    app = crear_app(Settings(aprobacion_token="secreto"), redis=redis)
    job_id = await _crear_esperando(redis)
    async with AsyncClient(transport=ASGITransport(app), base_url="http://test") as c:
        sin = await c.post(f"/tasks/{job_id}/approve", json={"aprobado": True})
        mal = await c.post(f"/tasks/{job_id}/approve", json={"aprobado": True}, headers={"X-Revisor-Token": "otro"})
        assert (sin.status_code, mal.status_code) == (403, 403) and await redis.llen(COLA) == 0
        ok = await c.post(f"/tasks/{job_id}/approve", json={"aprobado": True}, headers={"X-Revisor-Token": "secreto"})
        assert ok.status_code == 202 and await redis.llen(COLA) == 1
        assert (await c.post("/tasks", json={"consulta": "Hola"})).status_code == 202  # encolar no pide token
