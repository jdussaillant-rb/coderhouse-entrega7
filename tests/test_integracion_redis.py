"""Contra un Redis 8 real (con JSON y Query Engine). Se salta si no está REDIS_URL_INTEGRACION.

    docker compose up -d redis
    REDIS_URL_INTEGRACION=redis://localhost:6379/0 pytest tests/test_integracion_redis.py

Usa claves con TTL de un minuto y no borra nada más.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator

import pytest
from langgraph.checkpoint.redis.aio import AsyncRedisSaver
from redis.asyncio import Redis

from app.base_conocimiento import BaseConocimiento
from app.config import Settings
from app.graph import construir_grafo
from app.hitl import RegistroCreditosRedis
from app.jobs import AlmacenTrabajos, Mensaje
from app.worker import procesar
from tests.fakes import ModeloPorRol
from tests.test_grafo import modelo_flujo_feliz
from tests.test_hitl import CONSULTA_EMITIR, PROPUESTA

URL = os.getenv("REDIS_URL_INTEGRACION", "")
pytestmark = pytest.mark.skipif(not URL, reason="sin REDIS_URL_INTEGRACION (Redis real)")


@pytest.fixture
async def redis() -> AsyncIterator[Redis]:
    cliente = Redis.from_url(URL, decode_responses=True)
    yield cliente
    await cliente.aclose()


async def test_pausa_y_reanudacion_con_redis_real(redis: Redis, base: BaseConocimiento, settings: Settings) -> None:
    almacen = AlmacenTrabajos(redis, ttl_s=60)
    registro = RegistroCreditosRedis(redis)
    trabajo = await almacen.crear(CONSULTA_EMITIR)
    await redis.lrem("cola:tareas", 1, Mensaje(job_id=trabajo.id, tipo="ejecutar").model_dump_json())
    modelo = modelo_flujo_feliz()
    modelo.propuestas = [PROPUESTA]

    async with AsyncRedisSaver(redis_url=URL, ttl={"default_ttl": 1}) as saver:
        grafo = construir_grafo(modelo, base, settings, saver, registro)
        await procesar(Mensaje(job_id=trabajo.id, tipo="ejecutar"), almacen, grafo, settings)
    esperando = await almacen.obtener(trabajo.id)
    assert esperando is not None and esperando.estado == "WAITING_APPROVAL"

    reanudar = Mensaje(job_id=trabajo.id, tipo="reanudar", decision={"aprobado": True, "revisor": "test"})
    await almacen.transicionar(trabajo.id, "WAITING_APPROVAL", "RUNNING")
    async with AsyncRedisSaver(redis_url=URL, ttl={"default_ttl": 1}) as saver:  # otra conexión: "reinicio"
        nuevo = ModeloPorRol()
        await procesar(reanudar, almacen, construir_grafo(nuevo, base, settings, saver, registro), settings)
    final = await almacen.obtener(trabajo.id)
    assert final is not None and final.estado == "COMPLETED" and nuevo.recibidos == {}
    assert final.nota_credito is not None and await redis.get(f"nota_credito:{trabajo.id}") is not None
    await redis.expire(f"nota_credito:{trabajo.id}", 60)
