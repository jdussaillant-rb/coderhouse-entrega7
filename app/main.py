"""API REST del orquestador: encola tareas, informa su estado y recibe la aprobación humana.

Uso::

    uvicorn app.main:app --port 8000

Los endpoints solo hablan con Redis (async): nunca corren el grafo ni llaman al
modelo, así que no bloquean el event loop. El trabajo pesado lo hace el worker
(``python -m app.worker``), en otro proceso.

- ``POST /tasks`` → 202 con ``job_id`` (la tarea queda PENDING en la cola).
- ``GET /tasks/{job_id}`` → estado, respuesta, ruta del grafo, acción pendiente, error.
- ``POST /tasks/{job_id}/approve`` → decisión humana sobre la acción crítica (solo en WAITING_APPROVAL;
  con ``APROBACION_TOKEN`` definido exige el header ``X-Revisor-Token``).
- ``GET /health`` → 200 si Redis responde.
"""

from __future__ import annotations

import logging
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.config import Settings
from app.hitl import DecisionHumana
from app.jobs import AlmacenTrabajos, Estado, Mensaje, Trabajo, TrabajoInexistenteError

logger = logging.getLogger("api")

MENSAJE_REDIS_CAIDO = "No se pudo conectar con Redis: revisa REDIS_URL y que el servicio esté arriba."


class NuevaTarea(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    consulta: str = Field(min_length=1, max_length=2000, description="La consulta para el equipo de agentes.")


class TareaCreada(BaseModel):
    job_id: str
    estado: Estado


def crear_app(settings: Settings | None = None, redis: Redis | None = None) -> FastAPI:
    """App con su propio cliente de Redis; los tests le pasan uno falso."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        config = settings or Settings.from_env()
        cliente = redis or Redis.from_url(config.redis_url, decode_responses=True)
        app.state.almacen = AlmacenTrabajos(cliente, config.job_ttl_s)
        app.state.aprobacion_token = config.aprobacion_token
        if not config.aprobacion_token:
            logger.warning("APROBACION_TOKEN vacío: cualquiera que llegue a la API puede aprobar acciones críticas.")
        try:
            yield
        finally:
            if redis is None:  # el cliente es nuestro: lo cerramos
                await cliente.aclose()

    app = FastAPI(
        title="Orquestador multi-agente · Pre-entrega 7",
        description="Encola consultas para el orquestador de la PE6 y pide aprobación humana para emitir créditos.",
        version="0.7.0",
        lifespan=lifespan,
    )
    if redis is not None:  # sin lifespan (por ejemplo, en un test) igual hay almacén
        app.state.almacen = AlmacenTrabajos(redis, (settings or Settings()).job_ttl_s)
        app.state.aprobacion_token = (settings or Settings()).aprobacion_token

    @app.exception_handler(RedisError)
    async def redis_caido(request: Request, exc: RedisError) -> JSONResponse:
        logger.error("Error de Redis en %s %r: %s", request.method, request.url.path, exc)  # %r: sin saltos de línea
        return JSONResponse(status_code=503, content={"detail": MENSAJE_REDIS_CAIDO})

    def exigir_revisor(request: Request, x_revisor_token: str = Header(default="")) -> None:
        esperado: str = request.app.state.aprobacion_token
        if esperado and not secrets.compare_digest(x_revisor_token.encode(), esperado.encode()):
            raise HTTPException(403, "Falta el token de revisor (header X-Revisor-Token) o no es válido.")

    def almacen(request: Request) -> AlmacenTrabajos:
        resultado: AlmacenTrabajos = request.app.state.almacen
        return resultado

    @app.post("/tasks", status_code=202, response_model=TareaCreada)
    async def crear_tarea(
        tarea: NuevaTarea, response: Response, almacen: AlmacenTrabajos = Depends(almacen)
    ) -> TareaCreada:
        trabajo = await almacen.crear(tarea.consulta)
        response.headers["Location"] = f"/tasks/{trabajo.id}"
        return TareaCreada(job_id=trabajo.id, estado=trabajo.estado)

    @app.get("/tasks/{job_id}", response_model=Trabajo)
    async def ver_tarea(job_id: str, almacen: AlmacenTrabajos = Depends(almacen)) -> Trabajo:
        trabajo = await almacen.obtener(job_id)
        if trabajo is None:
            raise HTTPException(404, f"No existe el trabajo {job_id} (o ya venció).")
        return trabajo

    @app.post("/tasks/{job_id}/approve", status_code=202, response_model=Trabajo, dependencies=[Depends(exigir_revisor)])
    async def aprobar(job_id: str, decision: DecisionHumana, almacen: AlmacenTrabajos = Depends(almacen)) -> Trabajo:
        reanudar = Mensaje(job_id=job_id, tipo="reanudar", decision=decision.model_dump())
        try:
            trabajo = await almacen.transicionar(job_id, "WAITING_APPROVAL", "RUNNING", encolar=reanudar, aprobacion=decision.model_dump())
        except TrabajoInexistenteError:
            raise HTTPException(404, f"No existe el trabajo {job_id} (o ya venció).") from None
        if trabajo is None:
            actual = await almacen.obtener(job_id)
            estado = actual.estado if actual else "desconocido"
            raise HTTPException(409, f"El trabajo está en {estado}: solo se aprueba o rechaza en WAITING_APPROVAL.")
        return trabajo

    @app.get("/health")
    async def health(almacen: AlmacenTrabajos = Depends(almacen)) -> dict[str, str]:
        await almacen.redis.ping()
        return {"redis": "ok"}

    return app


app = crear_app()
