"""Estado de los trabajos y cola de tareas, ambos en Redis.

- Cada trabajo es un JSON en ``trabajo:{id}`` que vence a los ``ttl_s`` de su última escritura.
- Todo cambio de estado pasa por :meth:`AlmacenTrabajos.transicionar`, que es atómico
  (``WATCH``/``MULTI``): solo cambia si el estado actual es el esperado. Así dos
  aprobaciones simultáneas no pueden reanudar dos veces el mismo trabajo.
- La cola es una lista (``cola:tareas``). El worker toma mensajes con ``BLMOVE`` hacia
  ``cola:procesando`` y los borra de ahí recién al terminar (:meth:`confirmar`). Si el
  worker muere a mitad de un trabajo, el mensaje sigue en ``cola:procesando`` y
  :meth:`recuperar_huerfanos` lo devuelve a la cola cuando arranca de nuevo.
"""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, PrivateAttr, ValidationError
from redis.asyncio import Redis
from redis.exceptions import WatchError

logger = logging.getLogger("api.jobs")

type Estado = Literal["PENDING", "RUNNING", "WAITING_APPROVAL", "COMPLETED", "FAILED"]
ESTADOS_TERMINALES: frozenset[Estado] = frozenset({"COMPLETED", "FAILED"})

COLA = "cola:tareas"
PROCESANDO = "cola:procesando"


def _clave(job_id: str) -> str:
    return f"trabajo:{job_id}"


def _ahora() -> datetime:
    return datetime.now(UTC)


class TrabajoInexistenteError(KeyError):
    """No hay un trabajo con ese ID (o ya venció)."""


class Trabajo(BaseModel):
    """Lo que devuelve ``GET /tasks/{id}``."""

    id: str
    consulta: str
    estado: Estado
    creado: datetime
    iniciado: datetime | None = None
    terminado: datetime | None = None
    respuesta: str | None = None
    ruta: list[str] = Field(default_factory=list)
    accion_pendiente: dict[str, Any] | None = None  # lo que espera aprobación (WAITING_APPROVAL)
    aprobacion: dict[str, Any] | None = None  # la decisión humana, una vez tomada
    nota_credito: str | None = None  # ID de la nota registrada, si se aprobó
    error: str | None = None  # mensaje de una línea si terminó en FAILED


class Mensaje(BaseModel):
    """Un pedido para el worker: correr un trabajo nuevo o reanudarlo tras la aprobación."""

    job_id: str
    tipo: Literal["ejecutar", "reanudar"]
    decision: dict[str, Any] | None = None
    # El texto tal como salió de la cola: confirmar lo borra con LREM, que compara texto exacto.
    _crudo: str | None = PrivateAttr(default=None)

    def __eq__(self, otro: object) -> bool:  # el texto crudo no cuenta: dos mensajes iguales lo son
        return isinstance(otro, Mensaje) and self.model_dump() == otro.model_dump()

    __hash__ = None  # type: ignore[assignment]  # mutable, como cualquier BaseModel


class AlmacenTrabajos:
    def __init__(self, redis: Redis, ttl_s: int) -> None:
        self.redis = redis
        self.ttl_s = ttl_s

    async def crear(self, consulta: str) -> Trabajo:
        """Guarda el trabajo en PENDING y lo encola, en una sola transacción."""
        trabajo = Trabajo(id=str(uuid.uuid4()), consulta=consulta, estado="PENDING", creado=_ahora())
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.set(_clave(trabajo.id), trabajo.model_dump_json(), ex=self.ttl_s)
            pipe.lpush(COLA, Mensaje(job_id=trabajo.id, tipo="ejecutar").model_dump_json())
            await pipe.execute()
        return trabajo

    async def obtener(self, job_id: str) -> Trabajo | None:
        crudo = await self.redis.get(_clave(job_id))
        return Trabajo.model_validate_json(crudo) if crudo else None

    async def transicionar(
        self,
        job_id: str,
        desde: Estado | tuple[Estado, ...],
        hacia: Estado,
        encolar: Mensaje | None = None,
        **campos: Any,
    ) -> Trabajo | None:
        """Pasa el trabajo de ``desde`` a ``hacia`` y actualiza ``campos``; opcionalmente encola un mensaje.

        Devuelve el trabajo actualizado, o ``None`` si su estado no era ``desde``
        (en ese caso no cambia nada ni encola). Falla si el trabajo no existe.
        """
        origenes = (desde,) if isinstance(desde, str) else desde
        clave = _clave(job_id)
        async with self.redis.pipeline(transaction=True) as pipe:
            while True:
                try:
                    await pipe.watch(clave)
                    crudo = await pipe.get(clave)
                    if not crudo:
                        raise TrabajoInexistenteError(job_id)
                    actual = Trabajo.model_validate_json(crudo)
                    if actual.estado not in origenes:
                        return None
                    cambios: dict[str, Any] = {"estado": hacia, **campos}
                    if hacia == "RUNNING" and actual.iniciado is None:
                        cambios["iniciado"] = _ahora()
                    if hacia in ESTADOS_TERMINALES:
                        cambios["terminado"] = _ahora()
                    nuevo = actual.model_copy(update=cambios)
                    nuevo = Trabajo.model_validate(nuevo.model_dump())  # valida los campos actualizados
                    pipe.multi()  # type: ignore[no-untyped-call]  # redis-py no lo anota
                    pipe.set(clave, nuevo.model_dump_json(), ex=self.ttl_s)
                    if encolar is not None:
                        pipe.lpush(COLA, encolar.model_dump_json())
                    await pipe.execute()
                    return nuevo
                except WatchError:
                    continue  # otro cliente lo cambió entre el GET y el EXEC: se vuelve a leer

    async def encolar(self, mensaje: Mensaje) -> None:
        await self.redis.lpush(COLA, mensaje.model_dump_json())

    async def tomar(self, timeout_s: int = 1) -> Mensaje | None:
        """El mensaje más viejo de la cola, que queda en ``cola:procesando`` hasta :meth:`confirmar`."""
        crudo = await self.redis.blmove(COLA, PROCESANDO, timeout_s, "RIGHT", "LEFT")
        if crudo is None:
            return None
        if isinstance(crudo, bytes):
            crudo = crudo.decode()
        try:
            mensaje = Mensaje.model_validate_json(crudo)
        except ValidationError:
            logger.warning("Mensaje inválido descartado de la cola: %.200r", crudo)
            await self.redis.lrem(PROCESANDO, 1, crudo)
            return None
        mensaje._crudo = crudo
        return mensaje

    async def confirmar(self, mensaje: Mensaje) -> None:
        await self.redis.lrem(PROCESANDO, 1, mensaje._crudo or mensaje.model_dump_json())

    async def recuperar_huerfanos(self) -> int:
        """Devuelve a la cola lo que quedó en ``cola:procesando`` (el worker murió a mitad).

        Se llama al arrancar el worker. Supone un solo proceso worker: con varios,
        uno podría devolver a la cola mensajes que otro todavía está procesando.
        """
        recuperados = 0
        while await self.redis.lmove(PROCESANDO, COLA, "RIGHT", "RIGHT") is not None:
            recuperados += 1
        return recuperados
