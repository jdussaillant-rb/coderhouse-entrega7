"""Human-in-the-loop: emitir una nota de crédito SLA requiere aprobación humana.

Consultar qué crédito corresponde es inofensivo; **registrarlo** tiene un efecto
secundario (se descuenta de la próxima factura del cliente), así que es la tarea
crítica del sistema. El flujo, después de que la validación aprueba la respuesta:

1. ``detectar_accion``: si la consulta menciona un crédito (filtro sin LLM), un LLM
   con salida estructurada extrae si el usuario **pidió emitirlo** y con qué datos.
   Si la respuesta no pasó la validación, no se propone nada (y la respuesta lo dice).
   El porcentaje tiene que ser el del tramo que ubicó el analista con ``ubicar_en_tramo``
   (no el de la consulta ni el de la tabla del documento) y el monto, si lo hay, el resultado
   de un ``calcular``; si no, no se propone nada. Quién es el cliente lo controla quien aprueba.
2. ``aprobacion_humana``: ``interrupt()`` detiene el grafo con la propuesta. El estado
   queda en el checkpointer (Redis) hasta que llega la decisión con ``Command(resume=...)``.
3. ``ejecutar_accion``: registra la nota solo si fue aprobada. La clave es el ``thread_id``
   (el ``job_id``), así que reintentar el nodo no duplica la nota.
"""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt
from pydantic import BaseModel, Field
from redis.asyncio import Redis

from app.state import Aporte, EstadoOrquestador

PROMPT_DETECTOR = """Eres quien detecta si el usuario pidió emitir una nota de crédito SLA.
Recibes la consulta del usuario y la respuesta final ya validada del equipo de análisis.

- pide_emitir es true solo si el usuario pide aplicar, emitir, registrar, otorgar o cargar el crédito. Preguntar
  qué crédito corresponde, cuánto sería o si aplica NO es pedir que se emita.
- Copia el porcentaje y el monto tal como aparecen en la respuesta; no calcules nada. Si la respuesta dice que no
  corresponde crédito, porcentaje es 0.
- cliente: cómo identifica la consulta al cliente (nombre, ID o, si no hay, "cliente del plan X")."""


class PropuestaCredito(BaseModel):
    """Salida estructurada del detector."""

    pide_emitir: bool = Field(description="True si el usuario pidió emitir/aplicar/registrar el crédito.")
    cliente: str = Field(default="", description="Cómo identifica la consulta al cliente.")
    plan: Literal["Emprende", "Pyme", "Corporativo"] | None = Field(default=None, description="Plan del cliente.")
    periodo: str = Field(default="", description="Mes o período afectado, si la consulta lo dice.")
    porcentaje: float | None = Field(default=None, description="Porcentaje de crédito según la respuesta.")
    monto_usd: float | None = Field(default=None, description="Monto en USD, solo si la respuesta lo calcula.")


class AccionCritica(BaseModel):
    """Lo que se le muestra a quien aprueba (``accion_pendiente`` del trabajo)."""

    tipo: Literal["emitir_nota_credito"] = "emitir_nota_credito"
    resumen: str
    motivo: str
    parametros: dict[str, Any]


class DecisionHumana(BaseModel):
    """Lo que manda quien revisa con ``POST /tasks/{id}/approve``."""

    aprobado: bool
    comentario: str = Field(default="", max_length=500)
    revisor: str = Field(default="", max_length=100)


class RegistroCreditos(Protocol):
    """Donde quedan las notas de crédito emitidas (el efecto secundario)."""

    async def registrar(self, clave: str, accion: AccionCritica, decision: DecisionHumana) -> str: ...


def _nota(clave: str, accion: AccionCritica, decision: DecisionHumana) -> dict[str, Any]:
    return {
        "id": f"NC-{clave[:8].upper()}",
        "job_id": clave,
        **accion.parametros,
        "aprobada_por": decision.revisor or "sin nombre",
        "comentario": decision.comentario,
        "emitida": datetime.now(UTC).isoformat(),
    }


class RegistroCreditosRedis:
    """Notas en ``nota_credito:{job_id}``; ``SET NX`` hace que registrar dos veces devuelva la misma."""

    def __init__(self, redis: Redis) -> None:
        self.redis = redis

    async def registrar(self, clave: str, accion: AccionCritica, decision: DecisionHumana) -> str:
        nota = _nota(clave, accion, decision)
        if not await self.redis.set(f"nota_credito:{clave}", json.dumps(nota, ensure_ascii=False), nx=True):
            existente = await self.redis.get(f"nota_credito:{clave}")
            return str(json.loads(existente)["id"]) if existente else str(nota["id"])
        return str(nota["id"])


class RegistroCreditosEnMemoria:
    """Para usar el grafo sin Redis (tests y pruebas locales)."""

    def __init__(self) -> None:
        self.notas: dict[str, dict[str, Any]] = {}

    async def registrar(self, clave: str, accion: AccionCritica, decision: DecisionHumana) -> str:
        nota = self.notas.setdefault(clave, _nota(clave, accion, decision))
        return str(nota["id"])


def menciona_credito(texto: str) -> bool:
    """Filtro previo sin LLM: solo las consultas que hablan de créditos pasan por el detector."""
    plano = unicodedata.normalize("NFKD", texto.lower()).encode("ascii", "ignore").decode()
    return "credito" in plano


PATRON_PORCENTAJE = re.compile(r"(\d+(?:[.,]\d+)?)\s*%")


def _salidas(aportes: list[Aporte], herramienta: str) -> list[dict[str, Any]]:
    """Resultados JSON de una herramienta del analista, sin las llamadas que fallaron."""
    salidas: list[dict[str, Any]] = []
    for aporte in aportes:
        if aporte["agente"] != "analista":
            continue
        for llamada in aporte["llamadas"]:
            if llamada["herramienta"] != herramienta or llamada["error"]:
                continue
            try:
                salida = json.loads(llamada["resultado"])
            except json.JSONDecodeError:
                continue
            if isinstance(salida, dict):
                salidas.append(salida)
    return salidas


def porcentaje_del_tramo(aportes: list[Aporte]) -> float | None:
    """El porcentaje del último tramo que ubicó el analista con ``ubicar_en_tramo`` (0 si el tramo no tiene %).

    Es la única fuente válida para la nota: ni la consulta (el usuario no puede dictar
    "emite un crédito del 50 %"), ni el documento (trae la tabla entera, 10, 25 y 50 %),
    ni un cálculo suelto. Qué tramo aplica lo decide el analista, como en la regla de
    conflictos de la PE6. ``None`` si el analista no ubicó ningún tramo.
    """
    tramos = [str(s["tramo"]) for s in _salidas(aportes, "ubicar_en_tramo") if "tramo" in s]
    if not tramos:
        return None
    coincidencia = PATRON_PORCENTAJE.search(tramos[-1])
    return float(coincidencia.group(1).replace(",", ".")) if coincidencia else 0.0


def resultados_de_calculo(aportes: list[Aporte]) -> list[float]:
    return [float(s["resultado"]) for s in _salidas(aportes, "calcular") if isinstance(s.get("resultado"), int | float)]


def _cifra(valor: float) -> str:
    return f"{valor:.6f}".rstrip("0").rstrip(".")


def accion_desde_propuesta(propuesta: PropuestaCredito, state: EstadoOrquestador) -> AccionCritica | str | None:
    """La acción a aprobar, un motivo para no proponerla (str) o ``None`` si no se pidió emitir nada."""
    if not propuesta.pide_emitir:
        return None
    if not propuesta.porcentaje or propuesta.porcentaje <= 0:
        return "No se registró ninguna nota de crédito: según la respuesta, no corresponde crédito."
    aportes = state.get("aportes", [])
    tramo = porcentaje_del_tramo(aportes)
    if tramo is None:
        return "No se registró la nota de crédito: el analista no ubicó el tramo de crédito con sus herramientas."
    if tramo <= 0:
        return "No se registró ninguna nota de crédito: según el tramo que ubicó el analista, no corresponde crédito."
    if abs(propuesta.porcentaje - tramo) > 1e-6:
        return (
            f"No se registró la nota de crédito: el {_cifra(propuesta.porcentaje)} % no coincide con el tramo "
            f"que ubicó el analista ({_cifra(tramo)} %)."
        )
    parametros: dict[str, Any] = {
        "cliente": propuesta.cliente or f"cliente del plan {propuesta.plan or 'sin especificar'}",
        "plan": propuesta.plan,
        "periodo": propuesta.periodo,
        "porcentaje": tramo,
    }
    monto = ""
    montos = resultados_de_calculo(aportes)
    if propuesta.monto_usd is not None and any(abs(propuesta.monto_usd - m) <= 0.005 for m in montos):
        parametros["monto_usd"] = propuesta.monto_usd
        monto = f" ({_cifra(propuesta.monto_usd)} USD)"
    periodo = f" de {propuesta.periodo}" if propuesta.periodo else ""
    return AccionCritica(
        resumen=f"Emitir una nota de crédito del {_cifra(tramo)} %{monto} sobre la factura{periodo} "
        f"para {parametros['cliente']}.",
        motivo="Registrar un crédito tiene efecto en la facturación del cliente: requiere aprobación humana.",
        parametros=parametros,
    )


def crear_nodo_detectar_accion(llm: BaseChatModel) -> Any:
    detectar = llm.with_structured_output(PropuestaCredito)

    async def detectar_accion(state: EstadoOrquestador) -> dict[str, Any]:
        if not menciona_credito(state["consulta"]):
            return {}
        entrada = f"Consulta del usuario: {state['consulta']}\n\nRespuesta final:\n{state.get('respuesta_final', '')}"
        propuesta = await detectar.ainvoke([SystemMessage(PROMPT_DETECTOR), HumanMessage(entrada)])
        if not isinstance(propuesta, PropuestaCredito):  # pragma: no cover - contrato de with_structured_output
            raise TypeError(f"el detector devolvió {type(propuesta).__name__}")
        validaciones = state.get("validaciones", [])
        if propuesta.pide_emitir and not (validaciones and validaciones[-1]["aprobada"]):
            # Un efecto secundario nunca se apoya en una respuesta que no pasó la validación.
            aviso = "No se propuso emitir la nota de crédito: la respuesta no pasó la validación automática."
            return {"respuesta_final": f"{state.get('respuesta_final', '')}\n\n{aviso}"}
        resultado = accion_desde_propuesta(propuesta, state)
        if isinstance(resultado, AccionCritica):
            return {"accion_critica": resultado.model_dump()}
        if isinstance(resultado, str):
            return {"respuesta_final": f"{state.get('respuesta_final', '')}\n\n{resultado}"}
        return {}

    return detectar_accion


def enrutar_desde_detectar(state: EstadoOrquestador) -> Literal["aprobacion_humana", "__end__"]:
    return "aprobacion_humana" if state.get("accion_critica") else "__end__"


async def aprobacion_humana(state: EstadoOrquestador) -> dict[str, Any]:
    """Pausa obligatoria: el grafo se detiene acá hasta que llega ``Command(resume=DecisionHumana)``."""
    decision = interrupt(state["accion_critica"])
    return {"decision_humana": DecisionHumana.model_validate(decision).model_dump()}


def crear_nodo_ejecutar_accion(registro: RegistroCreditos) -> Any:
    async def ejecutar_accion(state: EstadoOrquestador, config: RunnableConfig) -> dict[str, Any]:
        accion = AccionCritica.model_validate(state["accion_critica"])
        decision = DecisionHumana.model_validate(state["decision_humana"])
        respuesta = state.get("respuesta_final", "")
        if not decision.aprobado:
            comentario = f" Comentario: {decision.comentario}" if decision.comentario else ""
            return {"respuesta_final": f"{respuesta}\n\nLa nota de crédito no se emitió: la rechazó quien revisó.{comentario}"}
        clave = str(config.get("configurable", {}).get("thread_id", "sin-hilo"))
        id_nota = await registro.registrar(clave, accion, decision)
        detalle = accion.resumen.removeprefix("Emitir una nota de crédito del ")
        return {"nota_credito": id_nota, "respuesta_final": f"{respuesta}\n\nNota de crédito {id_nota} registrada: {detalle}"}

    return ejecutar_accion
