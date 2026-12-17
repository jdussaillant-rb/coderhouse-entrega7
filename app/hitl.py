"""Human-in-the-loop: emitir una nota de crédito SLA requiere aprobación humana.

Consultar qué crédito corresponde es inofensivo; **registrarlo** tiene un efecto
secundario (se descuenta de la próxima factura del cliente), así que es la tarea
crítica del sistema. El flujo, después de que la validación aprueba la respuesta:

1. ``detectar_accion``: si la consulta menciona un crédito (filtro sin LLM), un LLM
   con salida estructurada extrae si el usuario **pidió emitirlo** y con qué datos.
   Si la respuesta no pasó la validación, no se propone nada (y la respuesta lo dice).
   El porcentaje tiene que ser el del tramo que ubicó el analista con ``ubicar_en_tramo``
   (no el de la consulta ni el de la tabla del documento) y el monto, si lo hay, el resultado
   de un ``calcular``; si no, no se propone nada. Eso es coherencia entre salidas del modelo,
   no una garantía: los tramos los escribe el analista. El control real es quien aprueba,
   que ve el valor y los tramos usados (``parametros.evidencia``) y verifica el cliente.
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


def ultima_ubicacion(aportes: list[Aporte]) -> dict[str, Any] | None:
    """La última llamada exitosa del analista a ``ubicar_en_tramo``: valor, tramos que usó y tramo resultante."""
    ubicaciones: list[dict[str, Any]] = []
    for aporte in aportes:
        if aporte["agente"] != "analista":
            continue
        for llamada in aporte["llamadas"]:
            if llamada["herramienta"] != "ubicar_en_tramo" or llamada["error"]:
                continue
            try:
                salida = json.loads(llamada["resultado"])
            except json.JSONDecodeError:
                continue
            if isinstance(salida, dict) and "tramo" in salida:
                ubicaciones.append({**llamada["argumentos"], "tramo": str(salida["tramo"])})
    return ubicaciones[-1] if ubicaciones else None


def porcentaje_del_tramo(aportes: list[Aporte]) -> float | None:
    """El porcentaje de crédito del último tramo que ubicó el analista con ``ubicar_en_tramo``.

    Los porcentajes iguales a los límites del tramo (``desde``/``hasta``) no cuentan. 0 si la
    etiqueta dice "sin crédito" o no tiene ningún porcentaje; :class:`TramoIlegibleError` si no
    queda exactamente uno (o si dice "sin crédito" y aun así queda alguno).

    Es la única fuente aceptada para la nota: no la consulta ("emite un crédito del 50 %"),
    no la tabla entera del documento (10, 25 y 50 %), no un cálculo suelto. Qué tramo aplica
    lo decide el analista, como en la regla de conflictos de la PE6. Es un chequeo de
    coherencia entre dos salidas del modelo, no de procedencia: los tramos los escribe el
    analista, así que quien aprueba ve en la propuesta el valor y los tramos que usó.
    ``None`` si el analista no ubicó ningún tramo.
    """
    ubicacion = ultima_ubicacion(aportes)
    if ubicacion is None:
        return None
    etiqueta = ubicacion["tramo"]
    porcentajes = {_numero(n) for n in PATRON_PORCENTAJE.findall(etiqueta)}
    # La etiqueta puede repetir los límites del tramo ("desde 99,0 % hasta el compromiso: 10 %"):
    # esos números son disponibilidad, no crédito.
    limites = _limites_del_tramo(ubicacion)
    candidatos = {p for p in porcentajes if not any(abs(p - limite) < 1e-9 for limite in limites)}
    if PATRON_SIN_CREDITO.search(etiqueta):
        if candidatos:  # "sin crédito (antes 50 %)": no se adivina cuál vale
            raise TramoIlegibleError(etiqueta)
        return 0.0
    if not porcentajes:
        return 0.0  # una etiqueta sin ningún porcentaje no da crédito
    if len(candidatos) != 1:  # ninguno (solo límites) o varios ("10 % de crédito o 25 %")
        raise TramoIlegibleError(etiqueta)
    return candidatos.pop()


class TramoIlegibleError(ValueError):
    """La etiqueta del tramo no dice un único porcentaje de crédito."""


PATRON_SIN_CREDITO = re.compile(r"\bsin\s+cr[ée]dito\b|\bno\s+corresponde\b", re.IGNORECASE)


def _numero(texto: str) -> float:
    return float(texto.replace(",", "."))


def _limites_del_tramo(ubicacion: dict[str, Any]) -> list[float]:
    """Los límites (``desde``/``hasta``) del tramo en el que cayó el valor, según los tramos que pasó el analista."""
    tramos = ubicacion.get("tramos")
    if not isinstance(tramos, list):
        return []
    for tramo in tramos:
        if isinstance(tramo, dict) and tramo.get("etiqueta") == ubicacion["tramo"]:
            return [float(tramo[k]) for k in ("desde", "hasta") if isinstance(tramo.get(k), int | float)]
    return []


def resultados_de_calculo(aportes: list[Aporte]) -> list[float]:
    return [float(s["resultado"]) for s in _salidas(aportes, "calcular") if isinstance(s.get("resultado"), int | float)]


MAX_TRAMOS_EVIDENCIA = 10


def _evidencia(ubicacion: dict[str, Any] | None) -> dict[str, Any] | None:
    """El valor y los tramos que usó el analista, acotados y limpios: los escribió el modelo."""
    if ubicacion is None:
        return None

    def cifra(x: Any) -> float | None:
        return float(x) if isinstance(x, int | float) and not isinstance(x, bool) else None

    tramos = ubicacion.get("tramos")
    return {
        "valor": cifra(ubicacion.get("valor")),
        "tramos": [
            {"etiqueta": _texto_corto(str(tramo.get("etiqueta", "")), 80), "desde": cifra(tramo.get("desde")), "hasta": cifra(tramo.get("hasta"))}
            for tramo in (tramos if isinstance(tramos, list) else [])[:MAX_TRAMOS_EVIDENCIA]
            if isinstance(tramo, dict)
        ],
    }


def _texto_corto(texto: str, maximo: int) -> str:
    """Texto libre del modelo para mostrarle a quien aprueba: una línea, sin caracteres de control, acotado."""
    limpio = " ".join("".join(c if c.isprintable() else " " for c in texto).split())
    return limpio if len(limpio) <= maximo else limpio[: maximo - 1] + "…"


def _cifra(valor: float) -> str:
    return f"{valor:.6f}".rstrip("0").rstrip(".")


def accion_desde_propuesta(propuesta: PropuestaCredito, state: EstadoOrquestador) -> AccionCritica | str | None:
    """La acción a aprobar, un motivo para no proponerla (str) o ``None`` si no se pidió emitir nada."""
    if not propuesta.pide_emitir:
        return None
    if not propuesta.porcentaje or propuesta.porcentaje <= 0:
        return "No se registró ninguna nota de crédito: según la respuesta, no corresponde crédito."
    aportes = state.get("aportes", [])
    try:
        tramo = porcentaje_del_tramo(aportes)
    except TramoIlegibleError as exc:
        return (
            f"No se registró la nota de crédito: el tramo que ubicó el analista ({_texto_corto(str(exc), 80)}) "
            "no dice un único porcentaje de crédito."
        )
    if tramo is None:
        return "No se registró la nota de crédito: el analista no ubicó el tramo de crédito con sus herramientas."
    if tramo <= 0:
        return "No se registró ninguna nota de crédito: según el tramo que ubicó el analista, no corresponde crédito."
    if abs(propuesta.porcentaje - tramo) > 1e-6:
        return (
            f"No se registró la nota de crédito: el {_cifra(propuesta.porcentaje)} % no coincide con el tramo "
            f"que ubicó el analista ({_cifra(tramo)} %)."
        )
    ubicacion = ultima_ubicacion(aportes)
    parametros: dict[str, Any] = {
        "cliente": _texto_corto(propuesta.cliente, 100) or f"cliente del plan {propuesta.plan or 'sin especificar'}",
        "plan": propuesta.plan,
        "periodo": _texto_corto(propuesta.periodo, 40),
        "porcentaje": tramo,
        # Con qué se llegó al porcentaje, para que quien aprueba lo compare con el SLA.
        "evidencia": _evidencia(ubicacion),
    }
    monto = ""
    montos = resultados_de_calculo(aportes)
    if propuesta.monto_usd is not None and any(abs(propuesta.monto_usd - m) <= 0.005 for m in montos):
        parametros["monto_usd"] = propuesta.monto_usd
        monto = f" ({_cifra(propuesta.monto_usd)} USD)"
    periodo = f" de {parametros['periodo']}" if parametros["periodo"] else ""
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
