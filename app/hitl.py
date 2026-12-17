"""Human-in-the-loop: emitir una nota de crédito SLA requiere aprobación humana.

Consultar qué crédito corresponde es inofensivo; **registrarlo** tiene un efecto
secundario (se descuenta de la próxima factura del cliente), así que es la tarea
crítica del sistema. El flujo, después de que la validación aprueba la respuesta:

1. ``detectar_accion``: si la consulta menciona un crédito (filtro sin LLM), un LLM
   con salida estructurada extrae si el usuario **pidió emitirlo** y con qué datos.
   Si la respuesta no pasó la validación, no se propone nada (y la respuesta lo dice).
   El porcentaje no lo decide ningún modelo. El detector copia de la consulta los datos
   (horas y minutos de caída, días del mes), el código calcula la
   disponibilidad y aplica la regla del SLA (:mod:`app.politica_credito`), y el porcentaje
   de la respuesta tiene que coincidir; el monto, si lo hay, tiene que ser el resultado de
   un ``calcular``. Si algo no coincide, no se propone nada y la respuesta dice por qué.
   Quien aprueba ve los datos, el cálculo y la regla (``parametros.evidencia``) y verifica
   lo que el código no puede: el cliente y que la caída informada sea la real.
2. ``aprobacion_humana``: ``interrupt()`` detiene el grafo con la propuesta. El estado
   queda en el checkpointer (Redis) hasta que llega la decisión con ``Command(resume=...)``.
3. ``ejecutar_accion``: registra la nota solo si fue aprobada. La clave es el ``thread_id``
   (el ``job_id``), así que reintentar el nodo no duplica la nota.
"""

from __future__ import annotations

import json
import math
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

from app.politica_credito import FUENTE, cifra, credito_segun_sla, disponibilidad_mensual, minutos_de_caida
from app.state import Aporte, EstadoOrquestador

PROMPT_DETECTOR = """Eres quien detecta si el usuario pidió emitir una nota de crédito SLA.
Recibes la consulta del usuario y la respuesta final ya validada del equipo de análisis.

- pide_emitir es true solo si el usuario pide aplicar, emitir, registrar, otorgar o cargar el crédito. Preguntar
  qué crédito corresponde, cuánto sería o si aplica NO es pedir que se emita.
- Copia el porcentaje y el monto tal como aparecen en la respuesta; no calcules nada. Si la respuesta dice que no
  corresponde crédito, porcentaje es 0.
- cliente: cómo identifica la consulta al cliente (nombre, ID o, si no hay, "cliente del plan X").
- La caída (horas, minutos) y los días del mes se copian de la CONSULTA, no de la
  respuesta: son los datos que dio el usuario. Copia los números tal como están escritos, sin convertir
  ni sumar ("2 h 10 min": horas 2, minutos 10; "130 minutos": minutos 130). Solo cuenta la caída no
  programada. Si la consulta nombra el mes pero no sus días, usa los días de ese mes."""


class PropuestaCredito(BaseModel):
    """Salida estructurada del detector."""

    pide_emitir: bool = Field(description="True si el usuario pidió emitir/aplicar/registrar el crédito.")
    cliente: str = Field(default="", description="Cómo identifica la consulta al cliente.")
    plan: Literal["Emprende", "Pyme", "Corporativo"] | None = Field(default=None, description="Plan del cliente.")
    periodo: str = Field(default="", description="Mes o período afectado, si la consulta lo dice.")
    porcentaje: float | None = Field(default=None, description="Porcentaje de crédito según la respuesta.")
    monto_usd: float | None = Field(default=None, description="Monto en USD, solo si la respuesta lo calcula.")
    caida_horas: float | None = Field(default=None, description="Horas de caída no programada, como las escribe la consulta.")
    caida_minutos: float | None = Field(default=None, description="Minutos de caída no programada (además de las horas), como los escribe la consulta.")
    dias_del_mes: int | None = Field(default=None, description="Días del mes afectado, según la consulta.")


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
    return "credito" in plano(texto)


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


def resultados_de_calculo(aportes: list[Aporte]) -> list[float]:
    return [float(s["resultado"]) for s in _salidas(aportes, "calcular") if isinstance(s.get("resultado"), int | float)]


MESES = {
    "enero": {31}, "febrero": {28, 29}, "marzo": {31}, "abril": {30}, "mayo": {31}, "junio": {30}, "julio": {31},
    "agosto": {31}, "septiembre": {30}, "setiembre": {30}, "octubre": {31}, "noviembre": {30}, "diciembre": {31},
}
# Un número seguido de su unidad ("2 h", "10 min", "130 minutos", "30 días"), sobre el texto sin tildes.
UNIDADES = {"horas": r"(?:h|hs|hrs?|horas?)", "minutos": r"(?:min|mins|minutos?)", "dias": r"dias?"}
# Punto de miles solo en grupos de tres cifras: "1.500" son 1500, "1.5" no son 15.
PATRON_MILES = re.compile(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?")


def plano(texto: str) -> str:
    """En minúsculas y sin tildes, para buscar palabras sin depender de cómo se escribieron."""
    return unicodedata.normalize("NFKD", texto.lower()).encode("ascii", "ignore").decode()


def cantidades(texto: str, unidad: str) -> set[float]:
    """Los números que el texto escribe con esa unidad, con coma o punto decimal y con punto de miles."""
    numeros: set[float] = set()
    for coincidencia in re.finditer(rf"(\d[\d.,]*)[ \t]*{UNIDADES[unidad]}(?![a-z])", plano(texto)):
        token = coincidencia.group(1).rstrip(".,")
        lecturas = [token.replace(",", ".")]
        if PATRON_MILES.fullmatch(token):  # "1.500" son 1500; "12.5" no son 125
            lecturas.append(token.replace(".", "").replace(",", "."))
        for lectura in lecturas:
            try:
                numeros.add(float(lectura))
            except ValueError:
                pass
    return numeros


def dato_ajeno_a_la_consulta(propuesta: PropuestaCredito, consulta: str) -> str | None:
    """Qué dato de caída el detector no sacó de la consulta (por ejemplo, de la respuesta), o ``None``.

    Las horas y los minutos distintos de 0 tienen que estar escritos con cifras y su unidad
    ("2 h 10 min", "130 minutos"); un número suelto, como un ID, no cuenta. Si la consulta
    nombra un mes, los días tienen que ser los de ese mes; si no, tienen que estar escritos
    ("30 días"). "Una hora" o "media hora" no se reconocen: se rechaza, que es el lado seguro.
    """
    for unidad, nombre, valor in (
        ("horas", "la caída en horas", propuesta.caida_horas),
        ("minutos", "la caída en minutos", propuesta.caida_minutos),
    ):
        if valor and valor not in cantidades(consulta, unidad):
            return f"{nombre} ({cifra(valor)}) no está escrita en la consulta con cifras y su unidad"
    dias = propuesta.dias_del_mes
    if dias is None:
        return None
    meses = [posibles for mes, posibles in MESES.items() if re.search(rf"\b{mes}\b", plano(consulta))]
    if meses:
        if not any(dias in posibles for posibles in meses):
            return f"los {cifra(dias)} días del mes no coinciden con el mes que nombra la consulta"
    elif dias not in cantidades(consulta, "dias"):
        return f"los {cifra(dias)} días del mes no están en la consulta (ni como \"{cifra(dias)} días\" ni con el nombre del mes)"
    return None


def _texto_corto(texto: str, maximo: int) -> str:
    """Texto libre del modelo para mostrarle a quien aprueba: una línea, sin caracteres de control, acotado."""
    limpio = " ".join("".join(c if c.isprintable() else " " for c in texto).split())
    return limpio if len(limpio) <= maximo else limpio[: maximo - 1] + "…"


def accion_desde_propuesta(propuesta: PropuestaCredito, state: EstadoOrquestador) -> AccionCritica | str | None:
    """La acción a aprobar, un motivo para no proponerla (str) o ``None`` si no se pidió emitir nada."""
    if not propuesta.pide_emitir:
        return None
    aportes = state.get("aportes", [])
    faltan = [
        dato
        for dato, falta in (
            ("cuánto duró la caída", propuesta.caida_horas is None and propuesta.caida_minutos is None),
            ("los días del mes", propuesta.dias_del_mes is None),
        )
        if falta
    ]
    if faltan:
        return f"No se registró la nota de crédito: la consulta no dice {' ni '.join(faltan)}, y sin eso no se puede aplicar la regla del SLA."
    if propuesta.plan is None:
        return "No se registró la nota de crédito: falta el plan del cliente, y sin él no se sabe qué disponibilidad se le comprometió."
    ajeno = dato_ajeno_a_la_consulta(propuesta, state["consulta"])
    if ajeno is not None:
        return f"No se registró la nota de crédito: {ajeno}."
    assert propuesta.dias_del_mes is not None  # lo garantiza el chequeo de faltantes
    try:
        caida_min = minutos_de_caida(propuesta.caida_horas, propuesta.caida_minutos)
        disponibilidad = disponibilidad_mensual(caida_min, propuesta.dias_del_mes)
    except ValueError as exc:
        return f"No se registró la nota de crédito: los datos de caída no sirven ({exc})."
    credito = credito_segun_sla(disponibilidad, propuesta.plan)  # 0 ≤ disponibilidad ≤ 100 por construcción
    if propuesta.porcentaje is not None and not math.isfinite(propuesta.porcentaje):
        return "No se registró la nota de crédito: el porcentaje de la respuesta no es un número."
    segun_respuesta = propuesta.porcentaje or 0.0
    caso = f"{cifra(disponibilidad)} % de disponibilidad en el plan {propuesta.plan}"
    if credito.porcentaje <= 0:
        aviso = f" La respuesta decía {cifra(segun_respuesta)} %: revísala." if segun_respuesta > 0 else ""
        return f"No se registró ninguna nota de crédito: con {caso}, se cumple el compromiso ({cifra(credito.compromiso)} %).{aviso}"
    if abs(segun_respuesta - credito.porcentaje) > 1e-6:
        dice = f"el {cifra(segun_respuesta)} %" if segun_respuesta > 0 else "que no corresponde crédito"
        return (
            f"No se registró la nota de crédito: la respuesta dice {dice}, pero el SLA fija "
            f"{cifra(credito.porcentaje)} % para {caso}. Revisa la respuesta."
        )
    parametros: dict[str, Any] = {
        "cliente": _texto_corto(propuesta.cliente, 100) or f"cliente del plan {propuesta.plan}",
        "plan": propuesta.plan,
        "periodo": _texto_corto(propuesta.periodo, 40),
        "porcentaje": credito.porcentaje,
        # Quien aprueba verifica los datos de la consulta; el cálculo y la regla son del código.
        "evidencia": {
            "caida_min": caida_min,
            "dias_del_mes": propuesta.dias_del_mes,
            "disponibilidad_pct": round(disponibilidad, 6),  # la misma precisión con la que decide la regla
            "compromiso_pct": credito.compromiso,
            "regla": credito.regla,
            "fuente": FUENTE,
        },
    }
    monto = ""
    montos = resultados_de_calculo(aportes)
    if propuesta.monto_usd is not None and any(abs(propuesta.monto_usd - m) <= 0.005 for m in montos):
        parametros["monto_usd"] = propuesta.monto_usd
        monto = f" ({cifra(propuesta.monto_usd)} USD)"
    periodo = f" de {parametros['periodo']}" if parametros["periodo"] else ""
    return AccionCritica(
        resumen=f"Emitir una nota de crédito del {cifra(credito.porcentaje)} %{monto} sobre la factura{periodo} "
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
