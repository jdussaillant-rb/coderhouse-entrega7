"""Piezas comunes a los dos especialistas.

Cada especialista es un agente ReAct de ``langchain.agents.create_agent`` (en
LangGraph 1.x reemplaza a ``langgraph.prebuilt.create_react_agent``, que quedó
deprecado) con sus propias herramientas acotadas. El orquestador lo invoca como
una caja negra: le pasa una sola instrucción, lo deja razonar con sus
herramientas y guarda en el estado compartido un ``Aporte`` con la respuesta y
cada llamada a herramienta.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, ToolException
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph

from app.state import Aporte, Especialista, LlamadaHerramienta

type AgenteReAct = CompiledStateGraph[Any, Any, Any, Any]


def manejar_error_de_herramienta(error: ToolException) -> str:
    """Texto que recibe el modelo cuando una herramienta falla: puede corregir y reintentar."""
    return f"ERROR: {error}"


def preparar_herramientas(herramientas: Sequence[BaseTool]) -> list[BaseTool]:
    """Hace que una ``ToolException`` vuelva al modelo como mensaje en vez de cortar la ejecución."""
    for herramienta in herramientas:
        herramienta.handle_tool_error = manejar_error_de_herramienta
    return list(herramientas)


def crear_agente_react(llm: BaseChatModel, herramientas: Sequence[BaseTool], prompt: str, nombre: str) -> AgenteReAct:
    agente: AgenteReAct = create_agent(llm, preparar_herramientas(herramientas), system_prompt=prompt, name=nombre)
    return agente


def _texto(mensaje: AnyMessage) -> str:
    contenido = mensaje.content
    if isinstance(contenido, str):
        return contenido
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in contenido)


def llamadas_de(mensajes: Sequence[AnyMessage]) -> list[LlamadaHerramienta]:
    """Empareja cada tool call del modelo con el ``ToolMessage`` que la respondió."""
    respuestas = {m.tool_call_id: m for m in mensajes if isinstance(m, ToolMessage)}
    llamadas: list[LlamadaHerramienta] = []
    for mensaje in mensajes:
        if not isinstance(mensaje, AIMessage):
            continue
        for llamada in mensaje.tool_calls:
            respuesta = respuestas.get(llamada["id"] or "")
            llamadas.append(
                LlamadaHerramienta(
                    herramienta=llamada["name"],
                    argumentos=dict(llamada["args"]),
                    resultado=_texto(respuesta) if respuesta else "(sin respuesta)",
                    error=respuesta is not None and respuesta.status == "error",
                )
            )
    return llamadas


def formatear_argumentos(llamada: LlamadaHerramienta) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in llamada["argumentos"].items())


MAX_CARACTERES_RESULTADO = 400  # por resultado parcial; las fichas del investigador son largas


def resultados_parciales(llamadas: Sequence[LlamadaHerramienta]) -> str:
    """Lo que un especialista alcanzó a obtener con sus herramientas antes de agotar sus pasos."""
    lineas = []
    for llamada in llamadas:
        if llamada["error"] or llamada["resultado"] == "(sin respuesta)":
            continue
        argumentos = formatear_argumentos(llamada)
        resultado = " ".join(llamada["resultado"].split())
        if len(resultado) > MAX_CARACTERES_RESULTADO:
            resultado = resultado[:MAX_CARACTERES_RESULTADO] + " […]"
        lineas.append(f"- {llamada['herramienta']}({argumentos}) → {resultado}")
    return "\n".join(lineas)


def con_aporte_anterior(entrada: str, aportes: list[Aporte], agente: Especialista) -> str:
    """Si el supervisor vuelve a delegar en ``agente``, le agrega su último aporte para que lo refine."""
    anteriores = [a for a in aportes if a["agente"] == agente]
    if not anteriores:
        return entrada
    anterior = anteriores[-1]
    if not anterior["completo"]:
        encabezado = (
            "Tu intento anterior quedó incompleto. Reutiliza los resultados que ya obtuviste en vez de repetir esas "
            "llamadas (salvo que necesites un resultado que aparece cortado con […]) y termina lo que falta"
        )
    else:
        encabezado = "Tu aporte anterior (el supervisor pidió refinarlo; corrige o completa lo que haga falta)"
    return f"{entrada}\n\n{encabezado}:\n{anterior['contenido']}"


async def ejecutar_especialista(
    agente: AgenteReAct,
    nombre: Especialista,
    numero: int,
    instruccion: str,
    entrada: str,
    max_pasos: int,
    fuentes_de: Callable[[list[LlamadaHerramienta]], list[str]] = lambda _: [],
) -> Aporte:
    """Corre el agente con ``entrada`` como único mensaje y arma su ``Aporte``.

    Si el agente agota ``max_pasos`` sin responder, el aporte queda marcado como
    incompleto e incluye los resultados que alcanzó a obtener, para que un
    refinamiento siga desde ahí en vez de empezar de cero.
    """
    mensajes: list[AnyMessage] = [HumanMessage(entrada)]
    completo = True
    try:
        async for actualizacion in agente.astream(
            {"messages": mensajes}, {"recursion_limit": max_pasos}, stream_mode="updates"
        ):
            for cambios in actualizacion.values():
                mensajes.extend((cambios or {}).get("messages", []))
    except GraphRecursionError:
        completo = False
    final = mensajes[-1]
    llamadas = llamadas_de(mensajes)
    if completo and isinstance(final, AIMessage) and not final.tool_calls:
        contenido = _texto(final).strip()
    else:
        completo = False
        contenido = f"(El {nombre} agotó sus {max_pasos} pasos sin terminar su respuesta.)"
        if parciales := resultados_parciales(llamadas):
            contenido += f"\nResultados que alcanzó a obtener con sus herramientas:\n{parciales}"
    return Aporte(
        agente=nombre,
        numero=numero,
        instruccion=instruccion,
        contenido=contenido,
        llamadas=llamadas,
        fuentes=fuentes_de(llamadas),
        completo=completo,
    )
