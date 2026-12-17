"""Grafo del orquestador multi-agente (topología jerárquica con supervisor) con aprobación humana.

::

    START ─► supervisor ──(Literal)──► investigador ──┐
               ▲   │                   analista ──────┤
               └───┼──────────────────────────────────┘ (vuelven al supervisor)
                   └──► sintetizador ◄──┐
                             │          │ rechazada y quedan intentos
                             ▼          │
                         validacion ────┴──► detectar_accion ──► END
                                                   │ pidió emitir un crédito respaldado
                                                   ▼
                                          aprobacion_humana (interrupt) ──► ejecutar_accion ──► END

``supervisor`` decide con salida estructurada; las aristas condicionales leen
``siguiente_agente`` y devuelven el nombre del nodo con un tipo ``Literal``.
Con un checkpointer (Redis en producción) cada paso queda guardado bajo el
``thread_id`` del trabajo: la pausa de ``aprobacion_humana`` puede durar lo que
haga falta y una ejecución cortada se retoma desde el último paso completo.
"""

from __future__ import annotations

import time
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.agents.analyst_agent import crear_nodo_analista
from app.agents.especialista import formatear_argumentos
from app.agents.research_agent import crear_nodo_investigador
from app.agents.supervisor import crear_nodo_supervisor, enrutar_desde_supervisor
from app.agents.synthesizer import crear_nodo_sintetizador
from app.base_conocimiento import BaseConocimiento
from app.config import Settings
from app.hitl import (
    DecisionHumana,
    RegistroCreditos,
    RegistroCreditosEnMemoria,
    aprobacion_humana,
    crear_nodo_detectar_accion,
    crear_nodo_ejecutar_accion,
    enrutar_desde_detectar,
)
from app.state import Aporte, Decision, EstadoOrquestador, Validacion
from app.validation import citas_en, crear_nodo_validacion, enrutar_desde_validacion

type Grafo = CompiledStateGraph[EstadoOrquestador, None, EstadoOrquestador, EstadoOrquestador]


def construir_grafo(
    llm: BaseChatModel,
    base: BaseConocimiento,
    settings: Settings,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    registro: RegistroCreditos | None = None,
) -> Grafo:
    """Grafo compilado. Sin ``checkpointer`` corre igual, pero no puede pausar para aprobación."""
    grafo = StateGraph(EstadoOrquestador)
    grafo.add_node("supervisor", crear_nodo_supervisor(llm, settings.max_delegaciones))
    grafo.add_node(
        "investigador", crear_nodo_investigador(llm, base, settings.busqueda_k, settings.especialista_max_pasos)
    )
    grafo.add_node("analista", crear_nodo_analista(llm, settings.especialista_max_pasos))
    grafo.add_node("sintetizador", crear_nodo_sintetizador(llm))
    grafo.add_node("validacion", crear_nodo_validacion(settings.max_intentos_sintesis))
    grafo.add_node("detectar_accion", crear_nodo_detectar_accion(llm))
    grafo.add_node("aprobacion_humana", aprobacion_humana)
    grafo.add_node("ejecutar_accion", crear_nodo_ejecutar_accion(registro or RegistroCreditosEnMemoria()))

    grafo.add_edge(START, "supervisor")
    grafo.add_conditional_edges("supervisor", enrutar_desde_supervisor, ["investigador", "analista", "sintetizador"])
    grafo.add_edge("investigador", "supervisor")
    grafo.add_edge("analista", "supervisor")
    grafo.add_edge("sintetizador", "validacion")
    grafo.add_conditional_edges(
        "validacion", enrutar_desde_validacion, {"sintetizador": "sintetizador", END: "detectar_accion"}
    )
    grafo.add_conditional_edges("detectar_accion", enrutar_desde_detectar, ["aprobacion_humana", END])
    grafo.add_edge("aprobacion_humana", "ejecutar_accion")
    grafo.add_edge("ejecutar_accion", END)
    return grafo.compile(checkpointer=checkpointer)


def limite_de_pasos(settings: Settings) -> int:
    """``recursion_limit`` del grafo: el peor camino que permiten las reglas de parada, más margen.

    Cada delegación usa 2 pasos (supervisor + especialista), la decisión de
    finalizar 1 y cada intento de síntesis 2 (sintetizador + validación). Las
    reglas de parada cortan antes; esto es solo la red de seguridad. Al final
    suman hasta 3 pasos los nodos de la aprobación humana.
    """
    return 2 * settings.max_delegaciones + 1 + 2 * settings.max_intentos_sintesis + 2 + 3


class Ejecucion(BaseModel):
    """Resultado de una consulta, con todo lo necesario para auditar el flujo."""

    consulta: str
    respuesta: str = ""
    ruta: list[str] = Field(default_factory=list)  # nodos en el orden en que corrieron
    decisiones: list[Decision] = Field(default_factory=list)
    aportes: list[Aporte] = Field(default_factory=list)
    validaciones: list[Validacion] = Field(default_factory=list)
    citas: list[str] = Field(default_factory=list)
    duracion_s: float = 0.0
    pendiente: dict[str, Any] | None = None  # la acción que espera aprobación (el grafo quedó en pausa)
    decision: dict[str, Any] | None = None  # la decisión humana, si ya la hubo
    nota_credito: str | None = None  # ID de la nota registrada, si se aprobó

    @property
    def validada(self) -> bool:
        return bool(self.validaciones) and self.validaciones[-1]["aprobada"]

    def herramientas(self, agente: str) -> list[str]:
        return [c["herramienta"] for a in self.aportes if a["agente"] == agente for c in a["llamadas"]]


def _config(recursion_limit: int, job_id: str | None) -> RunnableConfig:
    config: RunnableConfig = {"recursion_limit": recursion_limit}
    if job_id is not None:
        config["configurable"] = {"thread_id": job_id}
    return config


async def _correr(grafo: Grafo, entrada: Any, ejecucion: Ejecucion, config: RunnableConfig) -> Ejecucion:
    """Avanza el grafo desde ``entrada`` y va registrando lo que produce cada nodo."""
    inicio = time.perf_counter()
    async for actualizacion in grafo.astream(entrada, config, stream_mode="updates"):
        for nodo, cambios in actualizacion.items():
            if nodo == "__interrupt__":  # el grafo se detuvo en aprobacion_humana
                ejecucion.pendiente = dict(cambios[0].value)
                continue
            ejecucion.ruta.append(nodo)
            cambios = cambios or {}
            ejecucion.decisiones.extend(cambios.get("decisiones", []))
            ejecucion.aportes.extend(cambios.get("aportes", []))
            ejecucion.validaciones.extend(cambios.get("validaciones", []))
            if "respuesta_final" in cambios:
                ejecucion.respuesta = cambios["respuesta_final"]
            if "decision_humana" in cambios:
                ejecucion.decision = cambios["decision_humana"]
            if "nota_credito" in cambios:
                ejecucion.nota_credito = cambios["nota_credito"]
    ejecucion.citas = citas_en(ejecucion.respuesta)
    ejecucion.duracion_s = round(time.perf_counter() - inicio, 2)
    return ejecucion


async def ejecutar(grafo: Grafo, consulta: str, recursion_limit: int, job_id: str | None = None) -> Ejecucion:
    """Corre una consulta nueva. Con ``job_id`` (y un checkpointer) cada paso queda guardado en ese hilo."""
    entrada = EstadoOrquestador(messages=[HumanMessage(consulta)], consulta=consulta, delegaciones=0, tarea_completada=False)
    return await _correr(grafo, entrada, Ejecucion(consulta=consulta), _config(recursion_limit, job_id))


async def reanudar(
    grafo: Grafo, job_id: str, consulta: str, decision: DecisionHumana, recursion_limit: int
) -> Ejecucion:
    """Sigue un grafo pausado en ``aprobacion_humana`` con la decisión de quien revisó."""
    entrada: Command[Any] = Command(resume=decision.model_dump())
    return await _correr(grafo, entrada, Ejecucion(consulta=consulta), _config(recursion_limit, job_id))


async def retomar(grafo: Grafo, job_id: str, consulta: str, recursion_limit: int) -> Ejecucion:
    """Sigue una ejecución cortada (el worker murió) desde su último checkpoint, sin repetir pasos."""
    return await _correr(grafo, None, Ejecucion(consulta=consulta), _config(recursion_limit, job_id))


def _recortar(texto: str, largo: int = 160) -> str:
    plano = " ".join(texto.split())
    return plano if len(plano) <= largo else plano[: largo - 1] + "…"


def formatear_traza(ejecucion: Ejecucion, detalle: int = 160) -> str:
    """Traza legible: cada decisión del supervisor, cada aporte y cada validación, en orden."""
    lineas = [f'Consulta: "{ejecucion.consulta}"']
    decisiones, aportes, validaciones = iter(ejecucion.decisiones), iter(ejecucion.aportes), iter(ejecucion.validaciones)
    for nodo in ejecucion.ruta:
        if nodo == "supervisor":
            d = next(decisiones)
            marca = " (parada forzada)" if d["forzada"] else ""
            lineas.append(f"  supervisor → {d['siguiente']}{marca}: {_recortar(d['razon'], detalle)}")
            if d["instruccion"]:
                lineas.append(f'      instrucción: "{_recortar(d["instruccion"], detalle)}"')
        elif nodo == "detectar_accion":
            if ejecucion.pendiente:
                lineas.append(f"  detectar_accion: requiere aprobación → {ejecucion.pendiente.get('resumen', '')}")
        elif nodo == "aprobacion_humana":
            aprobado = (ejecucion.decision or {}).get("aprobado")
            lineas.append(f"  aprobación humana: {'aprobada' if aprobado else 'rechazada'}")
        elif nodo == "ejecutar_accion":
            lineas.append(f"  ejecutar_accion: {'nota ' + ejecucion.nota_credito if ejecucion.nota_credito else 'sin efecto'}")
        elif nodo not in ("sintetizador", "validacion"):  # cualquier especialista
            a = next(aportes)
            for c in a["llamadas"]:
                args = formatear_argumentos(c)
                estado = "ERROR " if c["error"] else ""
                lineas.append(f"  {nodo} · {c['herramienta']}({_recortar(args, detalle)}) → {estado}{_recortar(c['resultado'], 90)}")
            fin = "" if a["completo"] else " [INCOMPLETO]"
            lineas.append(f"  {nodo} responde{fin}: {_recortar(a['contenido'], detalle)}")
        elif nodo == "sintetizador":
            lineas.append("  sintetizador redacta la respuesta final")
        else:
            v = next(validaciones)
            resultado = "aprobada" if v["aprobada"] else "rechazada: " + " | ".join(v["problemas"])
            lineas.append(f"  validación (intento {v['intento']}): {_recortar(resultado, 2 * detalle)}")
            if not v["aprobada"]:
                lineas.append(f'      borrador rechazado: "{_recortar(v["respuesta"], 2 * detalle)}"')
    lineas.append(f"Respuesta:\n{ejecucion.respuesta}")
    lineas.append(f"Ruta: {' → '.join(ejecucion.ruta)} · {ejecucion.duracion_s} s")
    return "\n".join(lineas)
