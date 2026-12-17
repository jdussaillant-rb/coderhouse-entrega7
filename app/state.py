"""Estado compartido del orquestador.

``EstadoOrquestador`` hereda de ``MessagesState``: ``messages`` guarda la
conversación con el usuario (la consulta y la respuesta final). Lo que produce
cada nodo queda en listas propias con reducer ``operator.add``, así que nada se
pisa ni se pierde y siempre se sabe quién aportó qué:

- ``aportes``: un registro por intervención de un especialista, con la
  instrucción que recibió, su respuesta, las herramientas que usó, lo que esas
  herramientas devolvieron y las fuentes que consultó.
- ``decisiones``: cada decisión del supervisor (a quién delega y por qué).
- ``validaciones``: el resultado de cada revisión de la respuesta final.

Los especialistas no leen este estado completo: el nodo de cada uno arma su
entrada solo con la instrucción del supervisor y el contexto que necesita.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, NotRequired, TypedDict

from langgraph.graph import MessagesState

type Especialista = Literal["investigador", "analista"]
type Destino = Literal["investigador", "analista", "sintetizador"]


class LlamadaHerramienta(TypedDict):
    """Una llamada a herramienta dentro de un especialista y lo que devolvió."""

    herramienta: str
    argumentos: dict[str, object]
    resultado: str
    error: bool


class Aporte(TypedDict):
    """Lo que un especialista entregó en una intervención."""

    agente: Especialista
    numero: int  # orden de la intervención en la ejecución (1, 2, ...)
    instruccion: str
    contenido: str
    llamadas: list[LlamadaHerramienta]
    fuentes: list[str]  # IDs de fragmentos que vio el investigador
    completo: bool  # False si el especialista agotó sus pasos sin responder


class Decision(TypedDict):
    """Una decisión del supervisor."""

    numero: int
    siguiente: Destino
    instruccion: str
    razon: str
    forzada: bool  # True si la impuso una regla de parada y no el LLM


class Validacion(TypedDict):
    """Resultado de revisar una respuesta final antes del END."""

    intento: int
    aprobada: bool
    problemas: list[str]
    respuesta: str  # el borrador revisado, para auditar qué se rechazó


class EstadoOrquestador(MessagesState):
    """Estado del grafo. Cada nodo devuelve solo lo nuevo; los reducers lo acumulan."""

    consulta: str
    delegaciones: int  # delegaciones a especialistas en esta ejecución (regla de parada)
    tarea_completada: bool  # True cuando la validación cierra la respuesta
    aportes: NotRequired[Annotated[list[Aporte], operator.add]]
    decisiones: NotRequired[Annotated[list[Decision], operator.add]]
    validaciones: NotRequired[Annotated[list[Validacion], operator.add]]
    # Control de flujo (los escribe el supervisor; el último valor manda).
    siguiente_agente: NotRequired[Destino]
    instruccion_actual: NotRequired[str]
    respuesta_final: NotRequired[str]
    # Human-in-the-loop (PE7): la acción crítica propuesta, la decisión humana y la nota registrada.
    accion_critica: NotRequired[dict[str, Any]]
    decision_humana: NotRequired[dict[str, Any]]
    nota_credito: NotRequired[str]
