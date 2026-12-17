"""Dobles de prueba: un modelo de chat guionado por rol y embeddings por palabras, sin red ni API key."""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from app.agents.supervisor import DecisionSupervisor
from app.hitl import PropuestaCredito

ROLES = {"Eres el investigador": "investigador", "Eres el analista": "analista", "Eres quien redacta": "sintetizador"}


def llamada(nombre: str, id_: str, **args: Any) -> dict[str, Any]:
    """Tool call en el formato de LangChain."""
    return {"name": nombre, "args": args, "id": id_, "type": "tool_call"}


def pide(*llamadas: dict[str, Any], texto: str = "") -> AIMessage:
    """Respuesta del modelo que pide una o más herramientas."""
    return AIMessage(content=texto, tool_calls=list(llamadas))


def decide(siguiente: str, instruccion: str = "", razon: str = "guion") -> DecisionSupervisor:
    return DecisionSupervisor.model_validate({"razon": razon, "siguiente": siguiente, "instruccion": instruccion})


def rol_de(mensajes: Sequence[BaseMessage]) -> str:
    sistema = next((m for m in mensajes if isinstance(m, SystemMessage)), None)
    texto = str(sistema.content) if sistema else ""
    for inicio, rol in ROLES.items():
        if texto.startswith(inicio):
            return rol
    raise AssertionError(f"no se reconoce el rol del prompt: {texto[:60]!r}")


class ModeloPorRol(BaseChatModel):
    """Responde según el rol que indica el prompt de sistema, en el orden del guion.

    ``guiones`` tiene una lista de ``AIMessage`` por rol (investigador, analista,
    sintetizador); ``decisiones`` es lo que devuelve el supervisor con
    ``with_structured_output``. ``recibidos`` guarda lo que llegó a cada rol.
    """

    guiones: dict[str, list[AIMessage]] = Field(default_factory=dict)
    decisiones: list[DecisionSupervisor] = Field(default_factory=list)
    # Lo que devuelve el detector de acciones críticas; sin guion, "no pidió emitir nada".
    propuestas: list[PropuestaCredito] = Field(default_factory=list)
    por_defecto: dict[str, Callable[[], AIMessage | DecisionSupervisor]] = Field(default_factory=dict)
    recibidos: dict[str, list[list[BaseMessage]]] = Field(default_factory=dict)

    @property
    def _llm_type(self) -> str:
        return "por-rol"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        return self

    def with_structured_output(  # type: ignore[override]
        self, schema: type[BaseModel], **kwargs: Any
    ) -> Runnable[LanguageModelInput, BaseModel]:
        if schema is PropuestaCredito:

            def detectar(mensajes: Any) -> PropuestaCredito:
                self.recibidos.setdefault("detector", []).append(list(mensajes))
                return self.propuestas.pop(0) if self.propuestas else PropuestaCredito(pide_emitir=False)

            return RunnableLambda(detectar)

        def decidir(mensajes: Any) -> DecisionSupervisor:
            self.recibidos.setdefault("supervisor", []).append(list(mensajes))
            if self.decisiones:
                return self.decisiones.pop(0)
            if "supervisor" in self.por_defecto:
                salida = self.por_defecto["supervisor"]()
                assert isinstance(salida, DecisionSupervisor)
                return salida
            raise AssertionError("el supervisor guionado se quedó sin decisiones")

        return RunnableLambda(decidir)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        rol = rol_de(messages)
        self.recibidos.setdefault(rol, []).append(list(messages))
        guion = self.guiones.get(rol, [])
        if guion:
            mensaje = guion.pop(0)
        elif rol in self.por_defecto:
            salida = self.por_defecto[rol]()
            assert isinstance(salida, AIMessage)
            mensaje = salida
        else:
            raise AssertionError(f"el guion de '{rol}' se quedó sin respuestas")
        return ChatResult(generations=[ChatGeneration(message=mensaje.model_copy())])


def _palabras(texto: str) -> list[str]:
    plano = unicodedata.normalize("NFKD", texto.lower()).encode("ascii", "ignore").decode()
    return [p for p in re.findall(r"[a-z0-9]+", plano) if len(p) > 3]


class EmbeddingsPorPalabras(Embeddings):
    """Bolsa de palabras con hashing: textos que comparten palabras quedan cerca, sin llamar a ninguna API."""

    def __init__(self, dimension: int = 512) -> None:
        self.dimension = dimension
        self.llamadas = 0

    def _vector(self, texto: str) -> list[float]:
        vector = [0.0] * self.dimension
        for palabra in _palabras(texto):
            vector[int(hashlib.md5(palabra.encode()).hexdigest(), 16) % self.dimension] += 1.0
        norma = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norma for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.llamadas += 1
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)
