"""Supervisor: el router que decide quién interviene y cuándo terminar.

Ve la consulta y un resumen de cada aporte (quién, qué instrucción, qué
respondió, qué fuentes usó) y devuelve una ``DecisionSupervisor`` con salida
estructurada. Su prompt trae la rúbrica con la que revisa los aportes antes de
pasar a la síntesis.

Reglas deterministas contra el "supervisor infinito", que no dependen del LLM:
al llegar a ``max_delegaciones`` se pasa a la síntesis sin consultarlo; si repite
una instrucción que ya le dio al especialista que acaba de responder completo, se
pasa a la síntesis porque otra vuelta no traería nada nuevo; y la
validación final solo puede pedir ``max_intentos_sintesis - 1`` redacciones más.
Si la salida estructurada falla (respuesta cortada, negativa del modelo, JSON
inválido), también se sintetiza con lo que haya, en vez de cortar la ejecución.
"""

from __future__ import annotations

from typing import Any, Literal

import openai
from langchain_core.exceptions import ModelAPIError, ModelRefusalError, OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, ValidationError

from app.state import Aporte, Decision, Especialista, EstadoOrquestador

# Fallas de la salida estructurada que no son errores de la API: JSON que no cumple el esquema,
# negativa del modelo, respuesta cortada por largo o por filtro de contenido. Los errores de la API
# (que langchain-openai reenvuelve en subclases de openai.APIError) se relanzan y llegan a la CLI.
ERRORES_DE_SALIDA = (
    OutputParserException,
    ValidationError,
    ModelRefusalError,
    openai.LengthFinishReasonError,
    openai.ContentFilterFinishReasonError,
)

PROMPT_SUPERVISOR = """Eres el supervisor de un equipo de análisis sobre los documentos internos de Nimbus Cloud.
Dada la consulta y los aportes hasta ahora, decides quién interviene a continuación o si es momento de finalizar.

Especialistas:
- investigador: busca datos en los documentos (planes, cuotas, SLA, créditos, soporte, incidentes, despliegues,
  códigos de error) y los devuelve con su fuente. No calcula.
- analista: hace cálculos, conversiones y comparaciones por tramos con herramientas, usando los datos del
  investigador. No consulta documentos.

Cómo decidir:
- Si la consulta necesita datos de los documentos y todavía no están, delega al investigador.
- Si hay que calcular o comparar y ya están los datos, delega al analista.
- Escribe una instrucción autocontenida y concreta: el especialista NO ve la consulta original ni los otros aportes
  (el analista sí recibe las respuestas del investigador).
  - Al investigador pídele qué datos, tablas y condiciones buscar, sin los números del caso (él no calcula), pero
    con las características del caso que pueden cambiar qué regla aplica: el plan, el tipo de evento (por ejemplo,
    mantenimiento programado o una caída), quién lo causó, la severidad o el horario.
  - Al analista dale los datos del caso que da el usuario (plan, minutos, cantidades, días del mes) y qué debe
    calcular. Nunca le digas qué resultado debe obtener.
- Para refinar un aporte, delega otra vez al mismo especialista diciendo qué falta o qué corregir. Si repites una
  instrucción que ya respondió, se pasa directo a la síntesis: si ya dijo que un dato no está, no lo vuelvas a pedir.

Rúbrica antes de finalizar (todas deben cumplirse):
1. Cada dato que pide la consulta lo trajo el investigador con su fuente [archivo#ubicación], o el investigador
   informó que no está en los documentos.
2. Cada cálculo que pide la consulta lo hizo el analista y los valores que usó coinciden con los del investigador
   (mismo plan, mismas cifras, mismas excepciones). Revisa también que cada cálculo siga la definición del documento
   y que el resultado sea coherente con los datos; si no, pide al analista que revise esa fórmula.
3. Ningún aporte contradice a otro. Para resolver conflictos:
   - Sobre lo que dice un documento (cifras, tablas, condiciones) manda el investigador con su fuente: si el
     analista usó otro valor, pídele que recalcule con el del documento.
   - Sobre cálculos y sobre qué regla o tramo aplica al caso manda el analista, porque lo hizo con herramientas.
     Si el investigador sacó una conclusión sobre el caso, ignórala. Si el cálculo del analista te parece mal,
     dile qué dato o condición revisar, no qué resultado obtener.
4. Ningún aporte quedó incompleto.
Si la rúbrica se cumple, finaliza. Si un dato no existe en los documentos, no insistas: finaliza y la respuesta
dirá que falta. Si la consulta no requiere datos ni cálculos (un saludo, un tema ajeno), finaliza de inmediato."""


class DecisionSupervisor(BaseModel):
    """Salida estructurada del supervisor."""

    razon: str = Field(description="Una o dos frases: qué falta o por qué la rúbrica ya se cumple.")
    siguiente: Literal["investigador", "analista", "finalizar"] = Field(
        description="Quién interviene ahora, o 'finalizar' para pasar a la síntesis de la respuesta."
    )
    instruccion: str = Field(description="Instrucción autocontenida para el especialista; vacía si finalizas.")


def resumen_aportes(aportes: list[Aporte]) -> str:
    """Vista compacta de los aportes para el supervisor.

    No incluye los resultados de las herramientas, salvo el extracto que trae el
    contenido de un aporte incompleto (ver ``ejecutar_especialista``).
    """
    if not aportes:
        return "(todavía no hay aportes)"
    bloques = []
    for a in aportes:
        herramientas = ", ".join(sorted({c["herramienta"] for c in a["llamadas"]})) or "ninguna"
        estado = "" if a["completo"] else " [INCOMPLETO]"
        bloques.append(
            f"Aporte {a['numero']} · {a['agente']}{estado}\n"
            f"  instrucción: {a['instruccion']}\n"
            f"  herramientas: {herramientas} · fuentes: {', '.join(a['fuentes']) or 'ninguna'}\n"
            f"  respuesta:\n{a['contenido']}"
        )
    return "\n\n".join(bloques)


def entrada_supervisor(state: EstadoOrquestador, max_delegaciones: int) -> str:
    partes = [
        f"Consulta del usuario: {state['consulta']}",
        f"Delegaciones usadas: {state.get('delegaciones', 0)} de {max_delegaciones}.",
        f"Aportes:\n{resumen_aportes(state.get('aportes', []))}",
    ]
    return "\n\n".join(partes)


def normalizar_instruccion(texto: str) -> str:
    """Minúsculas, espacios simples y sin puntuación final; conserva números, operadores y decimales."""
    return " ".join(texto.lower().split()).rstrip(" .;:!")


def instruccion_repetida(state: EstadoOrquestador, agente: Especialista, instruccion: str) -> bool:
    """True si repetir la instrucción no puede traer nada nuevo.

    Eso pasa cuando el supervisor ya le dio esta misma instrucción a ``agente``,
    el último aporte de la ejecución es de ese especialista y quedó completo. Si
    después aportó otro especialista (por ejemplo, el investigador corrigió un
    dato), el especialista recibiría una entrada distinta. Si quedó incompleto,
    el reintento parte de los resultados que alcanzó a obtener.
    """
    previas = {normalizar_instruccion(d["instruccion"]) for d in state.get("decisiones", []) if d["siguiente"] == agente}
    if normalizar_instruccion(instruccion) not in previas:
        return False
    aportes = state.get("aportes", [])
    return bool(aportes) and aportes[-1]["agente"] == agente and aportes[-1]["completo"]


def decision_forzada(numero: int, razon: str) -> Decision:
    return Decision(numero=numero, siguiente="sintetizador", instruccion="", razon=razon, forzada=True)


def crear_nodo_supervisor(llm: BaseChatModel, max_delegaciones: int) -> Any:
    """Nodo supervisor. Escribe ``siguiente_agente`` e ``instruccion_actual`` y registra la decisión."""
    decidir = llm.with_structured_output(DecisionSupervisor)

    async def decidir_con_llm(state: EstadoOrquestador, numero: int) -> Decision:
        mensajes = [SystemMessage(PROMPT_SUPERVISOR), HumanMessage(entrada_supervisor(state, max_delegaciones))]
        try:
            salida = await decidir.ainvoke(mensajes)
        except (openai.APIError, ModelAPIError):
            raise  # clave inválida, sin red, límite de uso: los informa la CLI
        except ERRORES_DE_SALIDA as exc:
            return decision_forzada(
                numero, f"El supervisor no devolvió una decisión válida ({type(exc).__name__}): se sintetiza con lo que hay."
            )
        if not isinstance(salida, DecisionSupervisor):  # pragma: no cover - contrato de with_structured_output
            raise TypeError(f"el supervisor devolvió {type(salida).__name__}")
        razon = salida.razon.strip()
        if salida.siguiente == "finalizar":
            return Decision(numero=numero, siguiente="sintetizador", instruccion="", razon=razon, forzada=False)
        agente: Especialista = salida.siguiente
        instruccion = salida.instruccion.strip() or state["consulta"]  # sin instrucción, recibe la consulta
        if instruccion_repetida(state, agente, instruccion):
            return decision_forzada(
                numero,
                f"El supervisor repitió una instrucción que el {agente} ya respondió; otra vuelta no traería nada "
                f"nuevo, así que se sintetiza con lo que hay. (Razón del supervisor: {razon})",
            )
        return Decision(numero=numero, siguiente=agente, instruccion=instruccion, razon=razon, forzada=False)

    async def supervisor(state: EstadoOrquestador) -> dict[str, Any]:
        delegaciones = state.get("delegaciones", 0)
        numero = len(state.get("decisiones", [])) + 1
        if delegaciones >= max_delegaciones:
            decision = decision_forzada(
                numero, f"Se alcanzó el máximo de {max_delegaciones} delegaciones: se sintetiza con lo que hay."
            )
        else:
            decision = await decidir_con_llm(state, numero)
        cambios: dict[str, Any] = {
            "decisiones": [decision],
            "siguiente_agente": decision["siguiente"],
            "instruccion_actual": decision["instruccion"],
        }
        if decision["siguiente"] != "sintetizador":
            cambios["delegaciones"] = delegaciones + 1
        return cambios

    return supervisor


def enrutar_desde_supervisor(state: EstadoOrquestador) -> Literal["investigador", "analista", "sintetizador"]:
    """Arista condicional: el nombre del nodo siguiente, tal como lo decidió el supervisor."""
    return state["siguiente_agente"]
