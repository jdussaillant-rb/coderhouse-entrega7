"""Fase de síntesis: redacta la respuesta final a partir de los aportes de los especialistas.

No usa herramientas ni agrega datos: junta lo que trajeron el investigador
(datos con fuente) y el analista (cálculos) en una respuesta para el usuario.
Si la validación rechazó un intento anterior, recibe los problemas para corregirlos.
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.state import Aporte, EstadoOrquestador

PROMPT_SINTETIZADOR = """Eres quien redacta la respuesta final de un equipo de análisis.
Recibes la consulta del usuario y los aportes del investigador (datos de documentos con su fuente) y del analista
(cálculos hechos con herramientas).

Reglas:
- Usa SOLO la información de los aportes. No agregues datos ni hagas cálculos nuevos: copia las cifras del analista
  y los datos del investigador tal como están (puedes redondear a dos decimales).
- Después de cada dato tomado de un documento, cita su fuente entre corchetes copiando el ID exacto
  ([archivo#ubicación]); usa solo IDs que aparezcan en los aportes.
- Si un aporte dice que un dato no está en los documentos o que falta información, dilo claramente.
- Si dos aportes se contradicen: lo que dice un documento lo define el investigador con su fuente; los cálculos y
  qué tramo o regla aplica al caso los define el analista. Ignora conclusiones del investigador sobre el caso.
- Cada conclusión que dependa de una regla o tabla de un documento (por ejemplo, qué tramo aplica) lleva la cita
  de ese documento.
- Usa corchetes solo para IDs de documentos; los cálculos no llevan cita, basta mostrar la operación.
- Responde en español, breve y directo: primero la respuesta, después el detalle en 2 a 5 viñetas."""


def aportes_para_sintesis(aportes: list[Aporte]) -> str:
    if not aportes:
        return "(No hubo aportes de especialistas.)"
    return "\n\n".join(
        f"Aporte {a['numero']} · {a['agente']} (fuentes: {', '.join(a['fuentes']) or 'ninguna'}):\n{a['contenido']}"
        for a in aportes
    )


def crear_nodo_sintetizador(llm: BaseChatModel) -> Any:
    async def sintetizador(state: EstadoOrquestador) -> dict[str, Any]:
        partes = [f"Consulta del usuario: {state['consulta']}", f"Aportes:\n{aportes_para_sintesis(state.get('aportes', []))}"]
        validaciones = state.get("validaciones", [])
        if validaciones and not validaciones[-1]["aprobada"]:
            problemas = "\n".join(f"- {p}" for p in validaciones[-1]["problemas"])
            partes.append(
                f"Tu respuesta anterior fue rechazada por la validación:\n{problemas}\n"
                "Corrígela: cita solo IDs de las fuentes de los aportes y usa solo cifras que estén en los aportes. "
                "Si una cifra no está en ningún aporte, quítala o di que no se calculó."
            )
        respuesta = await llm.ainvoke([SystemMessage(PROMPT_SINTETIZADOR), HumanMessage("\n\n".join(partes))])
        if not isinstance(respuesta, AIMessage):  # pragma: no cover - contrato de los chat models
            raise TypeError(f"el modelo devolvió {type(respuesta).__name__}")
        return {"respuesta_final": respuesta.text.strip()}

    return sintetizador
