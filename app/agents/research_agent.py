"""Agente de investigación: busca en la base vectorial de documentos de Nimbus Cloud.

Herramientas (solo de consulta, no calcula nada):

- ``buscar_documentos``: búsqueda semántica en ChromaDB.
- ``buscar_codigo_error``: búsqueda exacta de un código ``NMB-xxxx``.

Recibe la instrucción del supervisor (y, si se le pide refinar, su propio
aporte anterior), no la conversación ni los aportes de los demás.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool, ToolException, tool

from app.agents.especialista import con_aporte_anterior, crear_agente_react, ejecutar_especialista
from app.base_conocimiento import BaseConocimiento, Fragmento
from app.state import EstadoOrquestador, LlamadaHerramienta

PROMPT_INVESTIGADOR = """Eres el investigador de un equipo de análisis. Buscas información en los documentos internos
de Nimbus Cloud (arquitectura, incidentes, despliegues, onboarding, SLA y códigos de error de la API).

Reglas:
- Usa las herramientas para cada dato: nunca respondas de memoria.
- Si la primera búsqueda no trae el dato, reformula la consulta con otras palabras (máximo 3 búsquedas por dato).
- Informa los datos tal como aparecen en el documento (cifras, unidades, tablas completas, condiciones y
  excepciones). No calcules, no apliques las reglas a ningún caso concreto y no saques conclusiones (por ejemplo,
  qué crédito corresponde): eso lo hace el analista con herramientas.
- Pon después de cada dato el ID del fragmento entre corchetes, copiado del campo "id", por ejemplo
  [05_sla_clientes.pdf#p2].
- Si un dato no aparece en los documentos, dilo explícitamente ("No está en los documentos: ...").
- Responde en español, en viñetas breves."""


def _json(datos: Any) -> str:
    return json.dumps(datos, ensure_ascii=False)


def _ficha(fragmento: Fragmento, relevancia: float | None = None) -> dict[str, Any]:
    ficha: dict[str, Any] = {"id": fragmento.id, "titulo": fragmento.titulo}
    if relevancia is not None:
        ficha["relevancia"] = relevancia
    ficha["texto"] = fragmento.texto
    return ficha


def crear_herramientas_investigacion(base: BaseConocimiento, k: int) -> list[BaseTool]:
    """Herramientas del investigador sobre ``base``; cada búsqueda devuelve ``k`` fragmentos."""

    @tool(parse_docstring=True)
    async def buscar_documentos(consulta: str) -> str:
        """Busca por significado en los documentos de Nimbus Cloud y devuelve los fragmentos más relevantes.

        Úsala para cualquier pregunta sobre planes, cuotas, SLA, créditos, soporte, incidentes,
        despliegues o la plataforma. Cada fragmento trae su "id" para citarlo.

        Args:
            consulta: Lo que buscas, en lenguaje natural (por ejemplo "créditos por incumplimiento del SLA").
        """
        if not consulta.strip():
            raise ToolException("La consulta está vacía: escribe qué dato buscas.")
        resultados = await base.buscar(consulta, k)
        return _json([_ficha(r.fragmento, r.relevancia) for r in resultados])

    @tool(parse_docstring=True)
    def buscar_codigo_error(codigo: str) -> str:
        """Devuelve la ficha exacta de un código de error de la API (causa y solución).

        Úsala cuando la instrucción mencione un código con formato NMB-xxxx.

        Args:
            codigo: Código de error, por ejemplo "NMB-4291".
        """
        normalizado = codigo.strip().upper()
        if not re.fullmatch(r"NMB-\d{4}", normalizado):
            raise ToolException(f"'{codigo}' no tiene el formato NMB-xxxx (cuatro dígitos).")
        for fragmento in base.fragmentos:
            if fragmento.id.endswith(f"#{normalizado}"):
                return _json(_ficha(fragmento))
        raise ToolException(f"El código {normalizado} no existe en el catálogo. Prueba con buscar_documentos.")

    return [buscar_documentos, buscar_codigo_error]


def fuentes_consultadas(llamadas: list[LlamadaHerramienta]) -> list[str]:
    """IDs de los fragmentos que devolvieron las herramientas, sin repetir y en orden."""
    ids: list[str] = []
    for llamada in llamadas:
        if llamada["error"]:
            continue
        try:
            datos = json.loads(llamada["resultado"])
        except json.JSONDecodeError:
            continue
        for ficha in datos if isinstance(datos, list) else [datos]:
            if isinstance(ficha, dict) and isinstance(ficha.get("id"), str) and ficha["id"] not in ids:
                ids.append(ficha["id"])
    return ids


def crear_nodo_investigador(llm: BaseChatModel, base: BaseConocimiento, k: int, max_pasos: int) -> Any:
    """Nodo del grafo: corre el agente con la instrucción actual y agrega su aporte al estado."""
    agente = crear_agente_react(llm, crear_herramientas_investigacion(base, k), PROMPT_INVESTIGADOR, "investigador")

    async def investigador(state: EstadoOrquestador) -> dict[str, Any]:
        instruccion = state["instruccion_actual"]
        aportes = state.get("aportes", [])
        aporte = await ejecutar_especialista(
            agente,
            "investigador",
            numero=len(aportes) + 1,
            instruccion=instruccion,
            entrada=con_aporte_anterior(instruccion, aportes, "investigador"),
            max_pasos=max_pasos,
            fuentes_de=fuentes_consultadas,
        )
        return {"aportes": [aporte]}

    return investigador
