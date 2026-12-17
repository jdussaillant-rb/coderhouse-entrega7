"""Flujo completo del grafo con un modelo guionado por rol (sin red ni API key)."""

from __future__ import annotations

import functools
import itertools
import json
from collections.abc import Callable
from pathlib import Path

import httpx2
import openai
import pytest
from langchain_core.exceptions import OutputParserException
from langchain_openai.chat_models.base import OpenAIRateLimitError

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.base_conocimiento import BaseConocimiento
from app.config import Settings
from app.state import EstadoOrquestador
from app.graph import construir_grafo, ejecutar, formatear_traza, limite_de_pasos
from app.agents.supervisor import DecisionSupervisor, normalizar_instruccion
from tests.fakes import ModeloPorRol, decide, llamada, pide

CONSULTA = "Un cliente Pyme tuvo 130 minutos de caída en un mes de 30 días. ¿Qué crédito le corresponde?"
INSTR_INV = "Busca el compromiso de disponibilidad del plan Pyme y la tabla de créditos del SLA."
INSTR_ANA = "Calcula la disponibilidad con 130 minutos de caída en 30 días y ubica el crédito en la tabla."
HALLAZGO = "- Pyme: 99,9 % [05_sla_clientes.pdf#p2]\n- Desde 99,0 % hasta el compromiso: 10 % [05_sla_clientes.pdf#p3]"
TRAMOS = [
    {"etiqueta": "crédito 10 %", "desde": 99.0, "hasta": 99.9},
    {"etiqueta": "crédito 25 %", "desde": 95.0, "hasta": 99.0},
    {"etiqueta": "crédito 50 %", "hasta": 95.0},
]
RESPUESTA_OK = "Disponibilidad 99,70 %: le corresponde un crédito del 10 % [05_sla_clientes.pdf#p3]."


def instrucciones_distintas(agente: str, texto: str) -> Callable[[], DecisionSupervisor]:
    """Supervisor que nunca finaliza y cambia la instrucción cada vez (no lo corta la regla de repetición)."""
    contador = itertools.count(1)
    return lambda: decide(agente, f"{texto}, intento {next(contador)}.")


def modelo_flujo_feliz() -> ModeloPorRol:
    return ModeloPorRol(
        decisiones=[decide("investigador", INSTR_INV), decide("analista", INSTR_ANA), decide("finalizar")],
        guiones={
            "investigador": [
                pide(llamada("buscar_documentos", "b1", consulta="crédito sobre la factura mensual según la disponibilidad mensual alcanzada")),
                AIMessage(HALLAZGO),
            ],
            "analista": [
                pide(llamada("calcular", "c1", expresion="(43200 - 130) / 43200 * 100")),
                pide(llamada("ubicar_en_tramo", "t1", valor=99.699074, tramos=TRAMOS)),
                AIMessage("- Disponibilidad: 99.699074 %\n- Tramo: crédito 10 %"),
            ],
            "sintetizador": [AIMessage(RESPUESTA_OK)],
        },
    )


async def test_flujo_supervisor_investigador_analista_sintesis(base: BaseConocimiento, settings: Settings) -> None:
    modelo = modelo_flujo_feliz()
    grafo = construir_grafo(modelo, base, settings)
    ejecucion = await ejecutar(grafo, CONSULTA, limite_de_pasos(settings))

    assert ejecucion.ruta == [
        "supervisor", "investigador", "supervisor", "analista", "supervisor", "sintetizador", "validacion",
        "detectar_accion",
    ]
    assert [a["agente"] for a in ejecucion.aportes] == ["investigador", "analista"]
    assert [a["numero"] for a in ejecucion.aportes] == [1, 2]
    assert ejecucion.herramientas("investigador") == ["buscar_documentos"]
    assert ejecucion.herramientas("analista") == ["calcular", "ubicar_en_tramo"]
    assert "05_sla_clientes.pdf#p3" in ejecucion.aportes[0]["fuentes"]
    assert json.loads(ejecucion.aportes[1]["llamadas"][1]["resultado"])["tramo"] == "crédito 10 %"
    assert ejecucion.validada and ejecucion.respuesta == RESPUESTA_OK
    assert ejecucion.citas == ["05_sla_clientes.pdf#p3"]
    assert [d["siguiente"] for d in ejecucion.decisiones] == ["investigador", "analista", "sintetizador"]
    assert "supervisor → analista" in formatear_traza(ejecucion)


async def test_estado_final_registra_quien_aporto_que(base: BaseConocimiento, settings: Settings) -> None:
    grafo = construir_grafo(modelo_flujo_feliz(), base, settings)
    estado = await grafo.ainvoke(
        EstadoOrquestador(messages=[HumanMessage(CONSULTA)], consulta=CONSULTA, delegaciones=0, tarea_completada=False),
        {"recursion_limit": limite_de_pasos(settings)},
    )
    assert estado["tarea_completada"] is True
    assert estado["delegaciones"] == 2
    assert [m.type for m in estado["messages"]] == ["human", "ai"]  # solo la conversación con el usuario
    assert estado["messages"][-1].content == RESPUESTA_OK
    assert {a["agente"]: a["instruccion"] for a in estado["aportes"]} == {"investigador": INSTR_INV, "analista": INSTR_ANA}


async def test_especialistas_reciben_solo_su_instruccion_y_contexto(base: BaseConocimiento, settings: Settings) -> None:
    """Contaminación de contexto: ni el investigador ni el analista ven la consulta ni las decisiones del supervisor."""
    modelo = modelo_flujo_feliz()
    await ejecutar(construir_grafo(modelo, base, settings), CONSULTA, limite_de_pasos(settings))

    primera_inv = modelo.recibidos["investigador"][0]
    assert [type(m) for m in primera_inv] == [SystemMessage, HumanMessage]
    assert primera_inv[1].content == INSTR_INV

    primera_ana = modelo.recibidos["analista"][0]
    entrada_ana = str(primera_ana[1].content)
    assert len(primera_ana) == 2 and INSTR_ANA in entrada_ana and HALLAZGO in entrada_ana
    assert CONSULTA not in entrada_ana and "guion" not in entrada_ana  # ni la consulta ni las razones del supervisor
    assert "buscar_documentos" not in entrada_ana  # ni los resultados crudos de las herramientas del investigador

    entrada_sup = str(modelo.recibidos["supervisor"][1][1].content)
    assert CONSULTA in entrada_sup and HALLAZGO in entrada_sup and "Delegaciones usadas: 1 de" in entrada_sup


async def test_error_de_herramienta_vuelve_al_especialista(base: BaseConocimiento, settings: Settings) -> None:
    modelo = ModeloPorRol(
        decisiones=[decide("analista", "Calcula 1 - 0,5"), decide("finalizar")],
        guiones={
            "analista": [
                pide(llamada("calcular", "c1", expresion="1 - 0,5")),
                pide(llamada("calcular", "c2", expresion="1 - 0.5")),
                AIMessage("Resultado: 0.5"),
            ],
            "sintetizador": [AIMessage("El resultado es 0,5.")],
        },
    )
    ejecucion = await ejecutar(construir_grafo(modelo, base, settings), "¿Cuánto es 1 - 0,5?", limite_de_pasos(settings))
    llamadas = ejecucion.aportes[0]["llamadas"]
    assert [c["error"] for c in llamadas] == [True, False]
    assert "punto como separador decimal" in llamadas[0]["resultado"]
    tool_msgs = [m for m in modelo.recibidos["analista"][1] if isinstance(m, ToolMessage)]
    assert tool_msgs[0].status == "error"  # el modelo vio el error y pudo corregir
    assert ejecucion.validada


async def test_regla_de_parada_corta_al_supervisor_infinito(base: BaseConocimiento) -> None:
    settings = Settings(max_delegaciones=3)
    modelo = ModeloPorRol(
        por_defecto={
            "supervisor": instrucciones_distintas("investigador", "Busca el SLA"),
            "investigador": lambda: AIMessage("No está en los documentos."),
            "sintetizador": lambda: AIMessage("No encontré el dato en los documentos."),
        }
    )
    ejecucion = await ejecutar(construir_grafo(modelo, base, settings), "¿Cuánto cuesta el plan Pyme?", limite_de_pasos(settings))
    assert ejecucion.ruta.count("investigador") == 3
    assert [d["forzada"] for d in ejecucion.decisiones] == [False, False, False, True]
    assert ejecucion.decisiones[-1]["siguiente"] == "sintetizador"
    assert len(modelo.recibidos["supervisor"]) == 3  # la cuarta decisión no consultó al LLM
    assert ejecucion.validada


async def test_validacion_rechazada_vuelve_a_redactar(base: BaseConocimiento, settings: Settings) -> None:
    modelo = modelo_flujo_feliz()
    modelo.guiones["sintetizador"] = [AIMessage("Le corresponde un crédito del 15 % [05_sla_clientes.pdf#p3]."), AIMessage(RESPUESTA_OK)]
    ejecucion = await ejecutar(construir_grafo(modelo, base, settings), CONSULTA, limite_de_pasos(settings))

    assert ejecucion.ruta[-6:] == [
        "supervisor", "sintetizador", "validacion", "sintetizador", "validacion", "detectar_accion",
    ]
    assert [v["aprobada"] for v in ejecucion.validaciones] == [False, True]
    assert "15" in ejecucion.validaciones[0]["problemas"][0]
    assert "15 %" in ejecucion.validaciones[0]["respuesta"]  # el borrador rechazado queda guardado
    assert "borrador rechazado" in formatear_traza(ejecucion)
    assert len(modelo.recibidos["supervisor"]) == 3  # el rechazo no vuelve a consultar al supervisor
    assert "rechazada por la validación" in str(modelo.recibidos["sintetizador"][-1][1].content)
    assert ejecucion.respuesta == RESPUESTA_OK


async def test_sin_intentos_entrega_la_respuesta_con_aviso(base: BaseConocimiento) -> None:
    settings = Settings(max_intentos_sintesis=1)
    modelo = ModeloPorRol(
        decisiones=[decide("finalizar")],
        guiones={"sintetizador": [AIMessage("Son 42 documentos [inventado.md#L1-2].")]},
    )
    ejecucion = await ejecutar(construir_grafo(modelo, base, settings), "Hola", limite_de_pasos(settings))
    assert ejecucion.ruta == ["supervisor", "sintetizador", "validacion", "detectar_accion"]
    assert not ejecucion.validada
    assert "⚠ Validación automática no superada" in ejecucion.respuesta
    assert "inventado.md#L1-2" in ejecucion.respuesta and "42" in ejecucion.respuesta


async def test_especialista_que_agota_sus_pasos_queda_incompleto(base: BaseConocimiento) -> None:
    settings = Settings(especialista_max_pasos=3)
    modelo = ModeloPorRol(
        decisiones=[decide("investigador", "Busca el SLA."), decide("finalizar")],
        guiones={"sintetizador": [AIMessage("No pude completar la búsqueda.")]},
        por_defecto={"investigador": lambda: pide(llamada("buscar_documentos", "b", consulta="SLA"))},
    )
    ejecucion = await ejecutar(construir_grafo(modelo, base, settings), "¿Qué dice el SLA?", limite_de_pasos(settings))
    aporte = ejecucion.aportes[0]
    assert not aporte["completo"] and "agotó sus 3 pasos" in aporte["contenido"]
    assert aporte["llamadas"] and aporte["fuentes"]  # se conserva lo que alcanzó a consultar
    assert "Resultados que alcanzó a obtener" in aporte["contenido"]
    assert "buscar_documentos(consulta='SLA') →" in aporte["contenido"]
    assert "[INCOMPLETO]" in str(modelo.recibidos["supervisor"][1][1].content)


async def test_supervisor_sin_instruccion_delega_la_consulta(base: BaseConocimiento, settings: Settings) -> None:
    modelo = ModeloPorRol(
        decisiones=[decide("investigador", "  "), decide("finalizar")],
        guiones={"investigador": [AIMessage("Nada.")], "sintetizador": [AIMessage("Nada.")]},
    )
    ejecucion = await ejecutar(construir_grafo(modelo, base, settings), "¿Qué es Nimbus?", limite_de_pasos(settings))
    assert ejecucion.decisiones[0]["instruccion"] == "¿Qué es Nimbus?"


def test_aristas_condicionales_del_supervisor(base: BaseConocimiento, settings: Settings) -> None:
    dibujo = construir_grafo(ModeloPorRol(), base, settings).get_graph()
    aristas = {(e.source, e.target, e.conditional) for e in dibujo.edges}
    for especialista in ("investigador", "analista", "sintetizador"):
        assert ("supervisor", especialista, True) in aristas
    assert ("investigador", "supervisor", False) in aristas
    assert ("analista", "supervisor", False) in aristas
    assert ("validacion", "detectar_accion", True) in aristas and ("validacion", "sintetizador", True) in aristas
    assert {("detectar_accion", "aprobacion_humana", True), ("detectar_accion", "__end__", True)} <= aristas
    assert {("aprobacion_humana", "ejecutar_accion", False), ("ejecutar_accion", "__end__", False)} <= aristas


def test_limite_de_pasos_cubre_el_peor_camino() -> None:
    s = Settings(max_delegaciones=5, max_intentos_sintesis=2)
    # 5 delegaciones (2 pasos c/u) + la decisión de finalizar + 2 síntesis (2 pasos c/u) = 15 pasos.
    assert limite_de_pasos(s) >= 15


async def test_peor_camino_termina_dentro_del_limite(base: BaseConocimiento) -> None:
    """Supervisor que nunca finaliza y síntesis siempre rechazada: las dos reglas de parada cortan sin GraphRecursionError."""
    settings = Settings(max_delegaciones=4, max_intentos_sintesis=3)
    modelo = ModeloPorRol(
        por_defecto={
            "supervisor": instrucciones_distintas("analista", "Calcula otra vez"),
            "analista": lambda: AIMessage("Listo."),
            "sintetizador": lambda: AIMessage("Son 777 unidades."),
        }
    )
    ejecucion = await ejecutar(construir_grafo(modelo, base, settings), "¿Cuánto es?", limite_de_pasos(settings))
    assert len(ejecucion.ruta) == 2 * 4 + 1 + 2 * 3 + 1  # + detectar_accion, que no pausa
    assert [v["aprobada"] for v in ejecucion.validaciones] == [False, False, False]
    assert "⚠ Validación automática no superada" in ejecucion.respuesta


def test_docs_tiene_el_diagrama_del_grafo(base: BaseConocimiento, settings: Settings) -> None:
    doc = (Path(__file__).resolve().parent.parent / "docs" / "grafo.md").read_text(encoding="utf-8")
    mermaid = construir_grafo(ModeloPorRol(), base, settings).get_graph().draw_mermaid()
    cuerpo = mermaid.split("---\n", 2)[2].strip()  # sin el bloque de configuración inicial
    assert f"```mermaid\n{cuerpo}\n```" in doc


async def test_refinar_le_pasa_al_especialista_su_aporte_anterior(base: BaseConocimiento, settings: Settings) -> None:
    modelo = ModeloPorRol(
        decisiones=[decide("analista", "Calcula 2 + 2."), decide("analista", "Revisa tu cálculo."), decide("finalizar")],
        guiones={
            "analista": [AIMessage("Resultado: 5"), AIMessage("Corregido: 4")],
            "sintetizador": [AIMessage("Listo.")],
        },
    )
    await ejecutar(construir_grafo(modelo, base, settings), "¿2 + 2?", limite_de_pasos(settings))
    primera, segunda = (str(r[1].content) for r in modelo.recibidos["analista"])
    assert "Tu aporte anterior" not in primera
    assert "Tu aporte anterior" in segunda and "Resultado: 5" in segunda


async def test_instruccion_repetida_pasa_a_la_sintesis(base: BaseConocimiento, settings: Settings) -> None:
    """El supervisor pide tres veces lo mismo (como en emprende_tope): a la segunda se corta sin esperar el tope."""
    modelo = ModeloPorRol(
        por_defecto={
            "supervisor": lambda: decide("investigador", "Busca la severidad de la caída."),
            "investigador": lambda: AIMessage("La severidad no está en los documentos."),
            "sintetizador": lambda: AIMessage("La severidad no está en los documentos."),
        }
    )
    ejecucion = await ejecutar(construir_grafo(modelo, base, settings), "¿Qué severidad tiene?", limite_de_pasos(settings))
    assert ejecucion.ruta.count("investigador") == 1
    assert [(d["siguiente"], d["forzada"]) for d in ejecucion.decisiones] == [("investigador", False), ("sintetizador", True)]
    assert "repitió una instrucción" in ejecucion.decisiones[-1]["razon"]
    assert ejecucion.validada


async def test_instruccion_repetida_tras_aporte_incompleto_se_permite(base: BaseConocimiento) -> None:
    """Si el especialista quedó a medias, repetir la instrucción es un reintento que parte de lo ya calculado."""
    settings = Settings(especialista_max_pasos=3)
    modelo = ModeloPorRol(
        decisiones=[decide("analista", "Calcula 130 / 60."), decide("analista", "Calcula 130 / 60."), decide("finalizar")],
        guiones={
            "analista": [
                pide(llamada("calcular", "c1", expresion="130 / 60")),
                pide(llamada("calcular", "c2", expresion="130 / 60")),  # agota los 3 pasos
                AIMessage("- 130 / 60 = 2.1667"),
            ],
            "sintetizador": [AIMessage("Son 2,17 horas.")],
        },
    )
    ejecucion = await ejecutar(construir_grafo(modelo, base, settings), "¿130 minutos en horas?", limite_de_pasos(settings))
    assert [a["completo"] for a in ejecucion.aportes] == [False, True]
    assert not any(d["forzada"] for d in ejecucion.decisiones)
    assert ejecucion.aportes[0]["contenido"].count("calcular(") == 1  # la llamada sin respuesta no se lista
    segunda = str(modelo.recibidos["analista"][-1][1].content)
    assert "quedó incompleto" in segunda and '"resultado": 2.166667' in segunda


def _falla(error: Exception) -> DecisionSupervisor:
    raise error


async def test_salida_invalida_del_supervisor_sintetiza_con_lo_que_hay(base: BaseConocimiento, settings: Settings) -> None:
    cortada = openai.LengthFinishReasonError.__new__(openai.LengthFinishReasonError)  # respuesta cortada por largo
    errores: list[Exception] = [OutputParserException("JSON inválido"), cortada]
    for error in errores:
        modelo = ModeloPorRol(
            por_defecto={"supervisor": functools.partial(_falla, error)},
            guiones={"sintetizador": [AIMessage("No hay datos para responder.")]},
        )
        ejecucion = await ejecutar(construir_grafo(modelo, base, settings), "¿Qué es Nimbus?", limite_de_pasos(settings))
        decision = ejecucion.decisiones[0]
        assert decision["forzada"] and decision["siguiente"] == "sintetizador"
        assert type(error).__name__ in decision["razon"]
        assert ejecucion.respuesta == "No hay datos para responder."


async def test_repetir_tras_un_aporte_de_otro_especialista_se_permite(base: BaseConocimiento, settings: Settings) -> None:
    """El investigador corrigió un dato entre medio: la misma instrucción al analista ahora trae otra entrada."""
    modelo = ModeloPorRol(
        decisiones=[
            decide("analista", "Calcula el crédito con 99,70 %."),
            decide("investigador", "Busca otra vez la tabla de créditos."),
            decide("analista", "Calcula el crédito con 99,70 %."),
            decide("finalizar"),
        ],
        guiones={
            "analista": [AIMessage("Crédito 25 %."), AIMessage("Crédito 10 %.")],
            "investigador": [AIMessage(HALLAZGO)],
            "sintetizador": [AIMessage("Le corresponde un crédito.")],
        },
    )
    ejecucion = await ejecutar(construir_grafo(modelo, base, settings), CONSULTA, limite_de_pasos(settings))
    assert [a["agente"] for a in ejecucion.aportes] == ["analista", "investigador", "analista"]
    assert not any(d["forzada"] for d in ejecucion.decisiones)


def test_normalizar_instruccion_conserva_numeros_y_operadores() -> None:
    assert normalizar_instruccion("  Calcula 130 / 60. ") == normalizar_instruccion("calcula 130 / 60")
    assert normalizar_instruccion("Calcula 130 / 60.") != normalizar_instruccion("Calcula 130 * 60.")
    assert normalizar_instruccion("Usa 99,5 %.") != normalizar_instruccion("Usa 995 %.")


async def test_error_de_la_api_en_el_supervisor_no_se_trata_como_salida_invalida(
    base: BaseConocimiento, settings: Settings
) -> None:
    """langchain-openai reenvuelve los errores de la API; deben llegar a la CLI, no convertirse en una síntesis."""
    respuesta = httpx2.Response(429, request=httpx2.Request("POST", "https://api.openai.com/v1/chat/completions"))
    error = OpenAIRateLimitError(message="límite de uso", response=respuesta, body=None)
    modelo = ModeloPorRol(por_defecto={"supervisor": functools.partial(_falla, error)})
    with pytest.raises(openai.RateLimitError):
        await ejecutar(construir_grafo(modelo, base, settings), "¿Qué es Nimbus?", limite_de_pasos(settings))
