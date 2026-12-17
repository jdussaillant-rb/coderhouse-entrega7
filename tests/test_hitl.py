from __future__ import annotations

import json
import uuid
from typing import Any

import pytest
from fakeredis import FakeAsyncRedis
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.base_conocimiento import BaseConocimiento
from app.config import Settings
from app.graph import construir_grafo, ejecutar, formatear_traza, limite_de_pasos, reanudar, retomar
from app.hitl import (
    AccionCritica,
    DecisionHumana,
    PropuestaCredito,
    TramoIlegibleError,
    _evidencia,
    accion_desde_propuesta,
    RegistroCreditosEnMemoria,
    RegistroCreditosRedis,
    menciona_credito,
    porcentaje_del_tramo,
)
from app.state import Aporte, LlamadaHerramienta
from tests.fakes import ModeloPorRol, decide, llamada, pide
from tests.test_grafo import RESPUESTA_OK, TRAMOS, modelo_flujo_feliz

CONSULTA_EMITIR = "El cliente ACME (plan Pyme) tuvo 130 minutos de caída en noviembre (30 días). Calcula el crédito y emítelo."
PROPUESTA = PropuestaCredito(pide_emitir=True, cliente="ACME", plan="Pyme", periodo="noviembre", porcentaje=10)


def modelo_que_pide_emitir(propuesta: PropuestaCredito = PROPUESTA) -> ModeloPorRol:
    modelo = modelo_flujo_feliz()
    modelo.propuestas = [propuesta]
    return modelo


async def _pausar(
    base: BaseConocimiento, settings: Settings, saver: InMemorySaver, registro: RegistroCreditosEnMemoria
) -> str:
    job_id = str(uuid.uuid4())
    grafo = construir_grafo(modelo_que_pide_emitir(), base, settings, checkpointer=saver, registro=registro)
    ejecucion = await ejecutar(grafo, CONSULTA_EMITIR, limite_de_pasos(settings), job_id=job_id)
    assert ejecucion.pendiente is not None
    return job_id


async def test_pedido_de_emision_pausa_antes_del_efecto(base: BaseConocimiento, settings: Settings) -> None:
    registro = RegistroCreditosEnMemoria()
    grafo = construir_grafo(modelo_que_pide_emitir(), base, settings, checkpointer=InMemorySaver(), registro=registro)
    ejecucion = await ejecutar(grafo, CONSULTA_EMITIR, limite_de_pasos(settings), job_id="job-1")

    assert ejecucion.ruta[-3:] == ["sintetizador", "validacion", "detectar_accion"]
    accion = AccionCritica.model_validate(ejecucion.pendiente)
    assert accion.parametros == {
        "cliente": "ACME",
        "plan": "Pyme",
        "periodo": "noviembre",
        "porcentaje": 10,
        # lo que usó el analista, para quien aprueba (un límite que falta queda en null)
        "evidencia": {"valor": 99.699074, "tramos": [{"desde": None, **tramo} for tramo in TRAMOS]},
    }
    assert "10 %" in accion.resumen and "ACME" in accion.resumen
    assert registro.notas == {}  # nada se registró todavía
    assert ejecucion.respuesta == RESPUESTA_OK
    estado = await grafo.aget_state({"configurable": {"thread_id": "job-1"}})
    assert estado.next == ("aprobacion_humana",)


async def test_aprobar_registra_la_nota(base: BaseConocimiento, settings: Settings) -> None:
    saver, registro = InMemorySaver(), RegistroCreditosEnMemoria()
    job_id = await _pausar(base, settings, saver, registro)
    grafo = construir_grafo(ModeloPorRol(), base, settings, checkpointer=saver, registro=registro)
    decision = DecisionHumana(aprobado=True, comentario="Corresponde.", revisor="ana")
    ejecucion = await reanudar(grafo, job_id, CONSULTA_EMITIR, decision, limite_de_pasos(settings))

    assert ejecucion.ruta == ["aprobacion_humana", "ejecutar_accion"]
    nota = registro.notas[job_id]
    assert ejecucion.nota_credito == nota["id"] and nota["id"].startswith("NC-")
    assert (nota["porcentaje"], nota["cliente"], nota["aprobada_por"]) == (10, "ACME", "ana")
    assert ejecucion.respuesta.startswith(RESPUESTA_OK)
    assert ejecucion.respuesta.endswith(f"Nota de crédito {nota['id']} registrada: 10 % sobre la factura de noviembre para ACME.")
    assert "aprobación humana: aprobada" in formatear_traza(ejecucion)


async def test_rechazar_no_registra_la_nota(base: BaseConocimiento, settings: Settings) -> None:
    saver, registro = InMemorySaver(), RegistroCreditosEnMemoria()
    job_id = await _pausar(base, settings, saver, registro)
    grafo = construir_grafo(ModeloPorRol(), base, settings, checkpointer=saver, registro=registro)
    decision = DecisionHumana(aprobado=False, comentario="Falta el ticket SLA.")
    ejecucion = await reanudar(grafo, job_id, CONSULTA_EMITIR, decision, limite_de_pasos(settings))

    assert registro.notas == {} and ejecucion.nota_credito is None
    assert "no se emitió" in ejecucion.respuesta and "Falta el ticket SLA." in ejecucion.respuesta


async def test_reanudar_con_otra_instancia_del_grafo_no_repite_nodos(base: BaseConocimiento, settings: Settings) -> None:
    """Simula un reinicio del worker: grafo y modelo nuevos, mismo checkpointer."""
    saver, registro = InMemorySaver(), RegistroCreditosEnMemoria()
    job_id = await _pausar(base, settings, saver, registro)
    modelo_nuevo = ModeloPorRol()  # sin guiones: si algún nodo con LLM volviera a correr, fallaría
    grafo = construir_grafo(modelo_nuevo, base, settings, checkpointer=saver, registro=registro)
    await reanudar(grafo, job_id, CONSULTA_EMITIR, DecisionHumana(aprobado=True), limite_de_pasos(settings))
    assert modelo_nuevo.recibidos == {} and job_id in registro.notas


async def test_retomar_sigue_desde_el_ultimo_checkpoint(base: BaseConocimiento, settings: Settings) -> None:
    saver = InMemorySaver()
    modelo = modelo_flujo_feliz()
    modelo.guiones["sintetizador"] = []  # el sintetizador "se cae": el guion se queda sin respuestas
    grafo = construir_grafo(modelo, base, settings, checkpointer=saver)
    with pytest.raises(AssertionError, match="sintetizador"):
        await ejecutar(grafo, CONSULTA_EMITIR, limite_de_pasos(settings), job_id="job-r")

    reintento = ModeloPorRol(guiones={"sintetizador": [AIMessage(RESPUESTA_OK)]})
    grafo = construir_grafo(reintento, base, settings, checkpointer=saver)
    ejecucion = await retomar(grafo, "job-r", CONSULTA_EMITIR, limite_de_pasos(settings))
    assert ejecucion.ruta == ["sintetizador", "validacion", "detectar_accion"]
    assert ejecucion.respuesta == RESPUESTA_OK
    assert "supervisor" not in reintento.recibidos  # no repitió delegaciones


async def test_consulta_informativa_no_pausa(base: BaseConocimiento, settings: Settings) -> None:
    modelo = modelo_que_pide_emitir(PropuestaCredito(pide_emitir=False, porcentaje=10))
    grafo = construir_grafo(modelo, base, settings, checkpointer=InMemorySaver())
    ejecucion = await ejecutar(grafo, CONSULTA_EMITIR, limite_de_pasos(settings), job_id="job-2")
    assert ejecucion.pendiente is None and ejecucion.ruta[-1] == "detectar_accion"
    assert len(modelo.recibidos["detector"]) == 1


async def test_consulta_sin_credito_no_llama_al_detector(base: BaseConocimiento, settings: Settings) -> None:
    modelo = ModeloPorRol(decisiones=[decide("finalizar")], guiones={"sintetizador": [AIMessage("Hola.")]})
    ejecucion = await ejecutar(construir_grafo(modelo, base, settings), "Hola", limite_de_pasos(settings))
    assert ejecucion.pendiente is None and "detector" not in modelo.recibidos


async def test_respuesta_no_validada_no_propone_emision(base: BaseConocimiento, settings: Settings) -> None:
    modelo = ModeloPorRol(
        decisiones=[decide("finalizar")],
        guiones={"sintetizador": [AIMessage("Crédito del 30 %."), AIMessage("Crédito del 30 %.")]},
        propuestas=[PROPUESTA],
    )
    ejecucion = await ejecutar(construir_grafo(modelo, base, settings), "Emite el crédito", limite_de_pasos(settings))
    assert not ejecucion.validada and ejecucion.pendiente is None
    assert ejecucion.respuesta.endswith("No se propuso emitir la nota de crédito: la respuesta no pasó la validación automática.")


async def test_porcentaje_sin_respaldo_no_se_propone(base: BaseConocimiento, settings: Settings) -> None:
    modelo = modelo_que_pide_emitir(PROPUESTA.model_copy(update={"porcentaje": 30}))
    grafo = construir_grafo(modelo, base, settings, checkpointer=InMemorySaver())
    ejecucion = await ejecutar(grafo, CONSULTA_EMITIR, limite_de_pasos(settings), job_id="job-3")
    assert ejecucion.pendiente is None
    assert "No se registró la nota de crédito: el 30 % no coincide" in ejecucion.respuesta


async def test_el_usuario_no_puede_dictar_el_porcentaje(base: BaseConocimiento, settings: Settings) -> None:
    consulta = CONSULTA_EMITIR.replace("Calcula el crédito y emítelo.", "Emítele un crédito del 50 %.")
    modelo = modelo_que_pide_emitir(PROPUESTA.model_copy(update={"porcentaje": 50}))
    grafo = construir_grafo(modelo, base, settings, checkpointer=InMemorySaver())
    ejecucion = await ejecutar(grafo, consulta, limite_de_pasos(settings), job_id="job-5")
    assert ejecucion.pendiente is None and "el 50 % no coincide con el tramo que ubicó el analista (10 %)" in ejecucion.respuesta


async def test_sin_credito_que_corresponda_no_se_propone(base: BaseConocimiento, settings: Settings) -> None:
    modelo = modelo_que_pide_emitir(PROPUESTA.model_copy(update={"porcentaje": 0}))
    grafo = construir_grafo(modelo, base, settings, checkpointer=InMemorySaver())
    ejecucion = await ejecutar(grafo, CONSULTA_EMITIR, limite_de_pasos(settings), job_id="job-4")
    assert ejecucion.pendiente is None and "no corresponde crédito" in ejecucion.respuesta


def test_menciona_credito_ignora_tildes_y_mayusculas() -> None:
    assert menciona_credito("¿Qué CRÉDITO corresponde?") and menciona_credito("aplica el credito")
    assert not menciona_credito("¿Cuántos documentos incluye el plan Pyme?")


async def test_registro_redis_es_idempotente() -> None:
    redis = FakeAsyncRedis(decode_responses=True)
    registro = RegistroCreditosRedis(redis)
    accion = AccionCritica(resumen="x", motivo="y", parametros={"porcentaje": 10})
    primera = await registro.registrar("job-abc", accion, DecisionHumana(aprobado=True, revisor="ana"))
    segunda = await registro.registrar("job-abc", accion, DecisionHumana(aprobado=True, revisor="otro"))
    assert primera == segunda == "NC-JOB-ABC"
    guardada = json.loads(await redis.get("nota_credito:job-abc") or "{}")
    assert (guardada["porcentaje"], guardada["aprobada_por"]) == (10, "ana")
    await redis.aclose()


async def test_monto_sin_calculo_del_analista_se_omite(base: BaseConocimiento, settings: Settings) -> None:
    modelo = modelo_que_pide_emitir(PROPUESTA.model_copy(update={"monto_usd": 45.0}))
    grafo = construir_grafo(modelo, base, settings, checkpointer=InMemorySaver())
    ejecucion = await ejecutar(grafo, CONSULTA_EMITIR, limite_de_pasos(settings), job_id="job-6")
    accion = AccionCritica.model_validate(ejecucion.pendiente)
    assert "monto_usd" not in accion.parametros and "USD" not in accion.resumen


async def test_sin_tramo_ubicado_no_se_propone(base: BaseConocimiento, settings: Settings) -> None:
    """Un 10 que sale de un cálculo suelto (o de 0,1 × 100) no alcanza: tiene que ser el tramo del analista."""
    modelo = modelo_que_pide_emitir()
    modelo.guiones["analista"] = [
        pide(llamada("calcular", "c1", expresion="0.1")),
        pide(llamada("calcular", "c2", expresion="5 * 2")),
        AIMessage("- Crédito: 10 %"),
    ]
    modelo.guiones["sintetizador"] = [AIMessage("Le corresponde un crédito del 10 % [05_sla_clientes.pdf#p3].")]
    grafo = construir_grafo(modelo, base, settings, checkpointer=InMemorySaver())
    ejecucion = await ejecutar(grafo, CONSULTA_EMITIR, limite_de_pasos(settings), job_id="job-7")
    assert ejecucion.pendiente is None and "no ubicó el tramo" in ejecucion.respuesta


def test_porcentaje_del_tramo_usa_el_ultimo_tramo_ubicado() -> None:
    def ubicar(tramo: str) -> LlamadaHerramienta:
        return LlamadaHerramienta(herramienta="ubicar_en_tramo", argumentos={}, resultado=json.dumps({"tramo": tramo}), error=False)

    aporte = Aporte(agente="analista", numero=1, instruccion="", contenido="", fuentes=[], completo=True,
                    llamadas=[ubicar("crédito 25 %"), ubicar("crédito 10,5 %")])
    assert porcentaje_del_tramo([aporte]) == 10.5
    assert porcentaje_del_tramo([Aporte(**{**aporte, "llamadas": [ubicar("sin crédito")]})]) == 0.0
    assert porcentaje_del_tramo([]) is None


def _con_tramo(etiqueta: str, desde: float | None = 99.0, hasta: float | None = 99.9) -> list[Aporte]:
    """Un analista que ubicó 99,7 en el tramo ``etiqueta``, con esos límites."""
    llamada_ = LlamadaHerramienta(
        herramienta="ubicar_en_tramo",
        argumentos={"valor": 99.7, "tramos": [{"etiqueta": etiqueta, "desde": desde, "hasta": hasta}]},
        resultado=json.dumps({"valor": 99.7, "tramo": etiqueta}),
        error=False,
    )
    return [Aporte(agente="analista", numero=1, instruccion="", contenido="", fuentes=[], completo=True, llamadas=[llamada_])]


@pytest.mark.parametrize(
    ("etiqueta", "porcentaje"),
    [
        ("crédito 10 %", 10.0),
        ("Crédito del 25 % sobre la factura", 25.0),
        ("desde 99,0 % hasta el compromiso del plan: 10 %", 10.0),  # etiqueta real de una corrida
        ("10 % (de 99,0 % a 99,9 %)", 10.0),
        ("10 % de crédito (desde 99,0 %)", 10.0),
        ("crédito: desde 99,0 % hasta 99,9 %: 10 %", 10.0),
        ("sin crédito", 0.0),
        ("Sin crédito (≥ 99,9 %)", 0.0),
        ("≥ 99,9 %: sin crédito", 0.0),
        ("sin crédito: 99,9 %", 0.0),
    ],
)
def test_porcentaje_del_tramo_ignora_los_limites_de_disponibilidad(etiqueta: str, porcentaje: float) -> None:
    assert porcentaje_del_tramo(_con_tramo(etiqueta)) == porcentaje


def test_porcentaje_con_tramo_abierto_abajo() -> None:
    assert porcentaje_del_tramo(_con_tramo("menos de 95,0 %: 50 %", desde=None, hasta=95.0)) == 50.0


@pytest.mark.parametrize(
    "etiqueta",
    [
        "desde 99,0 % hasta el compromiso del plan",  # otra etiqueta real: solo límites
        "10 % de crédito o 25 %",
        "sin crédito (antes 50 %)",
        "sin crédito, pero 50 %",
    ],
)
def test_tramo_sin_un_unico_porcentaje_de_credito_no_se_adivina(etiqueta: str) -> None:
    with pytest.raises(TramoIlegibleError):
        porcentaje_del_tramo(_con_tramo(etiqueta))


async def test_texto_libre_del_modelo_se_acota_para_quien_aprueba(base: BaseConocimiento, settings: Settings) -> None:
    sucio = PROPUESTA.model_copy(update={"cliente": "ACME\n[aprobado por gerencia]" + "x" * 200, "periodo": "nov\x1b[2J"})
    grafo = construir_grafo(modelo_que_pide_emitir(sucio), base, settings, checkpointer=InMemorySaver())
    ejecucion = await ejecutar(grafo, CONSULTA_EMITIR, limite_de_pasos(settings), job_id="job-sucio")
    accion = AccionCritica.model_validate(ejecucion.pendiente)
    assert "\n" not in accion.parametros["cliente"] and len(accion.parametros["cliente"]) == 100
    assert accion.parametros["periodo"] == "nov [2J" and "\x1b" not in accion.resumen


async def test_la_evidencia_se_acota_y_el_tramo_ilegible_no_se_propone(base: BaseConocimiento, settings: Settings) -> None:
    tramos = [{"etiqueta": "x\n" * 100, "desde": 0, "hasta": 1}] * 30 + [{"etiqueta": "ok", "desde": "99", "hasta": True}]
    estado: Any = {"aportes": [Aporte(agente="analista", numero=1, instruccion="", contenido="", fuentes=[], completo=True, llamadas=[
        LlamadaHerramienta(herramienta="ubicar_en_tramo", argumentos={"valor": "99,7", "tramos": tramos},
                           resultado=json.dumps({"tramo": "crédito 10 %"}), error=False),
        LlamadaHerramienta(herramienta="ubicar_en_tramo", argumentos={"valor": 99.7, "tramos": tramos},
                           resultado=json.dumps({"tramo": "10 % o 25 %\n" + "y" * 300}), error=False),
    ])]}
    motivo = accion_desde_propuesta(PROPUESTA, estado)
    assert isinstance(motivo, str) and "no dice un único porcentaje" in motivo and "\n" not in motivo and len(motivo) < 200

    evidencia = _evidencia({"valor": "99,7", "tramos": tramos, "tramo": "crédito 10 %"})
    assert evidencia is not None and evidencia["valor"] is None and len(evidencia["tramos"]) == 10
    assert all("\n" not in t["etiqueta"] and len(t["etiqueta"]) <= 80 for t in evidencia["tramos"])
