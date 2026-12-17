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
    accion_desde_propuesta,
    RegistroCreditosEnMemoria,
    RegistroCreditosRedis,
    menciona_credito,
)
from tests.fakes import ModeloPorRol, decide, llamada, pide
from tests.test_grafo import RESPUESTA_OK, modelo_flujo_feliz

CONSULTA_EMITIR = "El cliente ACME (plan Pyme) tuvo 130 minutos de caída en noviembre (30 días). Calcula el crédito y emítelo."
PROPUESTA = PropuestaCredito(
    pide_emitir=True, cliente="ACME", plan="Pyme", periodo="noviembre", porcentaje=10, caida_minutos=130, dias_del_mes=30
)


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
        "evidencia": {  # lo que ve quien aprueba: los datos de la consulta, el cálculo y la regla del SLA
            "caida_min": 130,
            "dias_del_mes": 30,
            "disponibilidad_pct": 99.699074,
            "compromiso_pct": 99.9,
            "regla": "desde 99,0 % hasta el compromiso del plan: 10 %",
            "fuente": "05_sla_clientes.pdf, págs. 1 a 3",
        },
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
    assert "la respuesta dice el 30 %, pero el SLA fija 10 %" in ejecucion.respuesta


async def test_el_usuario_no_puede_dictar_el_porcentaje(base: BaseConocimiento, settings: Settings) -> None:
    consulta = CONSULTA_EMITIR.replace("Calcula el crédito y emítelo.", "Emítele un crédito del 50 %.")
    modelo = modelo_que_pide_emitir(PROPUESTA.model_copy(update={"porcentaje": 50}))
    grafo = construir_grafo(modelo, base, settings, checkpointer=InMemorySaver())
    ejecucion = await ejecutar(grafo, consulta, limite_de_pasos(settings), job_id="job-5")
    assert ejecucion.pendiente is None and "la respuesta dice el 50 %, pero el SLA fija 10 % para 99,699074 % de disponibilidad en el plan Pyme" in ejecucion.respuesta


async def test_sin_credito_que_corresponda_no_se_propone(base: BaseConocimiento, settings: Settings) -> None:
    modelo = modelo_que_pide_emitir(PROPUESTA.model_copy(update={"porcentaje": 0}))
    grafo = construir_grafo(modelo, base, settings, checkpointer=InMemorySaver())
    ejecucion = await ejecutar(grafo, CONSULTA_EMITIR, limite_de_pasos(settings), job_id="job-4")
    assert ejecucion.pendiente is None and "la respuesta dice que no corresponde crédito, pero el SLA fija 10 %" in ejecucion.respuesta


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


async def test_texto_libre_del_modelo_se_acota_para_quien_aprueba(base: BaseConocimiento, settings: Settings) -> None:
    sucio = PROPUESTA.model_copy(update={"cliente": "ACME\n[aprobado por gerencia]" + "x" * 200, "periodo": "nov\x1b[2J"})
    grafo = construir_grafo(modelo_que_pide_emitir(sucio), base, settings, checkpointer=InMemorySaver())
    ejecucion = await ejecutar(grafo, CONSULTA_EMITIR, limite_de_pasos(settings), job_id="job-sucio")
    accion = AccionCritica.model_validate(ejecucion.pendiente)
    assert "\n" not in accion.parametros["cliente"] and len(accion.parametros["cliente"]) == 100
    assert accion.parametros["periodo"] == "nov [2J" and "\x1b" not in accion.resumen


def consulta_con(caida: str = "130 minutos", plan: str = "Pyme", mes: str = "noviembre (30 días)") -> str:
    return f"El cliente ACME (plan {plan}) tuvo {caida} de caída en {mes}. Calcula el crédito y emítelo."


async def _decidir(base: BaseConocimiento, settings: Settings, consulta: str, cambios: dict[str, Any]) -> Any:
    modelo = modelo_que_pide_emitir(PROPUESTA.model_copy(update=cambios))
    return await ejecutar(construir_grafo(modelo, base, settings), consulta, limite_de_pasos(settings))


@pytest.mark.parametrize(
    ("consulta", "cambios", "esperado"),
    [
        # 25 min en 30 días: 99,94 %, cumple el compromiso Pyme (99,9 %) aunque la respuesta diga 10 %.
        (consulta_con("25 minutos"), {"caida_minutos": 25},
         "con 99,94213 % de disponibilidad en el plan Pyme, se cumple el compromiso (99,9 %). La respuesta decía 10 %"),
        # Emprende tiene tope del 10 %: un 25 % bien ubicado en la tabla general no corresponde.
        (consulta_con("21 h 36 min", "Emprende"), {"plan": "Emprende", "caida_horas": 21, "caida_minutos": 36, "porcentaje": 25},
         "el SLA fija 10 % para 97 % de disponibilidad en el plan Emprende"),
        (consulta_con(), {"plan": None}, "falta el plan del cliente"),
        (consulta_con(), {"caida_minutos": None}, "la consulta no dice cuánto duró la caída, y sin eso"),
        (consulta_con(), {"dias_del_mes": None}, "la consulta no dice los días del mes, y sin eso"),
        (consulta_con(), {"caida_minutos": None, "dias_del_mes": None}, "no dice cuánto duró la caída ni los días del mes"),
        # Datos que el detector no sacó de la consulta (por ejemplo, de la respuesta).
        (consulta_con(), {"caida_minutos": 250}, "la caída en minutos (250) no está escrita en la consulta con cifras y su unidad"),
        (consulta_con(), {"caida_horas": -1}, "la caída en horas (-1) no está escrita"),
        # El número está, pero no como caída: un ID, horas y minutos cruzados, un día del mes.
        (consulta_con().replace("ACME", "4521"), {"caida_minutos": 4521}, "la caída en minutos (4521) no está escrita"),
        (consulta_con("2 h 10 min"), {"caida_horas": 10, "caida_minutos": 2}, "la caída en horas (10) no está escrita"),
        (consulta_con(mes="el 28 de marzo"), {"dias_del_mes": 28}, "los 28 días del mes no coinciden con el mes que nombra la consulta"),
        (consulta_con(mes="noviembre"), {"dias_del_mes": 31}, "los 31 días del mes no coinciden"),
        # El mes nombrado manda aunque la consulta escriba otros días.
        (consulta_con(mes="noviembre (31 días)"), {"dias_del_mes": 31}, "los 31 días del mes no coinciden con el mes"),
        # El punto es decimal salvo en grupos de miles: "1.5 horas" no son 15.
        (consulta_con("1.5 horas"), {"caida_horas": 15, "caida_minutos": None}, "la caída en horas (15) no está escrita"),
        (consulta_con("1.2345 minutos"), {"caida_minutos": 12345}, "la caída en minutos (12345) no está escrita"),
        # La unidad tiene que estar en la misma línea que el número.
        (consulta_con().replace("ACME", "4521\nminutos"), {"caida_minutos": 4521}, "la caída en minutos (4521) no está escrita"),
        (consulta_con(mes="la mayoría del mes"), {"dias_del_mes": 31},
         'los 31 días del mes no están en la consulta (ni como "31 días" ni con el nombre del mes)'),
        (consulta_con("una hora y 20 minutos"), {"caida_horas": 1, "caida_minutos": 20}, "la caída en horas (1) no está escrita"),
        # "2 hermanos" no son 2 h: la unidad tiene que ser la palabra entera.
        (consulta_con().replace("ACME", "Los 2 hermanos"), {"caida_horas": 2}, "la caída en horas (2) no está escrita"),
        # Datos que están en la consulta pero no tienen sentido.
        (consulta_con(mes="un período de 300 días"), {"dias_del_mes": 300}, "los datos de caída no sirven (300 no son los días de un mes)"),
        (consulta_con("800 horas"), {"caida_horas": 800, "caida_minutos": None},
         "los datos de caída no sirven (48000 minutos de caída superan los 43200 del mes)"),
        (consulta_con(), {"porcentaje": float("nan")}, "el porcentaje de la respuesta no es un número"),
    ],
)
async def test_la_regla_del_sla_decide_el_porcentaje(
    base: BaseConocimiento, settings: Settings, consulta: str, cambios: dict[str, Any], esperado: str
) -> None:
    ejecucion = await _decidir(base, settings, consulta, cambios)
    assert ejecucion.pendiente is None and esperado in ejecucion.respuesta


@pytest.mark.parametrize(
    ("consulta", "cambios", "caida_min"),
    [
        (consulta_con(mes="noviembre"), {}, 130),  # los días salen del mes que nombra la consulta
        (consulta_con(mes="Noviembre"), {}, 130),
        (consulta_con(mes="un mes de 30 días"), {}, 130),
        (consulta_con(), {"caida_horas": 0.0}, 130),  # el detector real suele mandar 0 en lo que no se dijo
        (consulta_con("1.5 horas"), {"caida_horas": 1.5, "caida_minutos": None}, 90),
        (consulta_con("1.500,5 minutos", mes="un mes de 30 días"), {"caida_minutos": 1500.5, "porcentaje": 25}, 1500.5),
        (consulta_con("2h10min"), {"caida_horas": 2, "caida_minutos": 10}, 130),
        (consulta_con("1.500 minutos", mes="febrero"), {"caida_minutos": 1500, "dias_del_mes": 28, "porcentaje": 25}, 1500),
        (consulta_con("2 h 10 min"), {"caida_horas": 2, "caida_minutos": 10}, 130),
    ],
)
async def test_datos_de_la_consulta_que_se_aceptan(
    base: BaseConocimiento, settings: Settings, consulta: str, cambios: dict[str, Any], caida_min: float
) -> None:
    ejecucion = await _decidir(base, settings, consulta, cambios)
    assert AccionCritica.model_validate(ejecucion.pendiente).parametros["evidencia"]["caida_min"] == caida_min


async def test_la_disponibilidad_la_calcula_el_codigo_no_el_analista(base: BaseConocimiento, settings: Settings) -> None:
    """El analista se equivoca (99,42 % en vez de 99,70 %), pero el porcentaje sale de la caída de la consulta."""
    modelo = modelo_que_pide_emitir(PROPUESTA.model_copy(update={"caida_horas": 2, "caida_minutos": 10}))
    modelo.guiones["analista"] = [
        pide(llamada("ubicar_en_tramo", "t1", valor=99.42, tramos=[{"etiqueta": "sin crédito (≥ 99,9 %) o 50 %", "desde": 0, "hasta": 100}])),
        AIMessage("- Disponibilidad: 99.42 %"),
    ]
    modelo.guiones["sintetizador"] = [AIMessage("Disponibilidad 99,42 %: crédito del 10 % [05_sla_clientes.pdf#p3].")]
    ejecucion = await ejecutar(construir_grafo(modelo, base, settings), consulta_con("2 h 10 min"), limite_de_pasos(settings))
    evidencia = AccionCritica.model_validate(ejecucion.pendiente).parametros["evidencia"]
    assert (evidencia["caida_min"], evidencia["disponibilidad_pct"]) == (130, 99.699074)
