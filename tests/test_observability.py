from __future__ import annotations

from collections.abc import Iterator

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.base_conocimiento import BaseConocimiento
from app.config import Settings
from app.graph import construir_grafo, ejecutar, limite_de_pasos
from app.observability import desinstrumentar, iniciar_observabilidad, instrumentar, sesion
from tests.test_grafo import modelo_flujo_feliz

CONSULTA = "Un cliente Pyme tuvo 130 minutos de caída en un mes de 30 días. ¿Qué crédito le corresponde?"


@pytest.fixture
def exportador() -> Iterator[InMemorySpanExporter]:
    exportador = InMemorySpanExporter()
    proveedor = TracerProvider()
    proveedor.add_span_processor(SimpleSpanProcessor(exportador))
    instrumentar(proveedor)
    yield exportador
    desinstrumentar()


def test_sin_trazas_no_instrumenta() -> None:
    assert iniciar_observabilidad(Settings(trazas_activas=False)) is None


async def test_cada_nodo_del_grafo_genera_un_span(
    exportador: InMemorySpanExporter, base: BaseConocimiento, settings: Settings
) -> None:
    grafo = construir_grafo(modelo_flujo_feliz(), base, settings)
    with sesion("job-123", "ejecutar"):
        await ejecutar(grafo, CONSULTA, limite_de_pasos(settings))

    nombres = {s.name for s in exportador.get_finished_spans()}
    assert {"supervisor", "investigador", "analista", "sintetizador", "validacion", "detectar_accion"} <= nombres
    assert {"buscar_documentos", "calcular", "ubicar_en_tramo"} <= nombres  # también las herramientas


async def test_spans_llevan_el_trabajo_como_sesion(
    exportador: InMemorySpanExporter, base: BaseConocimiento, settings: Settings
) -> None:
    grafo = construir_grafo(modelo_flujo_feliz(), base, settings)
    with sesion("job-123", "ejecutar"):
        await ejecutar(grafo, CONSULTA, limite_de_pasos(settings))

    spans = exportador.get_finished_spans()
    assert spans and all((s.attributes or {}).get("session.id") == "job-123" for s in spans)
    raiz = next(s for s in spans if s.parent is None)
    assert '"job_id": "job-123"' in str((raiz.attributes or {}).get("metadata"))
