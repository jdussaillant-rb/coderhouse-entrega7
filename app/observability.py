"""Trazas de cada ejecución hacia Arize Phoenix (OpenTelemetry + OpenInference).

``LangChainInstrumentor`` engancha los callbacks de LangChain/LangGraph: cada nodo
del grafo, cada agente ReAct, cada herramienta y cada llamada al modelo queda como
un span, con sus entradas, salidas, tokens y latencia. Phoenix calcula el costo de
cada llamada a partir de los tokens y del modelo.

Cada corrida de un trabajo se marca con ``session.id = job_id``: la ejecución y su
reanudación después de la aprobación humana quedan juntas en la vista *Sessions*.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager

from openinference.instrumentation import using_attributes
from openinference.instrumentation.langchain import LangChainInstrumentor
from opentelemetry.sdk.trace import TracerProvider

from app.config import Settings

logger = logging.getLogger("observabilidad")

_instrumentor = LangChainInstrumentor()


def instrumentar(proveedor: TracerProvider) -> None:
    """Manda a ``proveedor`` los spans de LangChain/LangGraph (reemplaza una instrumentación anterior)."""
    if _instrumentor.is_instrumented_by_opentelemetry:
        _instrumentor.uninstrument()
    _instrumentor.instrument(tracer_provider=proveedor)


def desinstrumentar() -> None:
    if _instrumentor.is_instrumented_by_opentelemetry:
        _instrumentor.uninstrument()


def iniciar_observabilidad(settings: Settings) -> TracerProvider | None:
    """Configura el envío de trazas a Phoenix. Se llama una vez, al arrancar el worker."""
    if not settings.trazas_activas:
        logger.info("Trazas desactivadas (TRAZAS_ACTIVAS=false).")
        return None
    from phoenix.otel import register

    endpoint = f"{settings.phoenix_endpoint.rstrip('/')}/v1/traces"
    proveedor = register(project_name=settings.phoenix_proyecto, endpoint=endpoint, batch=True, verbose=False)
    instrumentar(proveedor)
    logger.info("Trazas hacia Phoenix: %s (proyecto %s)", endpoint, settings.phoenix_proyecto)
    return proveedor


@contextmanager
def sesion(job_id: str, tipo: str) -> Iterator[None]:
    """Marca los spans de esta corrida con el trabajo al que pertenecen."""
    with using_attributes(session_id=job_id, metadata={"job_id": job_id, "tipo": tipo}, tags=[tipo]):
        yield
