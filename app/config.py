"""Configuración del orquestador, validada con Pydantic.

Todo sale de variables de entorno (o de un ``.env``): la API key nunca queda en
el código. ``Settings`` valida al cargar, así que un ``ORQ_MAX_DELEGACIONES``
fuera de rango falla al arrancar con el nombre de la variable en el mensaje.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, ConfigDict, Field, ValidationError

# Variable de entorno -> campo de Settings.
VARIABLES_DE_ENTORNO: dict[str, str] = {
    "LLM_MODEL": "llm_model",
    "LLM_TEMPERATURE": "llm_temperature",
    "LLM_TIMEOUT": "llm_timeout",
    "EMBEDDINGS_MODEL": "embeddings_model",
    "VECTORSTORE_DIR": "vectorstore_dir",
    "BUSQUEDA_K": "busqueda_k",
    "ORQ_MAX_DELEGACIONES": "max_delegaciones",
    "ORQ_MAX_INTENTOS_SINTESIS": "max_intentos_sintesis",
    "ESPECIALISTA_MAX_PASOS": "especialista_max_pasos",
    "REDIS_URL": "redis_url",
    "TRAZAS_ACTIVAS": "trazas_activas",
    "PHOENIX_COLLECTOR_ENDPOINT": "phoenix_endpoint",
    "PHOENIX_PROJECT_NAME": "phoenix_proyecto",
    "WORKER_CONCURRENCIA": "worker_concurrencia",
    "JOB_TTL_S": "job_ttl_s",
    "APROBACION_TOKEN": "aprobacion_token",
}


class ConfiguracionInvalidaError(ValueError):
    """Alguna variable de entorno tiene un valor no permitido."""


class FaltaVariableError(RuntimeError):
    """Falta una variable obligatoria (por ejemplo, la API key)."""


class Settings(BaseModel):
    """Parámetros del orquestador. Inmutable una vez creado."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    llm_model: str = Field(default="gpt-4o-mini", min_length=1)
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_timeout: float = Field(default=30.0, gt=0)
    embeddings_model: str = Field(default="text-embedding-3-small", min_length=1)
    vectorstore_dir: Path = Path("vectorstore")
    # Fragmentos que devuelve cada búsqueda del investigador.
    busqueda_k: int = Field(default=4, ge=1, le=10)
    # Techo de delegaciones del supervisor a especialistas. El caso típico usa 2
    # (investigador y analista) y cada refinamiento suma 1; al llegar al techo
    # se pasa a la síntesis con lo que haya, así nunca hay un "supervisor infinito".
    max_delegaciones: int = Field(default=5, ge=1, le=12)
    # Síntesis que puede rechazar la validación antes de cerrar igual, con aviso.
    max_intentos_sintesis: int = Field(default=2, ge=1, le=4)
    # recursion_limit del agente ReAct de cada especialista: cada vuelta
    # modelo + herramienta usa 2 pasos, así que 16 permite 7 llamadas y la respuesta
    # (el analista hace una llamada por resultado intermedio y suele necesitar 6 o 7).
    especialista_max_pasos: int = Field(default=16, ge=3, le=30)

    # --- API, worker y observabilidad (PE7) ---
    # Redis guarda el estado de los trabajos, la cola y los checkpoints de LangGraph.
    redis_url: str = Field(default="redis://localhost:6379/0", pattern=r"^rediss?://")
    # Trazas hacia Arize Phoenix (OpenTelemetry + OpenInference). False = no se instrumenta.
    trazas_activas: bool = True
    phoenix_endpoint: str = Field(default="http://localhost:6006", pattern=r"^https?://")
    phoenix_proyecto: str = Field(default="orquestador-pe7", min_length=1)
    # Trabajos que el worker procesa a la vez (cada uno es una ejecución del grafo).
    worker_concurrencia: int = Field(default=5, ge=1, le=20)
    # Cuánto viven en Redis un trabajo y sus checkpoints desde la última escritura.
    job_ttl_s: int = Field(default=7 * 24 * 3600, ge=60)
    # Si se define, POST /tasks/{id}/approve exige el header X-Revisor-Token con este valor,
    # así quien encola una tarea no puede aprobar su propia acción crítica. Vacío = sin control.
    aprobacion_token: str = Field(default="", repr=False)

    @classmethod
    def from_env(cls, **overrides: Any) -> Settings:
        """Crea la configuración desde el entorno; ``overrides`` tiene prioridad.

        Las variables vacías se ignoran (se usa el default).
        """
        load_dotenv()
        valores: dict[str, Any] = {}
        for variable, campo in VARIABLES_DE_ENTORNO.items():
            valor = os.getenv(variable)
            if valor is not None and valor.strip():
                valores[campo] = valor.strip()
        valores.update({k: v for k, v in overrides.items() if v is not None})
        try:
            return cls(**valores)
        except ValidationError as exc:
            errores = "; ".join(
                f"{_nombre_variable(str(e['loc'][0])) if e['loc'] else 'config'}: {e['msg']}"
                for e in exc.errors()
            )
            raise ConfiguracionInvalidaError("Configuración inválida -> " + errores) from exc


def _nombre_variable(campo: str) -> str:
    """Traduce un campo de Settings a su variable de entorno, para errores legibles."""
    for variable, nombre in VARIABLES_DE_ENTORNO.items():
        if nombre == campo:
            return variable
    return campo


def url_sin_credenciales(url: str) -> str:
    """La URL para mostrar en logs: ``redis://:clave@host:6379/0`` -> ``redis://***@host:6379/0``."""
    partes = urlsplit(url)
    if "@" not in partes.netloc:
        return url
    return urlunsplit(partes._replace(netloc="***@" + partes.netloc.rsplit("@", 1)[1]))


def exigir_variable(nombre: str) -> str:
    """Devuelve la variable de entorno ``nombre`` o falla con un mensaje claro."""
    load_dotenv()
    valor = os.getenv(nombre, "").strip()
    if not valor:
        raise FaltaVariableError(f"Falta {nombre} en el entorno o en .env (ver .env.example).")
    return valor


def crear_llm(settings: Settings) -> BaseChatModel:
    """Modelo de chat de OpenAI, compartido por el supervisor, los especialistas y la síntesis."""
    from langchain_openai import ChatOpenAI

    exigir_variable("OPENAI_API_KEY")
    return ChatOpenAI(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout,
        max_retries=2,
    )


def crear_embeddings(settings: Settings) -> Embeddings:
    """Embeddings de OpenAI para la base vectorial del investigador."""
    from langchain_openai import OpenAIEmbeddings

    exigir_variable("OPENAI_API_KEY")
    return OpenAIEmbeddings(model=settings.embeddings_model, max_retries=2)
