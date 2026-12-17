"""Mensajes de una línea para los errores que llegan al cliente (sin traceback)."""

from __future__ import annotations

import openai


def describir_error_de_api(error: openai.APIError) -> str:
    """Mensaje de una línea para errores de OpenAI (clave inválida, sin red, modelo inexistente)."""
    if isinstance(error, openai.AuthenticationError):
        return "OpenAI rechazó la API key: revisa OPENAI_API_KEY en .env."
    if isinstance(error, openai.NotFoundError):
        return "OpenAI no encontró el modelo: revisa LLM_MODEL y EMBEDDINGS_MODEL en .env."
    if isinstance(error, openai.APIConnectionError):
        return "No se pudo conectar con OpenAI: revisa la conexión a internet."
    if isinstance(error, openai.RateLimitError):
        return "OpenAI rechazó la solicitud por límite de uso o saldo: revisa tu cuenta."
    return f"Error de la API de OpenAI: {error}"


def describir_error(error: BaseException) -> str:
    """Lo que se guarda en ``error`` cuando un trabajo pasa a FAILED: una línea, sin traceback."""
    if isinstance(error, openai.APIError):
        return describir_error_de_api(error)
    detalle = " ".join(str(error).split())
    return f"{type(error).__name__}: {detalle}" if detalle else type(error).__name__
