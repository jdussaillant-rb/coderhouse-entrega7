"""Mensajes de una línea para los errores (sin traceback).

``describir_error`` es para quien opera el worker (log y arranque): trae el detalle.
``error_publico`` es lo que ve el cliente en ``GET /tasks/{id}``: solo categorías
conocidas, porque el texto de una excepción puede traer datos de la consulta,
rutas del contenedor o la dirección de Redis.
"""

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
    """Una línea con el tipo y el detalle, para el log del worker y los errores de arranque."""
    if isinstance(error, openai.APIError):
        return describir_error_de_api(error)
    detalle = " ".join(str(error).split())
    return f"{type(error).__name__}: {detalle}" if detalle else type(error).__name__


ERROR_INTERNO = "Error interno al procesar el trabajo: el detalle quedó en el log del worker."


def error_publico(error: BaseException) -> str:
    """El mensaje que se guarda en ``error`` al pasar a FAILED (lo lee cualquiera con el ``job_id``)."""
    if not isinstance(error, openai.APIError):
        return ERROR_INTERNO
    if isinstance(error, openai.AuthenticationError | openai.NotFoundError | openai.APIConnectionError | openai.RateLimitError):
        return describir_error_de_api(error)
    codigo = getattr(error, "status_code", None)
    return f"La API de OpenAI devolvió un error{f' (HTTP {codigo})' if codigo else ''}: reintenta más tarde."
