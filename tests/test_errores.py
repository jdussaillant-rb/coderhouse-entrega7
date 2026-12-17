from __future__ import annotations

import httpx2
import openai
import pytest

from app.errores import ERROR_INTERNO, describir_error, describir_error_de_api, error_publico

_PETICION = httpx2.Request("POST", "https://api.openai.com/v1/chat/completions")


def _error(clase: type[openai.APIStatusError], codigo: int) -> openai.APIStatusError:
    return clase("x", response=httpx2.Response(codigo, request=_PETICION), body=None)


@pytest.mark.parametrize(
    ("error", "mensaje"),
    [
        (_error(openai.AuthenticationError, 401), "rechazó la API key"),
        (_error(openai.NotFoundError, 404), "no encontró el modelo"),
        (_error(openai.RateLimitError, 429), "límite de uso"),
        (openai.APIConnectionError(request=_PETICION), "conexión a internet"),
        (_error(openai.InternalServerError, 500), "Error de la API"),
    ],
)
def test_describir_error_de_api(error: openai.APIError, mensaje: str) -> None:
    assert mensaje in describir_error_de_api(error)
    assert mensaje in describir_error(error)


def test_describir_error_generico_en_una_linea() -> None:
    assert describir_error(ValueError("dato\n  inválido")) == "ValueError: dato inválido"
    assert describir_error(RuntimeError()) == "RuntimeError"


@pytest.mark.parametrize(
    ("error", "esperado"),
    [
        (_error(openai.AuthenticationError, 401), "OpenAI rechazó la API key: revisa OPENAI_API_KEY en .env."),
        (openai.APIConnectionError(request=_PETICION), "No se pudo conectar con OpenAI: revisa la conexión a internet."),
        (_error(openai.InternalServerError, 500), "La API de OpenAI devolvió un error (HTTP 500): reintenta más tarde."),
        (ValueError("consulta del cliente ACME en /app/vectorstore"), ERROR_INTERNO),
        (ConnectionError("Error 111 connecting to redis:6379"), ERROR_INTERNO),
    ],
)
def test_error_publico_no_filtra_el_detalle(error: BaseException, esperado: str) -> None:
    assert error_publico(error) == esperado
