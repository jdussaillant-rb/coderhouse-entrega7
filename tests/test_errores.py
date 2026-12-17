from __future__ import annotations

import httpx2
import openai
import pytest

from app.errores import describir_error, describir_error_de_api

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
