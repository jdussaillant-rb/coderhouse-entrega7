from __future__ import annotations

from pathlib import Path

import pytest

from app import config
from app.config import ConfiguracionInvalidaError, FaltaVariableError, Settings, crear_embeddings, crear_llm

ENV_EXAMPLE = Path(__file__).resolve().parent.parent / ".env.example"


@pytest.fixture(autouse=True)
def entorno_limpio(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "load_dotenv", lambda: None)
    for variable in [*config.VARIABLES_DE_ENTORNO, "OPENAI_API_KEY"]:
        monkeypatch.delenv(variable, raising=False)


def test_defaults() -> None:
    settings = Settings.from_env()
    assert (settings.llm_model, settings.llm_temperature) == ("gpt-4o-mini", 0.0)
    assert settings.max_delegaciones == 5 and settings.vectorstore_dir == Path("vectorstore")


def test_variables_de_entorno_vacias_y_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ORQ_MAX_DELEGACIONES", "3")
    monkeypatch.setenv("LLM_MODEL", "  ")
    assert Settings.from_env().max_delegaciones == 3
    assert Settings.from_env().llm_model == "gpt-4o-mini"
    assert Settings.from_env(max_delegaciones=4).max_delegaciones == 4


def test_error_nombra_la_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ORQ_MAX_DELEGACIONES", "500")
    with pytest.raises(ConfiguracionInvalidaError, match="ORQ_MAX_DELEGACIONES"):
        Settings.from_env()


def test_crear_modelos_exige_api_key() -> None:
    for crear in (crear_llm, crear_embeddings):
        with pytest.raises(FaltaVariableError, match="OPENAI_API_KEY"):
            crear(Settings())


def test_crear_modelos_con_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert getattr(crear_llm(Settings()), "model_name") == "gpt-4o-mini"
    assert getattr(crear_embeddings(Settings()), "model") == "text-embedding-3-small"


def _variables_de_env_example() -> dict[str, str]:
    lineas = (linea.strip() for linea in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines())
    return dict(linea.split("=", 1) for linea in lineas if linea and not linea.startswith("#"))


def test_env_example_documenta_todas_las_variables() -> None:
    assert set(_variables_de_env_example()) == {*config.VARIABLES_DE_ENTORNO, "OPENAI_API_KEY"}


def test_env_example_funciona_tal_cual(monkeypatch: pytest.MonkeyPatch) -> None:
    """Copiar .env.example y completar solo la API key debe bastar: los vacíos usan defaults válidos."""
    for variable, valor in _variables_de_env_example().items():
        monkeypatch.setenv(variable, valor)
    assert Settings.from_env() == Settings()


def test_env_example_anuncia_los_defaults_reales() -> None:
    texto = ENV_EXAMPLE.read_text(encoding="utf-8")
    s = Settings()
    for campo in Settings.model_fields:
        valor = getattr(s, campo)
        anunciado = f"{int(valor)}" if isinstance(valor, float) and valor.is_integer() else str(valor)
        assert f"(default: {anunciado})" in texto, campo
