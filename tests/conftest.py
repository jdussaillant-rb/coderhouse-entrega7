from __future__ import annotations

from pathlib import Path

import pytest

from app.base_conocimiento import BaseConocimiento
from app.config import Settings
from tests.fakes import EmbeddingsPorPalabras


@pytest.fixture(scope="session")
def base(tmp_path_factory: pytest.TempPathFactory) -> BaseConocimiento:
    """Chroma real en un directorio temporal, con embeddings por palabras (sin red)."""
    return BaseConocimiento.abrir(tmp_path_factory.mktemp("vs") / "vectorstore", EmbeddingsPorPalabras(), "palabras")


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(vectorstore_dir=tmp_path / "vectorstore")
