from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from fakeredis import FakeAsyncRedis

from app.base_conocimiento import BaseConocimiento
from app.config import Settings
from app.jobs import AlmacenTrabajos
from tests.fakes import EmbeddingsPorPalabras


@pytest.fixture(scope="session")
def base(tmp_path_factory: pytest.TempPathFactory) -> BaseConocimiento:
    """Chroma real en un directorio temporal, con embeddings por palabras (sin red)."""
    return BaseConocimiento.abrir(tmp_path_factory.mktemp("vs") / "vectorstore", EmbeddingsPorPalabras(), "palabras")


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(vectorstore_dir=tmp_path / "vectorstore")


@pytest.fixture
async def almacen() -> AsyncIterator[AlmacenTrabajos]:
    """Almacén de trabajos sobre un Redis falso (fakeredis), vacío en cada test."""
    redis = FakeAsyncRedis(decode_responses=True)
    yield AlmacenTrabajos(redis, ttl_s=3600)
    await redis.flushall()
    await redis.aclose()
