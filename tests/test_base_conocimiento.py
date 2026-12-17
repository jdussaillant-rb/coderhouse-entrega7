from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from app.base_conocimiento import DATA_DIR, BaseConocimiento, SinDocumentosError, cargar_fragmentos, huella
from tests.fakes import EmbeddingsPorPalabras


def test_fragmentos_con_ids_precisos() -> None:
    fragmentos = {f.id: f for f in cargar_fragmentos()}
    assert len(fragmentos) == 46  # 30 secciones Markdown + 4 páginas del PDF + 12 códigos de error
    seccion = fragmentos["01_arquitectura_plataforma.md#L53-61"]
    lineas = (DATA_DIR / "01_arquitectura_plataforma.md").read_text(encoding="utf-8").splitlines()
    assert seccion.texto == "\n".join(lineas[52:61])
    assert seccion.titulo.endswith("› 5. Límites y cuotas por plan")
    assert "Desde 95,0 % hasta menos de 99,0 % 25 %" in fragmentos["05_sla_clientes.pdf#p3"].texto
    assert "Rate limit excedido" in fragmentos["06_codigos_error_api.json#NMB-4291"].texto


def test_carpeta_sin_datos(tmp_path: Path) -> None:
    with pytest.raises(SinDocumentosError):
        cargar_fragmentos(tmp_path / "no-existe")


def test_huella_cambia_con_el_modelo() -> None:
    fragmentos = cargar_fragmentos()
    assert huella(fragmentos, "a") != huella(fragmentos, "b")
    assert huella(fragmentos, "a") == huella(fragmentos, "a")


async def test_indice_persistente_y_reindexado(tmp_path: Path) -> None:
    directorio = tmp_path / "vs"
    embeddings = EmbeddingsPorPalabras()
    BaseConocimiento.abrir(directorio, embeddings, "modelo-a")
    assert embeddings.llamadas == 1 and (directorio / "huella.txt").is_file()

    base = BaseConocimiento.abrir(directorio, embeddings, "modelo-a")  # misma huella: no reindexa
    assert embeddings.llamadas == 1
    resultados = await base.buscar("código de error de rate limit excedido", k=2)
    assert resultados[0].fragmento.id == "06_codigos_error_api.json#NMB-4291"
    assert 0 < resultados[1].relevancia <= resultados[0].relevancia <= 1

    BaseConocimiento.abrir(directorio, embeddings, "modelo-b")  # otro modelo: reindexa desde cero
    assert embeddings.llamadas == 2


async def test_reindexa_si_cambian_los_documentos(tmp_path: Path) -> None:
    datos = tmp_path / "data"
    shutil.copytree(DATA_DIR, datos)
    embeddings = EmbeddingsPorPalabras()
    BaseConocimiento.abrir(tmp_path / "vs", embeddings, "m", data_dir=datos)
    archivo = datos / "04_guia_onboarding.md"
    archivo.write_text(archivo.read_text(encoding="utf-8") + "\n## 9. Mascotas\nSe permiten perros los viernes.\n", encoding="utf-8")
    base = BaseConocimiento.abrir(tmp_path / "vs", embeddings, "m", data_dir=datos)
    assert embeddings.llamadas == 2
    assert (await base.buscar("perros viernes mascotas", k=1))[0].fragmento.titulo.endswith("9. Mascotas")
