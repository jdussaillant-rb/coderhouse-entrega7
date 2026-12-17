"""Base vectorial (ChromaDB) con los documentos de Nimbus Cloud de las pre-entregas 3 y 4.

Cada fragmento tiene un ID citable que dice exactamente de dónde sale:

- Markdown: una sección ``##`` por fragmento -> ``01_arquitectura_plataforma.md#L53-61``.
- PDF: una página por fragmento -> ``05_sla_clientes.pdf#p3``.
- JSON: un código de error por fragmento -> ``06_codigos_error_api.json#NMB-4291``.

El índice se guarda en ``vectorstore/`` y solo se recalcula si cambian los
documentos o el modelo de embeddings (se compara una huella SHA-256).
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from pydantic import BaseModel, ConfigDict
from pypdf import PdfReader

logger = logging.getLogger("orquestador.base")

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
COLECCION = "nimbus-docs"
ARCHIVO_HUELLA = "huella.txt"


class SinDocumentosError(FileNotFoundError):
    """La carpeta de datos no existe o no tiene documentos."""


class Fragmento(BaseModel):
    """Trozo citable de un documento."""

    model_config = ConfigDict(frozen=True)

    id: str
    titulo: str
    texto: str


class Resultado(BaseModel):
    """Fragmento devuelto por una búsqueda, con su relevancia (similitud coseno, 0 a 1)."""

    model_config = ConfigDict(frozen=True)

    fragmento: Fragmento
    relevancia: float


# --------------------------------------------------------------------------- #
# Carga y fragmentación
# --------------------------------------------------------------------------- #
def _titulos(data_dir: Path) -> dict[str, str]:
    ruta = data_dir / "catalogo.json"
    if not ruta.is_file():
        raise SinDocumentosError(f"Falta {ruta}")
    return {e["archivo"]: e["titulo"] for e in json.loads(ruta.read_text(encoding="utf-8"))}


def _fragmentos_md(archivo: Path, titulo: str) -> list[Fragmento]:
    """Una sección ``## `` por fragmento, con su rango de líneas (desde 1)."""
    lineas = archivo.read_text(encoding="utf-8").splitlines()
    inicios = [i for i, linea in enumerate(lineas) if linea.startswith("## ")]
    fragmentos = []
    for n, inicio in enumerate(inicios):
        fin = inicios[n + 1] if n + 1 < len(inicios) else len(lineas)
        while fin > inicio + 1 and not lineas[fin - 1].strip():
            fin -= 1
        seccion = lineas[inicio].removeprefix("## ").strip()
        fragmentos.append(
            Fragmento(
                id=f"{archivo.name}#L{inicio + 1}-{fin}",
                titulo=f"{titulo} › {seccion}",
                texto="\n".join(lineas[inicio:fin]),
            )
        )
    return fragmentos


def _fragmentos_pdf(archivo: Path, titulo: str) -> list[Fragmento]:
    fragmentos = []
    for numero, pagina in enumerate(PdfReader(archivo).pages, start=1):
        texto = (pagina.extract_text() or "").strip()
        if texto:
            fragmentos.append(Fragmento(id=f"{archivo.name}#p{numero}", titulo=f"{titulo} › página {numero}", texto=texto))
    return fragmentos


def _fragmentos_json(archivo: Path, titulo: str) -> list[Fragmento]:
    datos = json.loads(archivo.read_text(encoding="utf-8"))
    return [
        Fragmento(
            id=f"{archivo.name}#{e['codigo']}",
            titulo=f"{titulo} › {e['codigo']}",
            texto=(
                f"Código {e['codigo']} (HTTP {e['http']}): {e['nombre']}\n"
                f"Descripción: {e['descripcion']}\nCausa: {e['causa']}\nSolución: {e['solucion']}"
            ),
        )
        for e in datos["errores"]
    ]


_CARGADORES = {".md": _fragmentos_md, ".pdf": _fragmentos_pdf, ".json": _fragmentos_json}


def cargar_fragmentos(data_dir: Path = DATA_DIR) -> list[Fragmento]:
    """Todos los fragmentos de ``data_dir`` en orden estable."""
    if not data_dir.is_dir():
        raise SinDocumentosError(f"No existe la carpeta de datos: {data_dir}")
    titulos = _titulos(data_dir)
    fragmentos: list[Fragmento] = []
    for archivo in sorted(data_dir.iterdir()):
        if archivo.name == "catalogo.json" or archivo.suffix.lower() not in _CARGADORES:
            continue
        fragmentos.extend(_CARGADORES[archivo.suffix.lower()](archivo, titulos.get(archivo.name, archivo.stem)))
    if not fragmentos:
        raise SinDocumentosError(f"No hay documentos con texto en {data_dir}")
    return fragmentos


# --------------------------------------------------------------------------- #
# Índice vectorial
# --------------------------------------------------------------------------- #
def huella(fragmentos: Sequence[Fragmento], modelo_embeddings: str) -> str:
    """SHA-256 del contenido y del modelo: si cambia cualquiera, hay que reindexar."""
    h = hashlib.sha256(modelo_embeddings.encode())
    for f in fragmentos:
        h.update(f.model_dump_json().encode())
    return h.hexdigest()


class BaseConocimiento:
    """Búsqueda semántica sobre los fragmentos, persistida en ChromaDB."""

    def __init__(self, store: Chroma, fragmentos: Sequence[Fragmento]) -> None:
        self._store = store
        self._por_id = {f.id: f for f in fragmentos}

    @property
    def fragmentos(self) -> list[Fragmento]:
        return list(self._por_id.values())

    @classmethod
    def abrir(
        cls,
        directorio: Path,
        embeddings: Embeddings,
        modelo_embeddings: str,
        data_dir: Path = DATA_DIR,
    ) -> BaseConocimiento:
        """Abre el índice de ``directorio`` y lo (re)construye si falta o quedó desactualizado."""
        fragmentos = cargar_fragmentos(data_dir)
        esperada = huella(fragmentos, modelo_embeddings)
        archivo_huella = directorio / ARCHIVO_HUELLA
        actual = archivo_huella.read_text(encoding="utf-8").strip() if archivo_huella.is_file() else None
        store = Chroma(
            collection_name=COLECCION,
            embedding_function=embeddings,
            persist_directory=str(directorio),
            collection_metadata={"hnsw:space": "cosine"},
            client_settings=ChromaSettings(anonymized_telemetry=False, is_persistent=True),
        )
        if actual != esperada:
            logger.info("Indexando %d fragmentos en %s", len(fragmentos), directorio)
            store.reset_collection()  # borra lo indexado antes (otros documentos u otro modelo)
            store.add_documents(
                [Document(page_content=f.texto, metadata={"id": f.id, "titulo": f.titulo}) for f in fragmentos],
                ids=[f.id for f in fragmentos],
            )
            archivo_huella.write_text(esperada, encoding="utf-8")
        return cls(store, fragmentos)

    async def buscar(self, consulta: str, k: int) -> list[Resultado]:
        """Los ``k`` fragmentos más parecidos a ``consulta``, del más al menos relevante."""
        pares = await self._store.asimilarity_search_with_score(consulta, k=k)
        # Con el espacio coseno, Chroma devuelve la distancia (1 - similitud).
        return [
            Resultado(fragmento=self._por_id[str(doc.metadata["id"])], relevancia=round(1 - distancia, 3))
            for doc, distancia in pares
        ]
