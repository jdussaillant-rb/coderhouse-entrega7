from __future__ import annotations

import json
from typing import Any

import pytest
from langchain_core.tools import BaseTool

from app.agents.analyst_agent import ErrorDeCalculo, crear_herramientas_analisis, evaluar_expresion, hallazgos_del_investigador
from app.agents.research_agent import crear_herramientas_investigacion, fuentes_consultadas
from app.base_conocimiento import BaseConocimiento
from app.state import Aporte, LlamadaHerramienta


def _por_nombre(herramientas: list[BaseTool]) -> dict[str, BaseTool]:
    return {h.name: h for h in herramientas}


@pytest.fixture
def investigacion(base: BaseConocimiento) -> dict[str, BaseTool]:
    return _por_nombre(crear_herramientas_investigacion(base, k=3))


@pytest.fixture
def analisis() -> dict[str, BaseTool]:
    return _por_nombre(crear_herramientas_analisis())


async def _correr(herramienta: BaseTool, **args: Any) -> Any:
    return json.loads(await herramienta.ainvoke(args))


# --- investigador ------------------------------------------------------------
async def test_buscar_documentos_devuelve_fragmentos_citables(investigacion: dict[str, BaseTool]) -> None:
    resultados = await _correr(investigacion["buscar_documentos"], consulta="documentos por mes rate limit webhooks por plan")
    assert len(resultados) == 3
    assert resultados[0]["id"] == "01_arquitectura_plataforma.md#L53-61"
    assert resultados[0]["texto"].startswith("## 5. Límites y cuotas por plan")
    assert set(resultados[0]) == {"id", "titulo", "relevancia", "texto"}


async def test_buscar_documentos_rechaza_consulta_vacia(investigacion: dict[str, BaseTool]) -> None:
    with pytest.raises(Exception, match="vacía"):
        await investigacion["buscar_documentos"].ainvoke({"consulta": "  "})


async def test_buscar_codigo_error(investigacion: dict[str, BaseTool]) -> None:
    ficha = await _correr(investigacion["buscar_codigo_error"], codigo=" nmb-4291 ")
    assert ficha["id"] == "06_codigos_error_api.json#NMB-4291" and "Rate limit" in ficha["texto"]
    for codigo, error in (("NMB-9999", "no existe"), ("4291", "formato")):
        with pytest.raises(Exception, match=error):
            await investigacion["buscar_codigo_error"].ainvoke({"codigo": codigo})


def test_fuentes_consultadas_sin_repetir_y_sin_errores() -> None:
    def llamada(resultado: Any, error: bool = False) -> LlamadaHerramienta:
        texto = resultado if isinstance(resultado, str) else json.dumps(resultado)
        return LlamadaHerramienta(herramienta="h", argumentos={}, resultado=texto, error=error)

    llamadas = [
        llamada([{"id": "a.md#L1-2"}, {"id": "b.pdf#p1"}]),
        llamada({"id": "a.md#L1-2"}),
        llamada([{"id": "c.json#X"}], error=True),
        llamada("ERROR: algo"),
    ]
    assert fuentes_consultadas(llamadas) == ["a.md#L1-2", "b.pdf#p1"]


# --- analista ----------------------------------------------------------------
@pytest.mark.parametrize(
    ("expresion", "esperado"),
    [
        ("(43200 - 130) / 43200 * 100", 99.69907407407408),
        ("2 * 60 + 10", 130.0),
        ("round(3400 * 0.02, 2)", 68.0),
        ("max(0, 13400 - 10000) * 0.02", 68.0),
        ("-2 ** 2 + 7 // 2 + 7 % 4", -4 + 3 + 3),
    ],
)
def test_evaluar_expresion(expresion: str, esperado: float) -> None:
    assert evaluar_expresion(expresion) == pytest.approx(esperado)


@pytest.mark.parametrize(
    ("expresion", "mensaje"),
    [
        ("99,5 * 2", "punto como separador decimal"),
        ("__import__('os').system('ls')", "No se permite"),
        ("x + 1", "No se permite"),
        ("(1).real", "No se permite"),
        ("1 / 0", "División por cero"),
        ("2 ** 1000", "Exponente demasiado grande"),
        ("1 +", "Expresión inválida"),
        ("round(1, ndigits=2)", "No se permite"),
        ("(2 ** 100) ** 100", "supera"),
        ("10 ** 100 * 10 ** 100 * 10 ** 100 * 10 ** 100", "supera"),
        # round con muchos dígitos negativos calcula 10 ** -ndigits: sin tope cuelga el proceso.
        ("round(7, -100000000)", "decimales"),
        ("-" * 1500 + "1", "anidada"),  # RecursionError al evaluar
        ("-" * 100_000 + "1", "anidada"),  # RecursionError o MemoryError ya al parsear
        ("(" * 1000 + "1" + ")" * 1000, "inválida"),  # el parser ya lo rechaza
        ("round(7, 2.5)", "decimales"),
        ("round(1, 2, 3)", "round"),
        ("-(10 ** 15 * 10)", "supera"),
        ("max(10 ** 15 * 10, 1)", "supera"),
    ],
)
def test_evaluar_expresion_rechaza(expresion: str, mensaje: str) -> None:
    with pytest.raises(ErrorDeCalculo, match=mensaje):
        evaluar_expresion(expresion)


async def test_calcular_redondea_el_resultado(analisis: dict[str, BaseTool]) -> None:
    assert (await _correr(analisis["calcular"], expresion="130 / 43200 * 100"))["resultado"] == 0.300926
    assert (await _correr(analisis["calcular"], expresion="3400 * 0.02"))["resultado"] == 68


TRAMOS = [
    {"etiqueta": "10 %", "desde": 99.0, "hasta": 99.9},
    {"etiqueta": "25 %", "desde": 95.0, "hasta": 99.0},
    {"etiqueta": "50 %", "hasta": 95.0},
]


@pytest.mark.parametrize(("valor", "tramo"), [(99.7, "10 %"), (99.0, "10 %"), (98.99, "25 %"), (95.0, "25 %"), (12.0, "50 %")])
async def test_ubicar_en_tramo(analisis: dict[str, BaseTool], valor: float, tramo: str) -> None:
    assert (await _correr(analisis["ubicar_en_tramo"], valor=valor, tramos=TRAMOS))["tramo"] == tramo


async def test_ubicar_en_tramo_hasta_inclusive(analisis: dict[str, BaseTool]) -> None:
    tramos = [{"etiqueta": "baja", "hasta": 10, "hasta_inclusive": True}, {"etiqueta": "alta", "desde": 10}]
    with pytest.raises(Exception, match="varios tramos"):
        await analisis["ubicar_en_tramo"].ainvoke({"valor": 10, "tramos": tramos})
    tramos[1]["desde"] = 10.001
    assert (await _correr(analisis["ubicar_en_tramo"], valor=10, tramos=tramos))["tramo"] == "baja"


async def test_ubicar_en_tramo_fuera_de_la_tabla(analisis: dict[str, BaseTool]) -> None:
    with pytest.raises(Exception, match="ningún tramo"):
        await analisis["ubicar_en_tramo"].ainvoke({"valor": 99.95, "tramos": TRAMOS})
    with pytest.raises(Exception, match="Falta la lista"):
        await analisis["ubicar_en_tramo"].ainvoke({"valor": 1, "tramos": []})


def test_hallazgos_del_investigador_filtra_por_agente() -> None:
    def aporte(agente: str, contenido: str) -> Aporte:
        return Aporte(agente=agente, numero=1, instruccion="i", contenido=contenido, llamadas=[], fuentes=["x.pdf#p1"], completo=True)  # type: ignore[typeddict-item]

    texto = hallazgos_del_investigador([aporte("investigador", "dato A"), aporte("analista", "cálculo B")])
    assert "dato A" in texto and "x.pdf#p1" in texto and "cálculo B" not in texto
    assert "todavía no aportó" in hallazgos_del_investigador([])


# --- contrato de las herramientas -------------------------------------------
def test_herramientas_documentadas(investigacion: dict[str, BaseTool], analisis: dict[str, BaseTool]) -> None:
    """El modelo solo ve el esquema: cada herramienta y cada argumento necesitan descripción."""
    for herramienta in [*investigacion.values(), *analisis.values()]:
        assert len(herramienta.description) > 40, herramienta.name
        for nombre, propiedad in herramienta.args.items():
            assert propiedad.get("description"), f"{herramienta.name}.{nombre}"
