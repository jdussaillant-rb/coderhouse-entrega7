from __future__ import annotations

import json

import pytest

from app.state import Aporte, LlamadaHerramienta
from app.validation import citas_en, esta_respaldado, interpretaciones, numeros_en, validar_respuesta, valores_respaldados


@pytest.mark.parametrize(
    ("token", "valores"),
    [
        ("99,95", {99.95}),
        ("10.000", {10000.0, 10.0}),
        ("1.234,5", {1234.5}),
        ("0.02", {0.02}),
        ("43200", {43200.0}),
        ("1,234.5", {1234.5}),
    ],
)
def test_interpretaciones(token: str, valores: set[float]) -> None:
    assert {v for v, _ in interpretaciones(token)} == valores


def test_numeros_fuera_de_citas_y_sin_los_pegados_a_letras() -> None:
    texto = "Crédito 10 % [05_sla_clientes.pdf#p3], SEV1 y NMB-4291; disponibilidad 99,70 %."
    assert numeros_en(texto) == ["10", "4291", "99,70"]
    assert citas_en(texto + " [05_sla_clientes.pdf#p3] [a.md#L1-2]") == ["05_sla_clientes.pdf#p3", "a.md#L1-2"]


def test_respaldo_con_redondeo_y_porcentajes() -> None:
    respaldo = valores_respaldados(['{"resultado": 99.699074}', '{"resultado": 0.003009}', "13.400 documentos"])
    assert esta_respaldado("99,70", respaldo)
    assert esta_respaldado("99,7", respaldo)
    assert esta_respaldado("0,30", respaldo)  # fracción 0.003009 informada como porcentaje
    assert esta_respaldado("13.400", respaldo)
    assert not esta_respaldado("99,8", respaldo)
    assert not esta_respaldado("15", respaldo)


def _aporte(agente: str, llamadas: list[LlamadaHerramienta], fuentes: list[str]) -> Aporte:
    return Aporte(agente=agente, numero=1, instruccion="", contenido="", llamadas=llamadas, fuentes=fuentes, completo=True)  # type: ignore[typeddict-item]


APORTES = [
    _aporte(
        "investigador",
        [LlamadaHerramienta(herramienta="buscar_documentos", argumentos={}, resultado='[{"id": "sla.pdf#p3", "texto": "Desde 99,0 %: 10 %"}]', error=False)],
        ["sla.pdf#p3"],
    ),
    _aporte(
        "analista",
        [
            LlamadaHerramienta(herramienta="calcular", argumentos={"expresion": "(43200 - 130) / 43200 * 100"}, resultado=json.dumps({"resultado": 99.699074}), error=False),
            LlamadaHerramienta(herramienta="calcular", argumentos={"expresion": "7 * 7"}, resultado="ERROR: x", error=True),
        ],
        [],
    ),
]
CONSULTA = "Un cliente tuvo 130 minutos de caída en 30 días."


def test_respuesta_valida() -> None:
    respuesta = "Disponibilidad 99,70 % sobre 43.200 minutos: crédito del 10 % [sla.pdf#p3]."
    assert validar_respuesta(respuesta, CONSULTA, APORTES) == []


def test_detecta_cita_inventada_y_cifra_sin_respaldo() -> None:
    problemas = validar_respuesta("Crédito del 25 % [sla.pdf#p9]; 49 minutos.", CONSULTA, APORTES)
    assert any("sla.pdf#p9" in p and "sla.pdf#p3" in p for p in problemas)
    assert any("25, 49" in p for p in problemas)  # 49 sale de una llamada que falló: no cuenta


def test_cifras_nuevas_necesitan_alguna_cita() -> None:
    assert any("sin citar" in p for p in validar_respuesta("El crédito es 10 %.", CONSULTA, APORTES))
    # Sin cifras nuevas (o solo las de la consulta) no hace falta citar.
    assert validar_respuesta("No encontré el dato para 130 minutos.", CONSULTA, APORTES) == []


def test_pseudocitas_no_son_citas() -> None:
    problemas = validar_respuesta("Crédito del 10 % [1] [Aporte 2] [cálculo] [sla.pdf#p3].", CONSULTA, APORTES)
    assert len(problemas) == 1 and "[1], [Aporte 2], [cálculo]" in problemas[0]
    # Los enlaces Markdown y las fórmulas \[...\] no son pseudocitas.
    assert validar_respuesta("Ver [el SLA](https://x) y \\[ 1 + 1 \\] [sla.pdf#p3].", CONSULTA, APORTES) == []


def test_cita_con_varios_ids() -> None:
    aportes = [_aporte("investigador", APORTES[0]["llamadas"], ["sla.pdf#p2", "sla.pdf#p3", "a.md#L1-2"])]
    assert citas_en("Dato [sla.pdf#p2, sla.pdf#p3; a.md#L1-2].") == ["sla.pdf#p2", "sla.pdf#p3", "a.md#L1-2"]
    assert validar_respuesta("Crédito 10 % [sla.pdf#p2, sla.pdf#p3].", CONSULTA, aportes) == []


def test_respuesta_vacia() -> None:
    assert validar_respuesta("  ", CONSULTA, APORTES) == ["La respuesta está vacía."]
