from __future__ import annotations

import math
from pathlib import Path

import pytest
from pypdf import PdfReader

from app.politica_credito import (
    COMPROMISO_PCT,
    TOPE_PCT,
    TRAMOS_CREDITO,
    Plan,
    cifra,
    credito_segun_sla,
    disponibilidad_mensual,
    minutos_de_caida,
)

SLA = Path(__file__).resolve().parent.parent / "data" / "05_sla_clientes.pdf"


@pytest.mark.parametrize(
    ("disponibilidad", "plan", "porcentaje"),
    [
        (99.699074, "Pyme", 10.0),  # 130 min en 30 días
        (99.9, "Pyme", 0.0),  # justo el compromiso: cumple
        (99.95, "Pyme", 0.0),
        (99.89, "Pyme", 10.0),
        (99.0, "Pyme", 10.0),
        (98.9999999, "Pyme", 10.0),  # 99,0 con error de coma flotante
        (98.99, "Pyme", 25.0),
        (95.0, "Pyme", 25.0),
        (94.99, "Pyme", 50.0),
        (0.0, "Pyme", 50.0),
        (99.2, "Emprende", 10.0),
        (99.5, "Emprende", 0.0),
        (97.0, "Emprende", 10.0),  # tope del plan
        (50.0, "Emprende", 10.0),
        (99.94, "Corporativo", 10.0),
        (99.95, "Corporativo", 0.0),
        (96.0, "Corporativo", 25.0),
    ],
)
def test_credito_segun_sla(disponibilidad: float, plan: Plan, porcentaje: float) -> None:
    assert credito_segun_sla(disponibilidad, plan).porcentaje == porcentaje


@pytest.mark.parametrize("valor", [-0.1, 100.01, 302.3, math.nan, math.inf])
def test_disponibilidad_que_no_es_un_porcentaje(valor: float) -> None:
    with pytest.raises(ValueError):
        credito_segun_sla(valor, "Pyme")


@pytest.mark.parametrize(
    ("minutos", "dias", "disponibilidad"),
    [(130, 30, 99.699074), (43, 30, 99.900463), (1296, 30, 97.0), (0, 31, 100.0), (43200, 30, 0.0)],
)
def test_disponibilidad_mensual(minutos: float, dias: int, disponibilidad: float) -> None:
    assert round(disponibilidad_mensual(minutos, dias), 6) == disponibilidad


@pytest.mark.parametrize(("minutos", "dias"), [(10, 27), (10, 32), (-1, 30), (math.nan, 30), (43201, 30)])
def test_datos_de_caida_imposibles(minutos: float, dias: int) -> None:
    with pytest.raises(ValueError):
        disponibilidad_mensual(minutos, dias)


def test_la_regla_dice_lo_mismo_que_el_pdf() -> None:
    """Si el SLA cambia, este test falla antes de que se emita una nota con la regla vieja.

    Los textos que se buscan en el PDF se arman desde las constantes, no se copian a mano.
    """
    paginas = PdfReader(SLA).pages
    p2, p3 = (" ".join(paginas[i].extract_text().split()) for i in (1, 2))

    for plan, compromiso in COMPROMISO_PCT.items():
        assert f"{plan} {cifra(compromiso)} %" in p2
    anterior: float | None = None
    for desde, porcentaje, texto in TRAMOS_CREDITO:
        # El texto de cada tramo dice sus límites y su crédito, y así aparece en la tabla del PDF.
        assert texto.endswith(f": {cifra(porcentaje)} %")
        limite = f"desde {cifra(desde)},0 %" if desde else f"menos de {cifra(anterior or 0)},0 %"
        assert texto.startswith(limite)
        fila = texto.replace(": ", " ")
        assert fila[0].upper() + fila[1:] in p3
        anterior = desde
    for plan, tope in TOPE_PCT.items():
        assert f"plan {plan} reciben como máximo un crédito del {cifra(tope)} %" in p3


def test_la_regla_dice_cuando_aplica_el_tope() -> None:
    credito = credito_segun_sla(97.0, "Emprende")
    assert credito.regla == "desde 95,0 % hasta menos de 99,0 %: 25 %, con el tope del plan Emprende: 10 %"
    assert "tope" not in credito_segun_sla(97.0, "Pyme").regla


@pytest.mark.parametrize(
    ("horas", "minutos", "esperado"),
    [(2, 10, 130), (None, 130, 130), (21, None, 1260), (0, 0, 0)],
)
def test_minutos_de_caida(horas: float | None, minutos: float | None, esperado: float) -> None:
    assert minutos_de_caida(horas, minutos) == esperado


@pytest.mark.parametrize(("horas", "minutos"), [(-1, 130), (2, -10), (math.nan, 0), (0, math.inf)])
def test_horas_o_minutos_imposibles(horas: float, minutos: float) -> None:
    with pytest.raises(ValueError):
        minutos_de_caida(horas, minutos)


def test_cifra_acota_los_numeros_absurdos() -> None:
    assert (cifra(99.699074), cifra(10.0), cifra(1e300), cifra(math.nan)) == ("99,699074", "10", "1e+300", "nan")
    assert (cifra(10**50), cifra(10**5000)) == ("1e+50", "un número enorme")
