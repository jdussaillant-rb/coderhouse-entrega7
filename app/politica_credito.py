"""La regla de créditos del SLA (``data/05_sla_clientes.pdf``, págs. 1 a 3), en código.

Emitir una nota de crédito toca la facturación del cliente, así que el porcentaje no se
toma de lo que escribió un modelo. El detector copia de la consulta la caída y los días
del mes, este módulo calcula la disponibilidad y el crédito que corresponde, y la nota
se propone solo si coincide con el porcentaje de la respuesta.
``tests/test_politica_credito.py`` comprueba que el PDF siga diciendo lo mismo que
estas constantes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

Plan = Literal["Emprende", "Pyme", "Corporativo"]

# Pág. 2: disponibilidad mensual comprometida por plan.
COMPROMISO_PCT: dict[Plan, float] = {"Emprende": 99.5, "Pyme": 99.9, "Corporativo": 99.95}
# Pág. 3: desde qué disponibilidad (inclusive) corresponde cada crédito, de mayor a menor.
TRAMOS_CREDITO: tuple[tuple[float, float, str], ...] = (
    (99.0, 10.0, "desde 99,0 % hasta el compromiso del plan: 10 %"),
    (95.0, 25.0, "desde 95,0 % hasta menos de 99,0 %: 25 %"),
    (0.0, 50.0, "menos de 95,0 %: 50 %"),
)
# Pág. 3: "Los clientes del plan Emprende reciben como máximo un crédito del 10 %".
TOPE_PCT: dict[Plan, float] = {"Emprende": 10.0}
FUENTE = "05_sla_clientes.pdf, págs. 1 a 3"


@dataclass(frozen=True)
class Credito:
    porcentaje: float
    compromiso: float
    regla: str


def minutos_de_caida(horas: float | None, minutos: float | None) -> float:
    """Horas y minutos de caída, como los escribe la consulta, en minutos. ``ValueError`` si alguno es imposible."""
    for nombre, valor in (("horas", horas), ("minutos", minutos)):
        if valor is not None and (not math.isfinite(valor) or valor < 0):
            raise ValueError(f"{cifra(valor)} no son {nombre} de caída")
    return (horas or 0) * 60 + (minutos or 0)


def disponibilidad_mensual(minutos_caida: float, dias_del_mes: int) -> float:
    """Disponibilidad en % de un mes con esa caída no programada (pág. 1: minutos del mes calendario)."""
    if not 28 <= dias_del_mes <= 31:
        raise ValueError(f"{cifra(dias_del_mes)} no son los días de un mes")
    minutos_del_mes = dias_del_mes * 24 * 60
    if not math.isfinite(minutos_caida) or minutos_caida < 0:
        raise ValueError(f"{cifra(minutos_caida)} no son minutos de caída")
    if minutos_caida > minutos_del_mes:
        raise ValueError(f"{cifra(minutos_caida)} minutos de caída superan los {minutos_del_mes} del mes")
    return 100 * (1 - minutos_caida / minutos_del_mes)


def credito_segun_sla(disponibilidad: float, plan: Plan) -> Credito:
    """El crédito que fija el SLA para una disponibilidad mensual (en %) y un plan.

    La disponibilidad se redondea a 6 decimales para que 98,9999999 (error de coma
    flotante) no caiga en el tramo de abajo. ``ValueError`` si no es un porcentaje.
    """
    if not math.isfinite(disponibilidad) or not 0 <= disponibilidad <= 100:
        raise ValueError(f"{disponibilidad} no es una disponibilidad en %")
    valor = round(disponibilidad, 6)
    compromiso = COMPROMISO_PCT[plan]
    if valor >= compromiso:
        return Credito(0.0, compromiso, f"cumple el compromiso del plan {plan} ({cifra(compromiso)} %): sin crédito")
    porcentaje, regla = next((pct, texto) for desde, pct, texto in TRAMOS_CREDITO if valor >= desde)
    tope = TOPE_PCT.get(plan)
    if tope is not None and porcentaje > tope:
        porcentaje, regla = tope, f"{regla}, con el tope del plan {plan}: {cifra(tope)} %"
    return Credito(porcentaje, compromiso, regla)


def cifra(valor: float) -> str:
    """Un número para leer: coma decimal, hasta 6 decimales; los absurdos, acotados ("1e+300")."""
    try:
        valor = float(valor)
    except OverflowError:  # un entero de miles de cifras
        return "un número enorme"
    if not math.isfinite(valor) or abs(valor) >= 1e9:
        return f"{valor:.3g}"
    return f"{valor:.6f}".rstrip("0").rstrip(".").replace(".", ",")
