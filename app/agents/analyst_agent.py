"""Agente de análisis: procesa los datos que trajo el investigador con herramientas de cálculo.

Herramientas (solo cómputo, no consulta documentos):

- ``calcular``: evalúa una expresión aritmética de forma segura (sin ``eval``).
- ``ubicar_en_tramo``: dice en qué tramo de una tabla cae un valor.

Recibe la instrucción del supervisor, los hallazgos del investigador y, si se
le pide refinar, su propio aporte anterior; no ve la conversación completa ni
las decisiones del supervisor.
"""

from __future__ import annotations

import ast
import json
import math
import operator
from collections.abc import Callable
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool, ToolException, tool
from pydantic import BaseModel, Field

from app.agents.especialista import con_aporte_anterior, crear_agente_react, ejecutar_especialista
from app.state import Aporte, EstadoOrquestador

PROMPT_ANALISTA = """Eres el analista de un equipo de análisis. Procesas datos que ya encontró el investigador:
cálculos, conversiones de unidades, comparaciones y reglas por tramos.

Reglas:
- Usa SOLO los datos de la instrucción y de los hallazgos del investigador. Si falta un dato para el cálculo,
  no lo supongas: di exactamente cuál falta.
- Cada cifra que informes debe salir de una herramienta: haz una llamada por cada resultado intermedio que vayas a
  mencionar (conversiones de horas a minutos, minutos del mes, porcentajes, montos). Nunca calcules de cabeza.
- Antes de calcular, escribe la fórmula en palabras usando la definición del documento, y después revisa que el
  resultado sea coherente con los datos (orden de magnitud, porcentajes entre 0 y 100).
- Para decidir en qué tramo cae un valor usa ubicar_en_tramo, copiando los límites de la tabla del documento.
  Verifica que el valor sea la misma magnitud que la tabla (por ejemplo, disponibilidad y no indisponibilidad).
- Aplica las condiciones y excepciones que informó el investigador (topes, exclusiones, descuentos).
- Un porcentaje de una tabla se aplica sobre la base que indica el documento (por ejemplo, "sobre la factura
  mensual"). Si esa base no está en los datos, informa el porcentaje y di que falta la base: no la reemplaces por otra.
- Responde en español, en viñetas breves: cada resultado con la operación que lo produjo y, si viene de un
  documento, el ID de la fuente entre corchetes tal como lo dio el investigador."""

_OPERADORES_BINARIOS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_OPERADORES_UNARIOS: dict[type[ast.unaryop], Callable[[Any], Any]] = {ast.UAdd: operator.pos, ast.USub: operator.neg}


class ErrorDeCalculo(ToolException):
    """La expresión no es aritmética válida o no se puede evaluar."""


LIMITE_MAGNITUD = 1e15
MAX_DECIMALES = 15


def _round(*args: Any) -> Any:
    """``round`` con tope: con muchos decimales negativos Python calcula ``10 ** -ndigits`` y se cuelga."""
    if not 1 <= len(args) <= 2:
        raise ErrorDeCalculo("round admite un número y, opcional, la cantidad de decimales.")
    if len(args) == 2 and (not isinstance(args[1], int) or abs(args[1]) > MAX_DECIMALES):
        raise ErrorDeCalculo(f"Los decimales de round deben ser un entero entre -{MAX_DECIMALES} y {MAX_DECIMALES}.")
    return round(*args)


_FUNCIONES: dict[str, Callable[..., Any]] = {"round": _round, "min": min, "max": max, "abs": abs}


def _acotar(valor: Any) -> Any:
    """Corta los resultados intermedios absurdos ((2**100)**100) antes de que crezcan sin control."""
    if isinstance(valor, int | float) and abs(valor) > LIMITE_MAGNITUD:
        raise ErrorDeCalculo(f"Un resultado intermedio supera {LIMITE_MAGNITUD:.0e}: revisa la expresión.")
    return valor


def evaluar_expresion(expresion: str) -> float:
    """Evalúa ``expresion`` recorriendo su AST: solo números, + - * / // % **, paréntesis y round/min/max/abs."""
    try:
        arbol = ast.parse(expresion.strip(), mode="eval")
    except SyntaxError as exc:
        raise ErrorDeCalculo(f"Expresión inválida: {expresion!r}.") from exc
    except (RecursionError, MemoryError) as exc:  # anidamiento absurdo: un error de la herramienta, no del worker
        raise ErrorDeCalculo("Expresión demasiado anidada.") from exc

    def evaluar(nodo: ast.AST) -> Any:
        if isinstance(nodo, ast.Expression):
            return evaluar(nodo.body)
        if isinstance(nodo, ast.Constant) and type(nodo.value) in (int, float):
            return nodo.value
        if isinstance(nodo, ast.BinOp) and type(nodo.op) in _OPERADORES_BINARIOS:
            izquierda, derecha = evaluar(nodo.left), evaluar(nodo.right)
            if isinstance(nodo.op, ast.Pow) and abs(derecha) > 100:
                raise ErrorDeCalculo("Exponente demasiado grande (máximo 100).")
            return _acotar(_OPERADORES_BINARIOS[type(nodo.op)](izquierda, derecha))
        if isinstance(nodo, ast.UnaryOp) and type(nodo.op) in _OPERADORES_UNARIOS:
            return _acotar(_OPERADORES_UNARIOS[type(nodo.op)](evaluar(nodo.operand)))
        if (
            isinstance(nodo, ast.Call)
            and isinstance(nodo.func, ast.Name)
            and nodo.func.id in _FUNCIONES
            and not nodo.keywords
        ):
            argumentos = [_acotar(evaluar(a)) for a in nodo.args]
            return _acotar(_FUNCIONES[nodo.func.id](*argumentos))
        if isinstance(nodo, ast.Tuple):
            raise ErrorDeCalculo("Usa punto como separador decimal (99.5, no 99,5) y sin separador de miles.")
        raise ErrorDeCalculo(
            f"No se permite '{ast.unparse(nodo)}': solo números, + - * / // % **, paréntesis y round/min/max/abs."
        )

    try:
        resultado = evaluar(arbol)
        if not isinstance(resultado, int | float) or not math.isfinite(resultado):
            raise ErrorDeCalculo(f"El resultado de {expresion!r} no es un número finito.")
        return float(resultado)
    except ZeroDivisionError as exc:
        raise ErrorDeCalculo("División por cero.") from exc
    except (TypeError, ValueError, OverflowError) as exc:
        raise ErrorDeCalculo(f"No se pudo evaluar {expresion!r}: {exc}.") from exc
    except RecursionError as exc:
        raise ErrorDeCalculo("Expresión demasiado anidada.") from exc


def _redondear(valor: float) -> float | int:
    """Resultado legible: enteros sin decimales y el resto con hasta 6 decimales."""
    redondeado = round(valor, 6)
    return int(redondeado) if redondeado.is_integer() else redondeado


class Tramo(BaseModel):
    """Un tramo de una tabla: [desde, hasta) salvo que se indique lo contrario."""

    etiqueta: str = Field(description="Qué corresponde en este tramo, por ejemplo 'crédito 10 %'.")
    desde: float | None = Field(default=None, description="Límite inferior, inclusive. Vacío = sin límite.")
    hasta: float | None = Field(default=None, description="Límite superior, exclusive. Vacío = sin límite.")
    hasta_inclusive: bool = Field(default=False, description="True si el valor 'hasta' pertenece al tramo.")

    def contiene(self, valor: float) -> bool:
        sobre_minimo = self.desde is None or valor >= self.desde
        if self.hasta is None:
            bajo_maximo = True
        else:
            bajo_maximo = valor <= self.hasta if self.hasta_inclusive else valor < self.hasta
        return sobre_minimo and bajo_maximo


def crear_herramientas_analisis() -> list[BaseTool]:
    """Herramientas del analista. No dependen de ningún dato externo."""

    @tool(parse_docstring=True)
    def calcular(expresion: str) -> str:
        """Evalúa una expresión aritmética y devuelve el resultado exacto.

        Admite números con punto decimal, + - * / // % **, paréntesis y round/min/max/abs.
        Ejemplo: "(1 - 130 / 43200) * 100".

        Args:
            expresion: La operación a evaluar, sin unidades ni separadores de miles.
        """
        return json.dumps({"expresion": expresion, "resultado": _redondear(evaluar_expresion(expresion))})

    @tool(parse_docstring=True)
    def ubicar_en_tramo(valor: float, tramos: list[Tramo]) -> str:
        """Indica en qué tramo de una tabla cae un valor (por ejemplo, el crédito según la disponibilidad).

        Copia los límites tal como los da el documento: "desde" es inclusive y "hasta" exclusive,
        salvo que marques hasta_inclusive.

        Args:
            valor: El valor a ubicar, por ejemplo 99.7.
            tramos: Los tramos de la tabla, cada uno con su etiqueta y sus límites.
        """
        if not tramos:
            raise ToolException("Falta la lista de tramos.")
        coincidencias = [t.etiqueta for t in tramos if t.contiene(valor)]
        if not coincidencias:
            raise ToolException(f"{valor} no cae en ningún tramo: revisa los límites (desde inclusive, hasta exclusive).")
        if len(coincidencias) > 1:
            raise ToolException(f"{valor} cae en varios tramos ({', '.join(coincidencias)}): los límites se solapan.")
        return json.dumps({"valor": valor, "tramo": coincidencias[0]}, ensure_ascii=False)

    return [calcular, ubicar_en_tramo]


def hallazgos_del_investigador(aportes: list[Aporte]) -> str:
    """Lo único que el analista recibe de los demás: las respuestas del investigador, con sus fuentes."""
    textos = [
        f"- Aporte {a['numero']} (fuentes consultadas: {', '.join(a['fuentes']) or 'ninguna'}):\n{a['contenido']}"
        for a in aportes
        if a["agente"] == "investigador"
    ]
    return "\n".join(textos) if textos else "(El investigador todavía no aportó datos.)"


def crear_nodo_analista(llm: BaseChatModel, max_pasos: int) -> Any:
    """Nodo del grafo: corre el agente con la instrucción y los hallazgos, y agrega su aporte."""
    agente = crear_agente_react(llm, crear_herramientas_analisis(), PROMPT_ANALISTA, "analista")

    async def analista(state: EstadoOrquestador) -> dict[str, Any]:
        instruccion = state["instruccion_actual"]
        aportes = state.get("aportes", [])
        entrada = f"Tarea: {instruccion}\n\nHallazgos del investigador:\n{hallazgos_del_investigador(aportes)}"
        entrada = con_aporte_anterior(entrada, aportes, "analista")
        aporte = await ejecutar_especialista(
            agente, "analista", numero=len(aportes) + 1, instruccion=instruccion, entrada=entrada, max_pasos=max_pasos
        )
        return {"aportes": [aporte]}

    return analista
