"""Nodo de validación: revisa la respuesta final contra lo que realmente aportaron los especialistas.

Son chequeos deterministas (sin LLM), complementarios a la rúbrica del supervisor:

1. La respuesta no está vacía.
2. Cada cita ``[archivo#ubicación]`` es un fragmento que el investigador recuperó en esta ejecución,
   no hay corchetes que no sean citas (``[2]``, ``[Aporte 2]``, ``[cálculo]``), y si la respuesta da
   cifras que no estaban en la consulta, cita al menos una fuente.
3. Cada número de la respuesta está respaldado: aparece en la consulta, en un fragmento recuperado o en
   la entrada o la salida de una herramienta del analista (con la tolerancia del redondeo que usa la
   respuesta y admitiendo la conversión fracción/porcentaje). Un número que nadie produjo es un dato
   inventado o un cálculo hecho "de cabeza" en la síntesis.

Si algo falla y quedan intentos, el flujo vuelve al sintetizador con la lista de problemas: son
problemas de redacción (citas, cifras propias de la síntesis). La calidad de los aportes de los
especialistas la revisa antes el supervisor con su rúbrica. Si no quedan intentos, la respuesta
se entrega con un aviso de lo que no pasó la validación.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import Any, Literal

from langchain_core.messages import AIMessage

from app.state import Aporte, EstadoOrquestador, Validacion

_ID = r"[^\[\]\s,;]+#[^\[\]\s,;]+"
# Una cita puede traer varios IDs: [a.pdf#p2] o [a.pdf#p2, a.pdf#p3].
PATRON_CITA = re.compile(rf"\[({_ID}(?:\s*[,;]\s*{_ID})*)\]")
# Corchetes que no son citas ni enlaces Markdown ni fórmulas \[...\]: [2], [Aporte 2], [cálculo].
PATRON_PSEUDOCITA = re.compile(r"(?<!\\)\[([^\[\]#\n]{1,60})\](?!\()")
PATRON_NUMERO = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)*")


def citas_en(texto: str) -> list[str]:
    """IDs citados entre corchetes, sin repetir y en orden de aparición."""
    ids = (i.strip() for grupo in PATRON_CITA.findall(texto) for i in re.split(r"[,;]", grupo))
    return list(dict.fromkeys(ids))


def interpretaciones(token: str) -> list[tuple[float, int]]:
    """Valores posibles de un número escrito en español o en inglés, con sus decimales.

    "99,95" -> 99.95; "10.000" -> 10000 o 10.0; "1.234,5" -> 1234.5; "0.02" -> 0.02.
    """
    opciones: list[tuple[float, int]] = []

    def agregar(entero: str, decimal: str) -> None:
        try:
            valor = float(f"{entero}.{decimal}" if decimal else entero)
        except ValueError:
            return
        opciones.append((valor, len(decimal)))

    for sep_miles, sep_decimal in ((".", ","), (",", ".")):
        partes = token.split(sep_decimal)
        if len(partes) > 2:
            continue
        entero = partes[0]
        grupos = entero.split(sep_miles)
        if len(grupos) > 1 and not (1 <= len(grupos[0]) <= 3 and all(len(g) == 3 for g in grupos[1:])):
            continue
        agregar(entero.replace(sep_miles, ""), partes[1] if len(partes) == 2 else "")
    return list(dict.fromkeys(opciones))


def numeros_en(texto: str) -> list[str]:
    """Números escritos en ``texto``, fuera de las citas y de las pseudocitas tipo ``[2]``."""
    return PATRON_NUMERO.findall(PATRON_PSEUDOCITA.sub(" ", PATRON_CITA.sub(" ", texto)))


def valores_respaldados(textos: Iterable[str]) -> set[float]:
    """Todos los valores que aparecen en ``textos``, más sus versiones x100 y /100 (fracción <-> porcentaje)."""
    valores: set[float] = set()
    for texto in textos:
        for token in numeros_en(texto):
            for valor, _ in interpretaciones(token):
                valores.update({valor, valor * 100, valor / 100})
    return valores


def esta_respaldado(token: str, respaldo: set[float]) -> bool:
    for valor, decimales in interpretaciones(token):
        tolerancia = 0.5 * 10**-decimales + 1e-9
        if any(abs(valor - r) <= tolerancia for r in respaldo):
            return True
    return False


def textos_de_respaldo(consulta: str, aportes: list[Aporte]) -> list[str]:
    """La consulta, lo que devolvieron las herramientas y los argumentos con que el analista las llamó."""
    textos = [consulta]
    for aporte in aportes:
        for llamada in aporte["llamadas"]:
            if llamada["error"]:
                continue
            textos.append(llamada["resultado"])
            if aporte["agente"] == "analista":
                textos.append(json.dumps(llamada["argumentos"]))
    return textos


def validar_respuesta(respuesta: str, consulta: str, aportes: list[Aporte]) -> list[str]:
    """Lista de problemas de la respuesta; vacía si pasa todos los chequeos."""
    if not respuesta.strip():
        return ["La respuesta está vacía."]
    problemas = []
    fuentes = {f for a in aportes for f in a["fuentes"]}
    citas = citas_en(respuesta)
    inventadas = [c for c in citas if c not in fuentes]
    if inventadas:
        problemas.append(
            f"Cita fuentes que el investigador no recuperó: {', '.join(inventadas)}. "
            f"Fuentes disponibles: {', '.join(sorted(fuentes)) or 'ninguna'}."
        )
    respaldo_consulta = valores_respaldados([consulta])
    cifras_nuevas = [n for n in numeros_en(respuesta) if not esta_respaldado(n, respaldo_consulta)]
    pseudocitas = list(dict.fromkeys(f"[{p}]" for p in PATRON_PSEUDOCITA.findall(respuesta)))
    if pseudocitas:
        problemas.append(
            f"Usa corchetes que no son IDs de documentos: {', '.join(pseudocitas)}. Los corchetes son solo para "
            "citas como [archivo#ubicación]; los cálculos no llevan cita."
        )
    if fuentes and cifras_nuevas and not citas:
        problemas.append("Da cifras sin citar ninguna fuente, aunque el investigador trajo datos de documentos.")
    respaldo = valores_respaldados(textos_de_respaldo(consulta, aportes))
    sin_respaldo = list(dict.fromkeys(n for n in numeros_en(respuesta) if not esta_respaldado(n, respaldo)))
    if sin_respaldo:
        problemas.append(
            f"Estas cifras no salen de la consulta, de los documentos ni de las herramientas del analista: "
            f"{', '.join(sin_respaldo)}. Usa solo cifras de los aportes o pide al analista que las calcule."
        )
    return problemas


def crear_nodo_validacion(max_intentos: int) -> Any:
    async def validacion(state: EstadoOrquestador) -> dict[str, Any]:
        intento = len(state.get("validaciones", [])) + 1
        respuesta = state.get("respuesta_final", "")
        problemas = validar_respuesta(respuesta, state["consulta"], state.get("aportes", []))
        cambios: dict[str, Any] = {
            "validaciones": [Validacion(intento=intento, aprobada=not problemas, problemas=problemas, respuesta=respuesta)]
        }
        if not problemas:
            cambios |= {"tarea_completada": True, "messages": [AIMessage(respuesta, name="orquestador")]}
        elif intento >= max_intentos:
            # Sin más intentos: se entrega igual, pero el usuario ve qué no se pudo validar.
            aviso = "\n\n⚠ Validación automática no superada:\n" + "\n".join(f"- {p}" for p in problemas)
            cambios |= {
                "tarea_completada": True,
                "respuesta_final": respuesta + aviso,
                "messages": [AIMessage(respuesta + aviso, name="orquestador")],
            }
        return cambios

    return validacion


def enrutar_desde_validacion(state: EstadoOrquestador) -> Literal["sintetizador", "__end__"]:
    """Arista condicional: termina si la respuesta quedó cerrada; si no, se vuelve a redactar."""
    return "__end__" if state.get("tarea_completada") else "sintetizador"  # "__end__" es END
