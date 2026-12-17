"""Dónde se va el tiempo y los tokens: latencia y tokens por nodo del grafo, leídos de Phoenix.

Uso::

    python scripts/por_nodo.py carga-1 carga-2 carga-3

Toma los spans hijos directos de cada traza (uno por paso del grafo: supervisor,
investigador, ...) y suma su latencia y sus tokens acumulados (los de las llamadas
al modelo que hizo ese paso). Los porcentajes de tokens son sobre el total de las trazas.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import defaultdict
from typing import Any

import httpx

NODOS = {"supervisor", "investigador", "analista", "sintetizador", "validacion", "detectar_accion", "aprobacion_humana", "ejecutar_accion"}

CONSULTA_SPANS = """
query Spans($id: ID!, $after: String) {
  node(id: $id) {
    ... on Project {
      spans(first: 500, after: $after) {
        pageInfo { hasNextPage endCursor }
        edges { node { name spanId parentId latencyMs cumulativeTokenCountTotal } }
      }
    }
  }
}
"""


def spans_del_proyecto(cliente: httpx.Client, id_proyecto: str) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    cursor: str | None = None
    while True:
        datos = cliente.post("/graphql", json={"query": CONSULTA_SPANS, "variables": {"id": id_proyecto, "after": cursor}})
        pagina = datos.raise_for_status().json()["data"]["node"]["spans"]
        spans.extend(e["node"] for e in pagina["edges"])
        if not pagina["pageInfo"]["hasNextPage"]:
            return spans
        cursor = pagina["pageInfo"]["endCursor"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Latencia y tokens por nodo del grafo.")
    parser.add_argument("proyectos", nargs="+", help="Proyectos de Phoenix a sumar.")
    parser.add_argument("--phoenix", default="http://localhost:6006", help="URL de Phoenix.")
    args = parser.parse_args()

    latencias: dict[str, list[float]] = defaultdict(list)
    tokens: dict[str, float] = defaultdict(float)
    tokens_totales = 0.0
    trazas = 0
    with httpx.Client(base_url=args.phoenix, timeout=30) as cliente:
        consulta = {"query": "{ projects { edges { node { id name } } } }"}
        proyectos = {e["node"]["name"]: e["node"]["id"] for e in cliente.post("/graphql", json=consulta).json()["data"]["projects"]["edges"]}
        for nombre in args.proyectos:
            if nombre not in proyectos:
                print(f"Phoenix no tiene el proyecto {nombre!r}.", file=sys.stderr)
                return 1
            spans = spans_del_proyecto(cliente, proyectos[nombre])
            raices = {s["spanId"] for s in spans if s["parentId"] is None}
            trazas += len(raices)
            for s in spans:
                if s["parentId"] is None:
                    tokens_totales += s["cumulativeTokenCountTotal"] or 0
                elif s["name"] in NODOS and s["parentId"] in raices:
                    latencias[s["name"]].append(s["latencyMs"] / 1000)
                    tokens[s["name"]] += s["cumulativeTokenCountTotal"] or 0

    tiempo_total = sum(sum(v) for v in latencias.values())
    print(f"{trazas} trazas de {', '.join(args.proyectos)}\n")
    print(f"{'nodo':<18}{'pasos':>6}{'s medio':>9}{'% tiempo':>10}{'tokens':>9}{'% tokens':>10}")
    for nodo, valores in sorted(latencias.items(), key=lambda par: -sum(par[1])):
        pct_tiempo = 100 * sum(valores) / tiempo_total if tiempo_total else 0
        pct_tokens = 100 * tokens[nodo] / tokens_totales if tokens_totales else 0
        print(f"{nodo:<18}{len(valores):>6}{statistics.mean(valores):>9.2f}{pct_tiempo:>9.0f}%{tokens[nodo]:>9.0f}{pct_tokens:>9.0f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
