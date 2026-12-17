"""Prueba de carga: 5 peticiones concurrentes contra la API y lectura de costo y latencia en Phoenix.

Uso (con ``docker compose up`` andando)::

    python scripts/carga.py                         # API en localhost:8000, Phoenix en localhost:6006
    python scripts/carga.py --url http://localhost:8080 --proyecto carga-1

1. Lanza las consultas a la vez (``asyncio.gather``) y mide cuánto tarda en responder cada POST.
2. Hace polling de cada trabajo hasta un estado terminal. Con ``--aprobar`` aprueba las acciones críticas.
3. Imprime estado, duración (``creado`` → ``terminado``, según la API) y p50/p95 locales.
4. Consulta la API GraphQL de Phoenix: costo y tokens de cada sesión (una por trabajo) y el
   p95 de latencia de las trazas de la corrida. Son números que calcula Phoenix; la UI los
   redondea a "<$0.01" cuando son menores a un centavo, por eso se imprimen acá.
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import sys
import time
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

CONSULTAS = [
    "Un cliente del plan Pyme tuvo 2 h 10 min de caída no programada en noviembre (30 días). "
    "¿Qué disponibilidad tuvo y qué crédito le corresponde según el SLA?",
    "Un cliente del plan Pyme emitió 13.400 documentos este mes. ¿Cuántos documentos exceden su cuota y cuánto "
    "se le cobra por el excedente?",
    "Un cliente Pyme envía 1.500 solicitudes por minuto a la API, repartidas de forma pareja. ¿Supera su rate limit? "
    "Si lo supera, ¿qué código de error de Nimbus recibe y qué debe hacer?",
    "Un cliente Pyme abrió un caso SEV2 el viernes a las 16:00. ¿Hasta qué día y hora tiene Nimbus para darle la "
    "primera respuesta según el SLA?",
    "¿Cuántos días pasan los PDF en la clase de almacenamiento estándar de S3 antes de moverse a Glacier, y qué "
    "porcentaje del plazo total de conservación (en días, años de 365) representa ese período?",
]
TERMINALES = {"COMPLETED", "FAILED"}

CONSULTA_PHOENIX = """
query Corrida($id: ID!, $rango: TimeRange!) {
  node(id: $id) {
    ... on Project {
      p50: latencyMsQuantile(probability: 0.5, timeRange: $rango)
      p95: latencyMsQuantile(probability: 0.95, timeRange: $rango)
      traceCount(timeRange: $rango)
      costSummary(timeRange: $rango) { total { cost tokens } }
      sessions(first: 100, timeRange: $rango) {
        edges { node { sessionId numTraces costSummary { prompt { cost tokens } completion { cost tokens } total { cost tokens } } } }
      }
    }
  }
}
"""


def percentil(valores: list[float], p: int) -> float:
    """Percentil con interpolación lineal (como numpy por defecto)."""
    if len(valores) == 1:
        return valores[0]
    return statistics.quantiles(valores, n=100, method="inclusive")[p - 1]


async def seguir(cliente: httpx.AsyncClient, job_id: str, aprobar: bool, token: str, limite_s: float) -> dict[str, Any]:
    inicio = time.perf_counter()
    while True:
        trabajo: dict[str, Any] = (await cliente.get(f"/tasks/{job_id}")).raise_for_status().json()
        if trabajo["estado"] in TERMINALES:
            return trabajo
        if trabajo["estado"] == "WAITING_APPROVAL":
            if not aprobar:
                return trabajo
            decision = {"aprobado": True, "revisor": "scripts/carga.py", "comentario": "aprobación automática de la prueba"}
            await cliente.post(f"/tasks/{job_id}/approve", json=decision, headers={"X-Revisor-Token": token})
        if time.perf_counter() - inicio > limite_s:
            return trabajo
        await asyncio.sleep(1)


def segundos(trabajo: dict[str, Any]) -> float | None:
    if not trabajo.get("terminado"):
        return None
    return (datetime.fromisoformat(trabajo["terminado"]) - datetime.fromisoformat(trabajo["creado"])).total_seconds()


async def leer_phoenix(url: str, proyecto: str, desde: datetime, hasta: datetime, jobs: set[str]) -> dict[str, Any] | None:
    """Espera a que Phoenix tenga todas las trazas y devuelve las métricas.

    El worker exporta los spans en lotes (cada ~5 s), así que se lee hasta que haya una sesión
    por trabajo y dos lecturas seguidas den lo mismo; si no, el último lote queda afuera.
    """
    async with httpx.AsyncClient(base_url=url, timeout=20) as cliente:
        proyectos = (await cliente.post("/graphql", json={"query": "{ projects { edges { node { id name } } } }"})).json()
        ids = [e["node"]["id"] for e in proyectos["data"]["projects"]["edges"] if e["node"]["name"] == proyecto]
        if not ids:
            return None
        rango = {"start": desde.isoformat(), "end": hasta.isoformat()}
        anterior: dict[str, Any] | None = None
        for _ in range(30):
            await asyncio.sleep(3)
            respuesta = await cliente.post("/graphql", json={"query": CONSULTA_PHOENIX, "variables": {"id": ids[0], "rango": rango}})
            datos: dict[str, Any] = respuesta.json()["data"]["node"]
            vistos = {e["node"]["sessionId"] for e in datos["sessions"]["edges"]}
            if jobs <= vistos and datos == anterior:
                return datos
            anterior = datos
        print("Phoenix no terminó de recibir las trazas: los números pueden estar incompletos.", file=sys.stderr)
        return datos


async def main() -> int:
    parser = argparse.ArgumentParser(description="5 peticiones concurrentes y métricas de Phoenix.")
    parser.add_argument("--url", default="http://localhost:8000", help="URL de la API.")
    parser.add_argument("--phoenix", default="http://localhost:6006", help="URL de Phoenix.")
    parser.add_argument("--proyecto", default="orquestador-pe7", help="Proyecto de Phoenix (PHOENIX_PROJECT_NAME del worker).")
    parser.add_argument("--aprobar", action="store_true", help="Aprueba las acciones críticas que pidan aprobación.")
    parser.add_argument("--token", default="", help="X-Revisor-Token, si la API tiene APROBACION_TOKEN.")
    parser.add_argument("--limite", type=float, default=300, help="Segundos máximos de espera por trabajo.")
    args = parser.parse_args()

    desde = datetime.now(UTC) - timedelta(seconds=5)
    async with httpx.AsyncClient(base_url=args.url, timeout=30) as cliente:
        try:
            inicio = time.perf_counter()
            respuestas = await asyncio.gather(*(cliente.post("/tasks", json={"consulta": c}) for c in CONSULTAS))
            encolado_s = time.perf_counter() - inicio
        except httpx.HTTPError as exc:
            print(f"No se pudo llegar a la API en {args.url}: {exc}", file=sys.stderr)
            return 1
        if any(r.status_code != 202 for r in respuestas):
            print("La API rechazó alguna petición: " + ", ".join(str(r.status_code) for r in respuestas), file=sys.stderr)
            return 1
        jobs = [r.json()["job_id"] for r in respuestas]
        print(f"{len(jobs)} peticiones concurrentes a {args.url}: las {len(jobs)} respondieron 202 en {encolado_s * 1000:.0f} ms en total.")
        trabajos = await asyncio.gather(*(seguir(cliente, j, args.aprobar, args.token, args.limite) for j in jobs))
    hasta = datetime.now(UTC) + timedelta(seconds=5)

    print(f"\n{'trabajo':<10}{'estado':<18}{'segundos':>9}{'nodos':>7}  consulta")
    for trabajo in trabajos:
        duracion = segundos(trabajo)
        texto = f"{duracion:9.1f}" if duracion is not None else f"{'-':>9}"
        print(f"{trabajo['id'][:8]:<10}{trabajo['estado']:<18}{texto}{len(trabajo['ruta']):>7}  {trabajo['consulta'][:60]}…")
        if trabajo["error"]:
            print(f"{'':<10}error: {trabajo['error']}")
    duraciones = [d for t in trabajos if (d := segundos(t)) is not None]
    if duraciones:
        print(f"\nDe punta a punta (API, creado → terminado): p50 {percentil(duraciones, 50):.1f} s · p95 {percentil(duraciones, 95):.1f} s")

    datos = await leer_phoenix(args.phoenix, args.proyecto, desde, hasta, set(jobs))
    if datos is None:
        print(f"\nPhoenix no tiene el proyecto {args.proyecto!r} en {args.phoenix}.", file=sys.stderr)
        return 1
    sesiones = {e["node"]["sessionId"]: e["node"] for e in datos["sessions"]["edges"]}
    print(f"\nPhoenix · proyecto {args.proyecto} · {datos['traceCount']} trazas en la ventana de la corrida")
    print(f"{'trabajo':<10}{'trazas':>7}{'tokens':>9}{'costo USD':>13}")
    for job in jobs:
        sesion = sesiones.get(job)
        if sesion is None:
            print(f"{job[:8]:<10}  (sin trazas en Phoenix)")
            continue
        total = sesion["costSummary"]["total"]
        print(f"{job[:8]:<10}{sesion['numTraces']:>7}{total['tokens'] or 0:>9.0f}{total['cost'] or 0:>13.6f}")
    costos = [s["costSummary"]["total"]["cost"] or 0 for j, s in sesiones.items() if j in jobs]
    if costos:
        print(f"Costo por ejecución: promedio {statistics.mean(costos):.6f} USD · máximo {max(costos):.6f} · total {sum(costos):.6f}")
    print(f"Latencia de las trazas (Phoenix): p50 {datos['p50'] / 1000:.1f} s · p95 {datos['p95'] / 1000:.1f} s")
    # Éxito solo si todos terminaron bien (o quedaron esperando aprobación, si no se pidió aprobar).
    esperados = {"COMPLETED"} if args.aprobar else {"COMPLETED", "WAITING_APPROVAL"}
    return 0 if all(t["estado"] in esperados for t in trabajos) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
