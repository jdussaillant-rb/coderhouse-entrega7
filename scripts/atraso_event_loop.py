"""Mide si algo bloquea el event loop del worker mientras procesa trabajos reales.

Corre el worker de verdad (``correr_worker``) y, en el mismo loop, una corrutina que
duerme 50 ms una y otra vez: si el loop está libre, se despierta a tiempo; si algo
síncrono lo bloquea, se despierta tarde. Ese atraso es lo que se informa.

Uso (con Redis y Phoenix andando, y en otra terminal ``python scripts/carga.py``)::

    docker compose stop worker
    python -m scripts.atraso_event_loop --segundos 90
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import time

from app.config import Settings
from app.worker import correr_worker

INTERVALO_S = 0.05


async def medir(parar: asyncio.Event, atrasos: list[float]) -> None:
    maximo_ventana = 0.0
    while not parar.is_set():
        inicio = time.perf_counter()
        await asyncio.sleep(INTERVALO_S)
        atraso = time.perf_counter() - inicio - INTERVALO_S
        atrasos.append(atraso)
        maximo_ventana = max(maximo_ventana, atraso)
        if len(atrasos) % 100 == 0:  # cada ~5 s
            print(f"atraso máximo de los últimos 5 s: {maximo_ventana * 1000:.0f} ms", flush=True)
            maximo_ventana = 0.0


async def main() -> None:
    parser = argparse.ArgumentParser(description="Atraso del event loop del worker bajo carga.")
    parser.add_argument("--segundos", type=float, default=90, help="Cuánto tiempo medir.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    parar = asyncio.Event()
    atrasos: list[float] = []
    worker = asyncio.create_task(correr_worker(Settings.from_env(), parar))
    medicion = asyncio.create_task(medir(parar, atrasos))
    await asyncio.sleep(args.segundos)
    parar.set()
    await asyncio.gather(worker, medicion)

    orden = sorted(atrasos)
    p50, p99 = orden[len(orden) // 2], orden[int(len(orden) * 0.99)]
    print(f"{len(orden)} muestras · p50 {p50 * 1000:.1f} ms · p99 {p99 * 1000:.1f} ms · máximo {orden[-1] * 1000:.0f} ms")


if __name__ == "__main__":
    asyncio.run(main())
