"""Measure how much time the gateway adds to a request.

Starts a fake provider and a gateway on this computer, then sends the same requests to the
provider directly and through the gateway. Usage goes to a temporary SQLite file.

    uv run python bench/overhead.py --requests 1000 --concurrency 10
"""

import argparse
import asyncio
import os
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI

PROVIDER_PORT, GATEWAY_PORT = 18211, 18212
REPLY: dict[str, object] = {
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello!"}}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
}

provider = FastAPI()


@provider.post("/v1/chat/completions")
async def fake_chat() -> dict[str, object]:
    return REPLY


@contextmanager
def server(app: str, port: int, **env: str) -> Iterator[None]:
    root = Path(__file__).parent.parent
    command = [sys.executable, "-m", "uvicorn", app, "--port", str(port), "--log-level", "error"]
    process = subprocess.Popen(
        command, cwd=root, env={**os.environ, **env}, stdout=subprocess.DEVNULL
    )
    try:
        yield
    finally:
        process.terminate()
        process.wait()


async def wait_until_up(client: httpx.AsyncClient, port: int) -> None:
    for _ in range(100):
        try:
            await client.get(f"http://127.0.0.1:{port}/health")
            return
        except httpx.TransportError:
            await asyncio.sleep(0.1)
    raise SystemExit(f"Nothing started on port {port}.")


async def measure(client: httpx.AsyncClient, port: int, total: int, concurrency: int) -> None:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    times: list[float] = []
    remaining = iter(range(total))

    async def worker() -> None:
        for number in remaining:
            body = {
                "model": "ollama/fake",
                "messages": [{"role": "user", "content": f"Hello {number}"}],
            }
            started = time.perf_counter()
            response = await client.post(url, json=body)
            times.append((time.perf_counter() - started) * 1000)
            response.raise_for_status()

    await worker_warmup(client, url)
    started = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    elapsed = time.perf_counter() - started
    cuts = statistics.quantiles(times, n=100)
    name = "provider directly" if port == PROVIDER_PORT else "through gateway"
    print(
        f"{name:<18} p50 {cuts[49]:6.1f} ms   p95 {cuts[94]:6.1f} ms   {total / elapsed:6.0f} req/s"
    )


async def worker_warmup(client: httpx.AsyncClient, url: str) -> None:
    body = {"model": "ollama/fake", "messages": [{"role": "user", "content": "warm up"}]}
    for _ in range(20):
        (await client.post(url, json=body)).raise_for_status()


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--concurrency", type=int, default=10)
    options = parser.parse_args()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        gateway_env = {
            "DATABASE_URL": f"sqlite+aiosqlite:///{Path(folder, 'bench.db').as_posix()}",
            "REDIS_URL": "",
            "GATEWAY_API_KEYS": "bench",
            "DEFAULT_REQUESTS_PER_MINUTE": "0",
            "CACHE_TTL_SECONDS": "0",
            "MODEL_ROUTES": "{}",
            "OLLAMA_BASE_URL": f"http://127.0.0.1:{PROVIDER_PORT}",
        }
        with (
            server("bench.overhead:provider", PROVIDER_PORT),
            server("gateway.main:app", GATEWAY_PORT, **gateway_env),
        ):
            limits = httpx.Limits(max_connections=options.concurrency)
            headers = {"Authorization": "Bearer bench"}
            async with httpx.AsyncClient(headers=headers, limits=limits, timeout=30) as client:
                for port in (PROVIDER_PORT, GATEWAY_PORT):
                    await wait_until_up(client, port)
                    await measure(client, port, options.requests, options.concurrency)


if __name__ == "__main__":
    asyncio.run(main())
