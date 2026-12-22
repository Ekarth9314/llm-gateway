# LLM Gateway

Self-hosted OpenAI-compatible gateway that sits between applications and LLM providers.

> **Status:** Phase 1. Chat completions work through OpenAI, Gemini, and Ollama, behind a gateway API key. Usage tracking, rate limiting, retries and fallback, caching, safety, dashboard, and benchmarks are not implemented or measured yet.

## Prerequisites

- Python 3.12 and [`uv`](https://docs.astral.sh/uv/)
- Docker Desktop with Compose 2.24 or later (for running Postgres + pgvector and Redis locally)

## Quick start

```bash
cp .env.example .env   # then set GATEWAY_API_KEYS and a provider key
docker compose -f deploy/docker-compose.yml up --build
```

Check liveness and readiness:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/ready
```

## Sending requests

Every `/v1` request needs one of the keys from `GATEWAY_API_KEYS`. Any OpenAI client works if you point its base URL at `http://localhost:8000/v1`.

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $GATEWAY_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "openai/<model>", "messages": [{"role": "user", "content": "Hello"}]}'
```

- The part before the slash picks the provider: `openai/`, `gemini/`, or `ollama/`. Without a prefix, the request goes to `DEFAULT_PROVIDER`.
- Add `"stream": true` to stream the reply.
- `GET /v1/models` lists the models of every provider that is configured and reachable.

To add another OpenAI-compatible provider, add its settings and register it in `gateway/providers/registry.py`. A provider with its own format needs an adapter that implements `gateway/providers/base.py`.

## Local development

```bash
uv sync
uv run uvicorn gateway.main:app --reload
```

Run checks:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy gateway tests
uv run pytest -m "not integration"
```

Run integration tests (requires Postgres and Redis running at `DATABASE_URL` and `REDIS_URL`):

```bash
uv run pytest -m integration
```
