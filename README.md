# LLM Gateway

Self-hosted OpenAI-compatible gateway that sits between applications and LLM providers.

> **Status:** Phase 0 (project skeleton). Routing, provider adapters, auth, rate limiting, caching, safety, dashboard, and benchmarks are not implemented or measured yet.

## Prerequisites

- Python 3.12 and [`uv`](https://docs.astral.sh/uv/)
- Docker Desktop (for running Postgres + pgvector and Redis locally)

## Quick start

```bash
cp .env.example .env
docker compose -f deploy/docker-compose.yml up --build
```

Check liveness and readiness:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/ready
```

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
