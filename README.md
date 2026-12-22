# LLM Gateway

Self-hosted OpenAI-compatible gateway that sits between applications and LLM providers.

- **Providers:** OpenAI, Anthropic, Gemini, and Ollama behind one API, with streaming.
- **Keys and limits:** a key per app, with requests per minute, tokens per minute, and a monthly budget.
- **Usage:** tokens, cost, and speed of every request. Prompts and replies are not logged.
- **Routing:** retries, fallback models, and a pause for providers that keep failing.
- **Caching:** reuse replies to identical requests, or to similar questions.
- **Safety:** redact or block private data, and block chosen terms.
- **Dashboard:** usage charts, key management, and recent requests at `/dashboard`.

## Quick start

You need Python 3.12 and [`uv`](https://docs.astral.sh/uv/).

1. Copy `.env.example` to `.env`.
2. In `.env`, set `GATEWAY_API_KEYS` and `ADMIN_API_KEY` to two different long random values, and add at least one provider key.
3. Start the gateway:

```bash
uv run uvicorn gateway.main:app
```

The dashboard is at <http://localhost:8000/dashboard>. This setup keeps its data in a local SQLite file, `gateway.db`.

### With Docker

Docker Compose 2.24 or later runs the gateway with Postgres (pgvector) and Redis, using the same `.env`:

```bash
docker compose -f deploy/docker-compose.yml up --build
```

Use Postgres and Redis when you run more than one gateway process. Without Redis, each process counts limits on its own.

## Sending requests

Any OpenAI client works if you point its base URL at `http://localhost:8000/v1` and give it a gateway key.

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $GATEWAY_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "openai/<model>", "messages": [{"role": "user", "content": "Hello"}]}'
```

- The part before the slash picks the provider: `openai/`, `anthropic/`, `gemini/`, or `ollama/`. Without a prefix, the request goes to `DEFAULT_PROVIDER`.
- Add `"stream": true` to stream the reply.
- `GET /v1/models` lists your routes and the models of every provider that is configured and reachable.
- The `X-Gateway-Model` and `X-Gateway-Cache` response headers show which model answered and whether the cache was used.

Anthropic is reached through its OpenAI-compatible endpoint, which Anthropic describes as mainly for testing and comparison. It ignores some options and has no prompt caching.

## Settings

`.env.example` lists the settings. The main ones, with their defaults in brackets:

| Setting | What it does |
| --- | --- |
| `MODEL_ROUTES` | Names callers can use as a model, each with the models to try in order: `{"smart": ["openai/<model>", "anthropic/<model>"]}` |
| `MODEL_PRICES` | Adds or changes prices, in USD per million tokens |
| `DEFAULT_REQUESTS_PER_MINUTE` | The limit for keys without their own (60; 0 for none) |
| `CACHE_TTL_SECONDS` | How long to reuse replies to identical requests (0, off) |
| `SEMANTIC_CACHE_EMBEDDING_MODEL` | Also reuse replies to similar questions, compared with this model (off) |
| `PII_MODE` | `redact` replaces emails, phone, card and US social security numbers, and API keys in messages; `block` refuses them (`off`) |
| `BLOCKED_TERMS` | Refuse messages that contain any of these |

## Good to know

- **Costs are estimates** from the list prices in `gateway/usage/prices.json`, which has the date they were checked. Update it when providers change prices. A model with no known price shows as unpriced, and keys with a budget can't use it.
- **Limits are checked before a request and counted after it,** so requests running at the same time can go slightly over a token limit or budget.
- **Streams that end early** have their tokens estimated, because providers send the count last.
- **Cached replies** belong to the key that made the request, and are stored until they expire. Send `Cache-Control: no-cache` for a fresh reply. Similar questions can have different right answers, so test `SEMANTIC_CACHE_SIMILARITY` on your own questions.
- **Private data checks** match common patterns in message text. They miss unusual formats, and don't cover images, tool calls, or replies.
- **Tables** are created on first start. Changes to an existing table need a migration, and there is no migration tool yet.

## Development

```bash
uv sync
uv run ruff check .
uv run ruff format --check .
uv run mypy gateway tests
uv run pytest -m "not integration"
```

The tests use SQLite and fake providers. To run them on Postgres, set `TEST_DATABASE_URL` to an empty throwaway database; its gateway tables are deleted. `uv run pytest -m integration` checks the services at `DATABASE_URL` and `REDIS_URL`.

`uv run python bench/overhead.py` measures the time the gateway adds to each request.

To add another OpenAI-compatible provider, add its settings and register it in `gateway/providers/registry.py`. A provider with its own format needs an adapter that implements `gateway/providers/base.py`.
