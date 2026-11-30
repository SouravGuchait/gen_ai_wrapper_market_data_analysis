# Market Data AI Service

A new, independent FastAPI service for an AI assistant that will consume the existing Market Data Intelligence Django backend.

## Repository boundary
This repository owns only the AI service. The Django application remains in its current repository and keeps its own configuration, tests, and CI/CD. This service has its own tests, configuration, and CI. Communication is through authenticated HTTP APIs, not shared Python imports or database models.

## scope
Create the FastAPI foundation, typed environment configuration, health/readiness endpoints, logging, a minimal Django HTTP-client boundary, pytest structure, and CI workflow.


## Backend context
Django calculates analytics under `/api/v1/analytics/`. Imported daily OHLCV feeds returns and drawdown. Tick trades are aggregated into candles, and those candles feed SMA, EMA, MACD, Bollinger Bands, ATR, RSI, and Stochastic. The contract is `docs/ANALYTICS_BUSINESS_LOGIC.md`. The retrieval copy is `rag_docs/ANALYTICS_BUSINESS_LOGIC.md`. This service explains Django's results and does not recalculate them. Live OpenAPI still has to be checked before a typed analytics client is added.

See `docs/` and `features/FEATURE_001_FASTAPI_FOUNDATION.md`.

## Django authentication boundary

The frontend continues to register, log in, refresh, and log out through
Django. A protected `POST /api/v1/assistant/chat/` endpoint accepts the Django
access token as a Bearer token. FastAPI forwards it to Django's documented
`GET /api/v1/auth/me/` endpoint before processing the request. A successful
verification currently returns and logs `user is authenticated`; this is a
placeholder boundary, not an LLM-powered assistant.

FastAPI does not store or refresh tokens, accept frontend identity claims, or
provide registration/login endpoints. It rejects missing/invalid credentials,
maps upstream failures to safe responses, validates the chat body, and redacts
credentials from its authentication log. Django analytics calls are not part
of this feature: their live OpenAPI contract remains unverified, so no
analytics endpoint or response schema has been assumed. The auth endpoint
listed above comes from the supplied Django API documentation; no live Django
service was contacted for this milestone.

Run the mocked test suite with `python -m pytest`. Feature 002 tests cover
Bearer forwarding, missing/invalid credentials, unavailable or malformed
Django responses, request validation, and log redaction.

## Direct LLM provider integration

`POST /api/v1/llm/test` is a protected development endpoint. It requires the
same Django Bearer token as chat. FastAPI verifies it with `GET /api/v1/auth/me/`
and then calls the configured OpenAI-compatible provider. The request body is
`{"message": "..."}`. The response uses the envelope
`{"success": true, "data": {...}, "errors": []}`.
Omitted provider token counts are stored as `0`.

`LLM_PROVIDER` selects `xai` or `openrouter`. xAI uses `LLM_API_KEY`,
`LLM_BASE_URL`, and `LLM_MODEL_ID`. OpenRouter uses `OPENROUTER_API_KEY`,
`OPENROUTER_BASE_URL`, and the same `LLM_MODEL_ID`. Optional
`OPENROUTER_HTTP_REFERER` and `OPENROUTER_APP_TITLE` are sent only when set.
Changing provider is an environment change, not a code change. Model IDs and
base URLs are not hardcoded.

Provider errors are mapped to safe HTTP responses. Timeouts, rate limits, and
provider outages retry up to `LLM_MAX_RETRIES` (0–2). Authentication and
validation failures are not retried. The endpoint also applies an in-process
per-user limit (`LLM_RATE_LIMIT_REQUESTS` per `LLM_RATE_LIMIT_WINDOW_SECONDS`).
That limit is not shared across processes.

Logs record request ID, Django user id from `/api/v1/auth/me/`, provider,
model, duration, outcome, and token counts when the provider returns them.
They do not record the prompt, API keys, or bearer token. This is service-side
audit context. Django's documented `/api/v1/audit/` API is read-only, so this
feature does not post a new audit event.

## LangChain provider abstraction

The same xAI and OpenRouter settings now build one LangChain `ChatOpenAI`
model. `POST /api/v1/llm/test` and `POST /api/v1/assistant/chat/` both use that
model. Chat accepts `{"message": "...", "conversation_id": null}`. A successful
body is `{"success": true, "data": {...}, "errors": null}`. `conversation_id`
is echoed when the client sends one. Nothing is stored, so one user cannot
read another user's messages by reusing an id.

Prompt text lives in versioned definitions: `basic_chat_v1`,
`rule_interpreter_v1`, `intent_classifier_v1`, and `ai_assistant_v1`. Chat uses
`basic_chat_v1`. Structured calls validate Pydantic models such as `RuleDraft`.
Invalid structured output is not retried. Timeouts, rate limits, and provider
outages still stop at `LLM_MAX_RETRIES`.

The Gradio playground is a separate Compose profile. It posts to the FastAPI
chat endpoint and does not create a provider client. Start it with:

```bash
docker compose --profile playground up --build playground
```

The host port is `127.0.0.1:7860`. Set `GRADIO_API_BASE_URL` before running
`python -m app.playground.gradio_app` outside Compose. Paste a Django access
token into the playground. Do not put a provider key there.

The standard suite mocks LangChain, Django, Pinecone, and embeddings. It does
not call xAI, OpenRouter, Gradio, or Pinecone. The latest local run passed 159
tests.

## Pinecone RAG knowledge base

Approved repository documentation is ingested into Pinecone and retrieved with
hybrid dense + sparse search fused by Reciprocal Rank Fusion. Ingestion is a
CLI, not part of chat. Authenticated endpoints:

- `POST /api/v1/rag/retrieve/` returns ranked chunks and sources
- `POST /api/v1/rag/query/` answers from retrieved context using the Feature 003 LLM
- `POST /api/v1/rag/evaluate/` runs canned retrieval questions. Django
  `GET /api/v1/auth/me/` must report `is_staff` or `is_superuser` for the
  Bearer user. Login success is not enough.

Clients cannot send `access_scope`. Regular users retrieve only the public
guides `rag_docs/VALIDATION_RULE_GUIDE.md`,
`rag_docs/ANALYTICS_BUSINESS_LOGIC.md`, and
`rag_docs/USER_ANALYTICS_GUIDANCE.md`. Staff and superusers also retrieve
the remaining ingested `rag_docs/` files. The LLM sees packed chunks, not
whole documents. Analytics questions stop until import status is known: guide
file ingestion if nothing is imported, tell the user to run the analytics APIs
if the file is ready, and say the job is still queued instead of inventing
numbers. Retrieved text is wrapped as untrusted data. Live financial
records stay in Django APIs, not Pinecone. RAG hides repository paths and
redacts credentials; questions asking for source code or secrets return HTTP
400. Evaluation still scores internal ingest paths, but the HTTP payload uses
public document titles.

Large documents are split into heading-aware chunks, and oversized
paragraphs are cut to `RAG_CHUNK_SIZE`. Re-ingest after a scope change so
Pinecone metadata is rewritten.

Create the index with the vectors API (`create_index` uses dimension 1024
and cosine). The Pinecone console Schema screen creates a document index
this service cannot write. If `create_index` reports `status=exists` after
a document-schema error, delete `market-data-knowledge` in the console and
run it again. Copy a new host into `PINECONE_HOST` and recreate the
container. Embedding IDs are not hardcoded.

```bash
_fpi_compose exec agentic-ai python -m app.retrieval.create_index
_fpi_compose exec agentic-ai python -m app.retrieval.ingest
python -m app.retrieval.ingest delete --document-id architecture
```

## Security guardrails

Chat, `POST /api/v1/llm/test`, and RAG share `GuardrailPipeline` in
`app/security/`. It runs before a provider call. Prompt injection, source-code
requests, security probes, secret or command requests, and text longer than
`MAX_PROMPT_CHARS` (default 4000) return HTTP 400 and do not call the model.
Chat and the LLM test endpoint say `Request blocked by security policy.` RAG
input blocks keep the existing disclosure sentence. Retrieved chunks and rule
text are wrapped in `<untrusted_reference_data>`. Model output is redacted for
secrets, connection strings, AWS resource ids, stack traces, and repository
paths. Logs record `request_id`, the Django user id from
`GET /api/v1/auth/me/`, and `threat_category`. They do not record the message.
When a LangSmith run is active, its metadata records `guardrail_status` and
`threat_category` only.

## Run locally

Use Python 3.12 on WSL. The project interpreter is `.venv/bin/python`.
FastAPI listens on port `8002` so it does not collide with Django (`8000`),
the Cursor server (`8001`), or Streamlit (`8501`).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"
python -m app
```

Development configuration lives in `~/.config/env_vars/dev-ai.env`. The service
reads that file when it is present. `.env.example` only lists the variable
names with placeholder values.

With Docker already running in WSL, install the shell shortcuts once:

```bash
./scripts/install_fpi_commands.sh
source ~/.bashrc
```

Then use:

```bash
fpi_up
fpi_restart
fpi_down
```

`fpi_up` starts the API container `market_data_analysis-agentic-ai`
(image `market_data_analysis-agentic-ai:web`). The process listens on `8002`.
Compose publishes it on the WSL host as `http://127.0.0.1:8002/`. On the WSL host,
Django is `http://127.0.0.1:8501/`. Inside the container, that same nginx is
`http://host.docker.internal:8501/` because `127.0.0.1` there is the container.
Compose also sets
`DJANGO_API_HOST_HEADER=127.0.0.1` so Django's `ALLOWED_HOSTS` accepts the
request; without that override Django returns `400` for Host
`host.docker.internal`.

The service exposes `GET /health` (`{"status":"ok"}`) and `GET /ready`
(`{"status":"ready"}`). Both currently report the FastAPI process only; no
Django dependency check is performed. Requests receive an `X-Request-ID` if
the caller does not provide one. Containers write rotating application logs to
`/var/log/ai/app.log`. In local development or CI, if that path is not writable, logging falls back to `logs/app.log`.

`~/.config/env_vars/dev-ai.env` configures `DJANGO_API_BASE_URL`,
`DJANGO_TIMEOUT_SECONDS`, `DJANGO_MAX_RESPONSE_BYTES`, `ENVIRONMENT`,
`LOG_LEVEL`, `MAX_PROMPT_CHARS`, and the LLM provider variables for this machine.
`.env.example` is only a placeholder reference.
The Django client boundary is asynchronous and enforces a timeout,
response-size limit, and safe transport errors. Analytics calls are not
implemented because the live Django OpenAPI contract has not been verified.

## Tests

Run `python -m pytest`. Unit tests use mocked HTTP; live-service integration
tests remain disabled until a separate isolated Django test service and its
verified API contract are available. CI runs the unit suite on Python 3.12.

Git runs the same lint, format, and type checks before each commit once the
hook is installed:

```bash
python -m pip install -r requirements-dev.txt
pre-commit install
```

That writes an executable `.git/hooks/pre-commit`. On commit it runs `ruff check`,
`black --check`, `isort --check-only`, and `.venv/bin/basedpyright`.
