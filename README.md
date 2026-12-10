# Market Data AI Service

A new, independent FastAPI service for an AI assistant that will consume the existing Market Data Intelligence Platfrom.

## Repository boundary
This repository owns only the AI service. The Django application remains in its current repository and keeps its own configuration, tests, and CI/CD. This service has its own tests, configuration, and CI. Communication is through authenticated HTTP APIs, not shared Python imports or database models.

## scope
Create the FastAPI foundation, typed environment configuration, health/readiness endpoints, logging, a minimal Django HTTP-client boundary, pytest structure, and CI workflow.


## Backend context
Django calculates analytics. Imported daily OHLCV feeds returns and drawdown. Tick trades are aggregated into candles, and those candles feed SMA, EMA, MACD, Bollinger Bands, ATR, RSI, and Stochastic. The retrieval copy is `rag_docs/ANALYTICS_BUSINESS_LOGIC.md`. This service explains Django's results and does not recalculate them.

## Django authentication boundary
The Streamlit Django continues to register, log in, refresh, and log out through
Django. A protected chat endpoint accepts the Django access token as a Bearer token. FastAPI forwards it to Django's documented authorized endpoint before processing the request.

## Direct LLM provider integration
Chat, analytics, and RAG call the configured OpenAI-compatible provider after
Django Bearer verification. Omitted provider token counts are stored as `0`.

`LLM_PROVIDER` selects `xai` or `openrouter`. xAI uses `LLM_API_KEY`,
`LLM_BASE_URL`, and `LLM_MODEL_ID`. OpenRouter uses `OPENROUTER_API_KEY`,
`OPENROUTER_BASE_URL`, and the same `LLM_MODEL_ID`. Optional
`OPENROUTER_HTTP_REFERER` and `OPENROUTER_APP_TITLE` are sent only when set.
Changing provider is an environment change, not a code change. Model IDs and
base URLs are not hardcoded.

Provider errors are mapped to safe HTTP responses. Timeouts, rate limits, and
provider outages retry up to `LLM_MAX_RETRIES` (0–2). Authentication and
validation failures are not retried. Those calls also apply an in-process
per-user limit (`LLM_RATE_LIMIT_REQUESTS` per `LLM_RATE_LIMIT_WINDOW_SECONDS`).
That limit is not shared across processes.

Logs record request ID, Django user id from authentication, provider,
model, duration, outcome, and token counts when the provider returns them.
They do not record the prompt, API keys, or bearer token. This is service-side
audit context. Django's documented audit apis are read-only, so this
feature does not post a new audit event.

## LangChain provider abstraction
The same xAI and OpenRouter settings now build one LangChain `ChatOpenAI`
model. Chat, analytics, and RAG use that model. Chat accepts
`"message": "...", "conversation_id": null`. A successful body is
`"success": true, "data": {...}, "errors": null}`. `conversation_id`
is echoed when the client sends one. Nothing is stored, so one user cannot
read another user's messages by reusing an id.

Prompt text lives in versioned definitions: `basic_chat_*`,
`rule_interpreter_*`, `intent_classifier_*`, and `ai_assistant_*`. Chat
retrieves approved documents and answers with `grounded_rag_v4` when a chunk
matches. It uses `basic_chat_*` when retrieval is not configured or nothing
matches. A question that names a metric and an instrument, exchange, portfolio,
or date is answered by the analytics tools instead of RAG. Structured calls
validate Pydantic models such as `RuleDraft`.
Invalid structured output is not retried. Timeouts, rate limits, and provider
outages still stop at `LLM_MAX_RETRIES`.

The Gradio playground is a separate Compose profile. It posts to the FastAPI
chat endpoint and does not create a provider client. Start it with:

```bash
docker compose --profile playground up --build playground
```

Set `GRADIO_API_BASE_URL` before running
`python -m app.playground.gradio_app` outside Compose. Paste a Django access
token into the playground. Do not put a provider key there.

The standard suite mocks LangChain, Django, Pinecone, and embeddings. It does
tests.

## Analytics tool calling
Streamlit's Help Assistant posts
only to chat. Chat sends figure questions through this same analytics path, so
Django is called with the named symbol, exchange, and dates. FastAPI verifies
the caller authenticated user, loads that caller's portfolios with the
same Bearer token, then reads that caller's portfolios, the exchange list, and
the instrument list before the model speaks. It optionally retrieves public
analytics guide chunks, and asks the
LangChain model which approved read-only tool to call. Questions about "my"
instruments use only that portfolio list. The explanation names the portfolio
and does not print its id. An empty Django series says that no
candle aggregation or daily bars exist for the requested instrument and window.
The playground Send button uses this route when the message names an indicator
or a return.
`app/tools/django_analytics.py` validates the arguments and sends one GET to
the matching Django analytics endpoint with that same Bearer token.
Django calculates the figures. A candle read that returns no complete bars is
requested again with incomplete candles included. The model only explains the
returned JSON.
Warm-up `null` values stay `null`. Maximum drawdown is quoted from
Django, as a fraction and as a labeled percent, without a second model call. A second instrument is allowed only for a
comparison. Volume, price-action, and statistical indicators, and SQL, are
refused without a Django call.

The response envelope is the usual `success` / `data` / `errors` wrapper.
`data` contains `answer`, `intent`, the Django `data` payload, empty
`sources`, and `status`. Assistant analytics replies do not echo Django
paths or RAG titles. Analytics `401` and `403` are not retried. The Gradio
playground Analytics button posts to this route and does not create a
provider client.

## Pinecone RAG knowledge base

Approved repository documentation is ingested into Pinecone and retrieved with
hybrid dense + sparse search fused by Reciprocal Rank Fusion. Ingestion is a
CLI, not part of chat. Authenticated endpoints:

- returns ranked chunks and sources
- answers from retrieved context using the Feature 003 LLM
- runs canned retrieval questions. Django

Clients cannot send `access_scope`. Regular users retrieve only the public
guides `rag_docs/VALIDATION_RULE_GUIDE.md`,
`rag_docs/ANALYTICS_BUSINESS_LOGIC.md`, and
`rag_docs/USER_ANALYTICS_GUIDANCE.md`. Staff and superusers also retrieve
the remaining ingested `rag_docs/` files, including
`rag_docs/PORTFOLIO_AND_CATALOUGE_GUIDE.md`. That guide names API paths, so
it stays on the staff scope. The LLM sees packed chunks, not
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


## Approved validation rules

Approved Django validation rules are stored in a separate Pinecone index,
`PINECONE_RULES_INDEX_NAME` (default `market-data-approved-rules`). The index
is dense, cosine, and uses `EMBEDDING_DIMENSIONS`. It does not share vectors
with `market-data-knowledge`.

It checks the caller authenticated user, reads the rules configuration from Django, and
upserts `rule:{user_id}:{configuration_id}` when the current version is
`approved` and `compiled_config` is non-empty. Drafts, rejected versions, and
empty configs return `"status": "skipped"` and do not write. Calling the
endpoint again after a newer approval overwrites that vector. The same sync
service is used by:

## LangGraph workflows

Three separate orchestrators live under `app/graphs/`. Each one stops at `MAX_WORKFLOW_STEPS` (default 16). The rule graph retries an invalid schema up to `MAX_RULE_GENERATION_RETRIES`. The assistance graph runs approved analytics tools at most `MAX_TOOL_EXECUTIONS` times, then checks that numbers in the answer appear in the tool payload. Documentation, architecture, troubleshooting, and validation-rule intents stop at a retrieval hook and do not call Pinecone. The overview graph answers a high-level platform question and strips repository paths and secrets.

Checkpoints use `REDIS_URL`. The intended host is the existing `market_data_analysis-redis` instance. `langgraph-checkpoint-redis` stores JSON documents and search indexes, so that Redis has to provide RedisJSON and RediSearch. The Django bearer token is passed only in the LangGraph run config. It is not a checkpoint field. LangSmith traces for these runs keep the user id, request id, and conversation id, and omit the token and the question text.

The graph classes are the orchestration layer on top of those services. A mixed or multi-instrument question now runs `AssistanceWorkflow`, which compiles that assistance graph for the request. Its checkpointer is in-memory. Durable recovery stays on `REDIS_URL` and is not implied by the cache.

## Redis fast path
`CACHE_ENABLED` and `REDIS_CACHE_URL` turn on a separate Redis cache. The development URL is `redis://redis:6379/1`. `REDIS_URL` remains the checkpoint connection.

After authenticated user, chat classifies the question:

- A stable definition such as "What is an SMA?" returns the curated answer without opening the LLM provider. A repeated FAQ answer comes from the exact-answer cache.
- A documentation question retrieves approved chunks, then caches that answer. A later identical question skips Pinecone.
- A live figure such as "Show AAPL's latest bollinger bands." calls Django. A cached page is returned only when the user, the arguments, and the analytics TTL still match.
- A mixed question such as a comparison across instruments runs the assistance workflow.

Cache keys are hashes. They include scope, prompt or knowledge version, and, for analytics, the Django user id. TTLs are `CACHE_ANSWER_TTL_SECONDS`, `CACHE_RETRIEVAL_TTL_SECONDS`, `CACHE_ANALYTICS_TTL_SECONDS`, and `CACHE_CONVERSATION_TTL_SECONDS`. A Redis timeout or connection error is a cache miss. The assistant still answers. Logs record the route, the user id from `/api/v1/auth/me/`, and hit or miss. They do not record the cached text.

## Read-only MySQL MCP fallback

`MYSQL_MCP_ENABLED` defaults to false. Supported analytics questions still use Django and do not call MySQL. When Django has no tool for the question and the fallback is enabled, the assistant drafts one SELECT against `MYSQL_MCP_APPROVED_SCHEMA`, validates it with sqlglot, and waits. Nothing runs until the caller approves that exact SQL.

The MCP process is `python -m app.mcp`. It listens on `127.0.0.1` and exposes one tool, `mysql_query`, with `query` and `params`. FastAPI calls that tool through `langchain-mcp-adapters` only after approval. The model does not receive the tool. The database account is `MYSQL_MCP_USER`, select-only, and is not Django's application user. User-owned tables stay out of the catalog. A view marked `ownership=user` must filter `user_column = :requester_user_id`, and that value comes from `GET /api/v1/auth/me/`.

Approval routes, all with the same Bearer token:

- `GET /api/v1/mysql/approvals/{approval_id}`
- `POST /api/v1/mysql/approvals/{approval_id}/approve`
- `POST /api/v1/mysql/approvals/{approval_id}/reject`

Approvals expire after `MYSQL_MCP_APPROVAL_TTL_SECONDS` and are stored in `MYSQL_MCP_APPROVAL_DB_PATH`. A changed SQL text invalidates the approval. The approved response keeps `columns` and `rows` for the table. The answer text does not repeat those cells. Row and byte limits are reported when the result is cut short. Logs record the user id from `/api/v1/auth/me/`, the query hash, and the approval id. They do not record the SQL text, the bearer token, or result cells.

`.aws/market-data-ai-task-def.json` is the Fargate task for this image listens on 8002 and is the only container a target group should use. Container `mcp` listens on 127.0.0.1:8765 in the same task. The file has no API keys and no database password; add those in the console before creating the service. Console steps, the reporting view, the in-VPC portfolio seed, and the `market-data-task-role` S3 read policy are Part of market data cluster deployment.

## Security guardrails

Chat, analytics, and RAG share `GuardrailPipeline` in
`app/security/`. It runs before a provider call. Prompt injection, source-code
requests, security probes, secret or command requests, and text longer than
`MAX_PROMPT_CHARS` (default 4000) return HTTP 400 and do not call the model.
Chat and analytics say `Request blocked by security policy.` RAG
input blocks keep the existing disclosure sentence. Retrieved chunks and rule
text are wrapped in `<untrusted_reference_data>`. Model output is redacted for
secrets, connection strings, AWS resource ids, stack traces, and repository
paths. Logs record `request_id`, the Django user id from authentication, and `threat_category`. They do not record the message.
When a LangSmith run is active, its metadata records `guardrail_status` and
`threat_category` only.
reads that file when it is present. `.env.example` only lists the variable
names with placeholder values.

Docker already running in WSL, install the shell shortcuts once:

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

Requests receive an `X-Request-ID` if
the caller does not provide one. Containers write rotating application logs to
`/var/log/ai/app.log`. In local development or CI, if that path is not writable, logging falls back to `logs/app.log`.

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
