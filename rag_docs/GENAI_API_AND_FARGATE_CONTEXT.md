# GenAI wrapper context: APIs, layout, Fargate

Use this file as the source of truth for a wrapper that talks to Market Data & Trade Analytics and deploys **into the existing Fargate services** — not a second cluster, not Express Mode, not four new images.

Related: `README.md` (product APIs), `docs/AWS_CONSOLE_DEPLOYMENT.md` (Console steps that already succeeded), `features/FEATURE_025.md` (intended AWS playbook).

---

## 1. What this system is

A multi-user Django REST backend plus Streamlit UI. Django is the source of truth for identity, portfolios, instruments, OHLCV/trades, ingestion, analytics numbers, validation-rule documents, and audit. Streamlit is a browser shell that calls the API with JWTs. Celery workers do file ingestion and candle aggregation.

Python 3.12, Django, DRF, MySQL 8, Redis cache, RabbitMQ broker, Pandas/NumPy for indicators. Versioned API prefix: `/api/v1/`.

---

## 2. How an API is built (do not invent a second style)

Every HTTP surface follows the same layers. Views stay thin.

```text
config/urls.py
  mounts /api/v1/<app>/ → apps.<app>.urls
    View (APIView)
      Serializer  — query/body validation only
      Selector    — ownership-scoped ORM reads
      Service     — calculations, writes, Celery dispatch
      JsonResponse envelope
```

**Envelope** (all JSON APIs):

```json
{
  "success": true,
  "message": "human readable",
  "data": {},
  "errors": null
}
```

Failures set `success` false, put field errors in `errors`, and use real HTTP status codes (`400`, `401`, `404`, `409`). Do not return another user's row with `200` and filter in the client.

**Auth:** `Authorization: Bearer <access>`. Register/login/refresh are under `/api/v1/auth/`. Business GETs use `IsAuthenticated` plus a throttle scope (`analytics_read`, `user_profile`, …). Ownership is in the **query** (`resolve_scope`, `filter(user=request.user)`), never after a wide fetch.

**Read vs write serializers:** POST/PATCH accept foreign-key **ids** (and often symbol/code). GET returns nested objects (`id`, `symbol`, `name` — never passwords). Use `select_related` / `prefetch_related` in selectors.

**Analytics calculations:** one canonical function per indicator in `apps/analytics/services/`. Views must not reimplement SMA/RSI. Time series are sorted before math. Warm-up is JSON `null`, not `0`. No look-ahead: `start` uses earlier candles only as context and omits them from `results`. Ordinary analytics GETs are **not** audit events.

**Pagination:** `StandardResultsPagination` — 20 per page, `page` / `page_size`, max 100. Nested under `data` as `count` / `next` / `previous` / `results`.

**OpenAPI:** `GET /api/schema/`, Swagger `GET /api/docs/`.

If you add a wrapper endpoint, keep this split. Do not put SQL, indicator math, and HTTP shaping in one function.

---

## 3. Project layout (insights)

```text
apps/
  accounts/           Custom user, JWT register/login/reset
  analytics/          Candles, returns, indicators, aggregation, overview
    services/         aggregation, dispatch, trend, volatility, momentum,
                      metrics_calculator, overview, candle_write
    selectors.py      list_candles, list_daily_ohlcv, get_aggregation_run
    scope.py          instrument / portfolio ownership resolution
    views.py          HTTP only
    serializers.py    query contracts
    tasks.py          process_aggregation_run
  audit/              Append-only user + system events
  common/             health, logging, pagination, Redis cache helpers
  dashboard/          dashboard APIs (mounted at /api/v1/dashboard/)
  exchanges/          shared exchange master
  ingestion/          import, converters, validators, Celery process_ingestion_file
  instruments/        shared instrument master
  market_data/        DailyOHLCV, Trade, Candle
  portfolios/         user-owned books and membership
  validation_rules/   user-owned rule configs (feature flag)
config/
  settings/           base, development, production, test, integration
  celery.py           Celery app (DJANGO_SETTINGS_MODULE from env)
  urls.py             API mount points
  wsgi.py             Gunicorn target
nginx/                reverse proxy image (not a Python app)
streamlit_app/        UI; ApiClient → MDA_API_BASE_URL (default 127.0.0.1:8000)
.aws/                 ECS task definition JSON
docker-compose.yml    local
docker-compose.ec2.yml Redis + RabbitMQ only
Dockerfile            app image (Django, Streamlit, Celery)
```

Local Compose puts Nginx on host `8501`. Fargate puts Nginx on container `80` behind the ALB. Same routing rules.

`ENABLE_VALIDATION_RULES` defaults **false**. Unit tests force it on. Production Fargate must set `ENABLE_VALIDATION_RULES=true` on the **django and celery** containers or `/api/v1/rules/` is missing.

Production settings (`config.settings.production`) require secret key, allowed hosts, CSRF origins, log path, `CACHE_URL`, `CELERY_BROKER_URL`. Redis and RabbitMQ **are** configured in production (the README line that said otherwise is outdated).

---

## 4. Shared analytics query contract

All analytics GETs (except aggregation create) need a **scope**. Send **one** instrument identity:

- `instrument_id` (integer), or
- `instrument_symbol`, or
- `instrument_name`

plus `exchange_code` or `exchange_id` when the symbol/name is ambiguous. Do **not** send `instrument_id` together with symbol/name.

Alternatively `portfolio_id` (UUID). Another user's portfolio is **404**, same as missing. Shared candle history is readable by any authenticated user; the portfolio filter only limits instruments.

Timeframes: `1m` `5m` `15m` `30m` `1h` `1d`.

Two data planes:

| Plane | Source table | Used by |
| --- | --- | --- |
| Trade-derived candles | `Candle` | candles, SMA, EMA, MACD, Bollinger, ATR, RSI, Stochastic |
| Imported daily bars | `DailyOHLCV` | returns, drawdown |

Aggregation writes `Candle` from `Trade`. It never overwrites `DailyOHLCV`.

Range limits for candle indicators: `end >= start`, span ≤ 3660 days, at most 10,000 in-range candles per response. Periods 2–500.

Header on every call:

```http
Authorization: Bearer <access>
Accept: application/json
```

---

## 5. Analytical APIs

Base: `/api/v1/analytics/`. JWT required. Throttle `analytics_read`.

### 5.1 Candles

`GET /api/v1/analytics/candles/`

Query: scope + `timeframe` + optional `start` / `end` (aware datetimes) + `page` / `page_size`.

`data` is a paginated list of persisted trade-derived candles. `source` can label trade-derived daily bars. Empty intervals are omitted.

### 5.2 Returns

`GET /api/v1/analytics/returns/`

Query: daily scope + `start_date` / `end_date` + `return_type=simple|log` (default `simple`).

From `DailyOHLCV` closes. First observation is `null` until a prior valid close exists. Not from `Candle`.

```http
GET /api/v1/analytics/returns/?instrument_symbol=ACME&exchange_code=XNAS&return_type=log
```

### 5.3 Drawdown (Feature 020)

`GET /api/v1/analytics/drawdown/`

Same daily scope. Running drawdown and period MDD from imported closes (adjusted close preferred). Fractional negative (`-0.25` = −25%). Peak starts at the first valid close **in range**.

### 5.4 Trend (Feature 009) — compute on read, not stored

| Method | Path | Extra query | Notes |
| --- | --- | --- | --- |
| GET | `/sma/` | `timeframe` required, `window` default 20 | Close SMA |
| GET | `/ema/` | `timeframe`, `window` default 20 | First full-window SMA seed |
| GET | `/macd/` | `fast_period` 12, `slow_period` 26, `signal_period` 9 | fast < slow; line, signal, histogram |

`include_incomplete` default false. Warm-up = `null`.

```http
GET /api/v1/analytics/sma/?instrument_symbol=ACME&exchange_code=XNYS&timeframe=1d&window=20
GET /api/v1/analytics/macd/?instrument_symbol=ACME&exchange_code=XNYS&timeframe=1d
```

### 5.5 Volatility (Feature 010)

| Method | Path | Extra query |
| --- | --- | --- |
| GET | `/bollinger/` | `window` 20, `std_multiplier` 0.1–5.0 default 2.0 (population stdev) |
| GET | `/atr/` | `window` default 14; Wilder after mean of first true ranges |

Width is null when middle is zero.

### 5.6 Momentum (Feature 011)

| Method | Path | Extra query |
| --- | --- | --- |
| GET | `/rsi/` | `window` default 14; Wilder; 100 / 0 / 50 edge cases |
| GET | `/stochastic/` | `window` 14, `signal_period` 3; `%K` null on zero range |

### 5.7 Overview (combined)

`GET /api/v1/analytics/overview/`

One payload that reuses the services above. Query: same scope, plus:

| Param | Default / notes |
| --- | --- |
| `metrics` | comma list; default `sma,returns,drawdown`. Allowed: `sma,ema,macd,bollinger,atr,rsi,stochastic,returns,drawdown` |
| `timeframe` | required when any candle metric is requested |
| `start` / `end` | candle metrics |
| `start_date` / `end_date` | returns and drawdown |
| `window`, `std_multiplier`, `fast_period`, `slow_period`, `signal_period`, `stochastic_signal`, `return_type`, `include_incomplete` | same meaning as the dedicated endpoints |

Do not invent new metric names.

### 5.8 Aggregation (writes candles, async)

`POST /api/v1/analytics/aggregations/` → **202** with `AggregationRun` id.

Body JSON (not query):

- one of `instrument_id` / `instrument_symbol` / `instrument_name`
- `exchange_id` or `exchange_code` **required**
- `timeframes` optional list; omit = all supported
- `range_start` and `range_end` required, aware datetimes, `end >= start`

```json
{
  "instrument_symbol": "ACME",
  "exchange_code": "XNYS",
  "timeframes": ["1m", "1d"],
  "range_start": "2024-01-01T00:00:00Z",
  "range_end": "2024-01-03T00:00:00Z"
}
```

`GET /api/v1/analytics/aggregations/{run_id}/` polls `status`, candle counts, `error_summary`. Celery task `process_aggregation_run` must be running (**celery Fargate service**). Manual runs audit the user; ingestion-triggered runs are system events.

Intraday buckets are fixed UTC. Daily buckets use `Exchange.timezone` midnight-to-midnight. Idempotent: late trades update candles and bump `aggregation_version`.

Redis caches selected GETs (`apps.common.cache_service`) with generation-counter invalidation. Cache keys include user/scope. Do not cache authorization.

---

## 6. Custom user validation-rule APIs (Feature 022)

Mounted at `/api/v1/rules/` **only when** `ENABLE_VALIDATION_RULES=true`.

This stores **documents**. Django does **not** call an LLM. A wrapper that compiles natural language → JSON should POST that JSON to `compiled-config/`; do not execute user text.

User-owned imports stage CSV chunks and wait. Rows are inserted only after that user has an **approved** `compiled_config` in MySQL for the file's asset type. `POST /api/v1/ingestion/apply/` runs those rules together with the built-in checks (`apps/ingestion/parsers/validation.py`), inserts surviving OHLCV or tick rows, and deletes staging. Scheduler ingestions with no owner still use only the built-in checks. Pinecone indexing is a separate FastAPI `/context/` call; it does not insert market-data rows.

One configuration per `(user, asset_type)` where `asset_type` is `ohlcv` or `tick`. Versions are retained. Approved versions are immutable.

| Method | Path | Who | Body |
| --- | --- | --- | --- |
| GET | `/api/v1/rules/` | owner | none; paginated list |
| POST | `/api/v1/rules/` | owner | `{ "asset_type", "description" }` draft |
| GET | `/api/v1/rules/schema/?asset_type=ohlcv` | owner | none; allowed columns and operators |
| GET | `/api/v1/rules/{configuration_id}/` | owner | none; current + `versions` |
| PATCH | `/api/v1/rules/{configuration_id}/` | owner | `{ "description" }` |
| POST | `/api/v1/rules/{configuration_id}/compiled-config/` | **any authenticated owner** | constrained JSON document |
| POST | `/api/v1/rules/{configuration_id}/approve/` | owner | empty |
| POST | `/api/v1/rules/{configuration_id}/reject/` | owner | empty |
| POST | `/api/v1/rules/{configuration_id}/modify/` | owner | `{ "description" }` — new draft when the current version was already reviewed |
| POST | `/api/v1/ingestion/apply/` | owner | optional `{ "asset_type": "ohlcv" \| "tick" }` — insert staged rows for that type |

Lifecycle: `draft` → owner import sets `needs_review` → owner `approve` / `reject`. Rejected/failed cannot be approved. After approve, PATCH or `modify` starts a **new** draft version. Another user's configuration is `404` on every write, including `compiled-config`. `apply` returns `409` when the requested asset type has no approved compiled rules; staged chunks stay.

Create:

```json
POST /api/v1/rules/
{
  "asset_type": "ohlcv",
  "description": "High must be at least low, and volume must be positive."
}
```

Schema discovery (`GET .../schema/?asset_type=ohlcv`) returns `schema_version` (currently 1), columns with types, operators with required fields.

Compiled document (owner import). Unknown fields rejected. No implicit coercion. Max 100 rules, 64 KiB.

```json
{
  "schema_version": 1,
  "asset_type": "ohlcv",
  "rules": [
    {
      "rule_id": "high_at_least_low",
      "column": "high",
      "operator": "greater_than_or_equal_column",
      "compare_column": "low",
      "severity": "error",
      "message": "High must be at least low."
    },
    {
      "rule_id": "positive_volume",
      "column": "volume",
      "operator": "greater_than",
      "value": 0,
      "severity": "error",
      "message": "Volume must be positive."
    }
  ]
}
```

Operators: `not_null`, `greater_than`, `greater_than_or_equal`, `less_than`, `greater_than_or_equal_column`, `less_than_or_equal_column`, `in_set`. Severities: `error`, `warning`.

OHLCV columns include `open,high,low,close,volume,trading_date,…`. Tick columns include `price,quantity,event_timestamp,…`. Use the schema endpoint rather than guessing.

Implementation map for a wrapper:

| Concern | Module |
| --- | --- |
| HTTP | `apps/validation_rules/views.py` |
| Allowed JSON | `schema.py`, `validators.py` |
| Lifecycle | `services.py` (`create_configuration`, `import_compiled_config`, `approve_configuration`, `reject_configuration`) |
| Ownership reads | `selectors.py` — `filter(user=user)` |
| Persistence | `UserValidationConfiguration`, `ValidationConfigurationVersion` |

All mutations are audited.

`GET /api/v1/ingestion/` lists each owned file with `filename`, `status`, `rule` (ingestion file rule: `id`, `name`, `data_type`), `validation_rules` (`configuration_id`, `asset_type`, `version`, `status`, `rules_count`, or `null`), `accepted_rows`, and `rejected_rows`. Status `awaiting_validation` means chunks are staged and rows are not inserted yet.

`is_new_rule` is not stored. FastAPI `/interpret/` returns it for that call: `true` when it compiled a new candidate, `false` when it reused an approved MySQL or Pinecone rule. Django already has `status` and `compiled_config` for that decision.

Streamlit chooses asset types from the staged files in the import (`DAILY_OHLCV` → `ohlcv`, `TICK_DATA` → `tick`). Only OHLCV files → ohlcv rules and ohlcv insert. Only tick files → tick only. Both file types → both, then one results table. Do not interpret or `apply` an asset type that was not staged.

Streamlit import modal (`features/FEATURE_0026.md`), after rules are approved or an existing approved rule is reused:

1. Keep the dialog open. Inside the **chat window only** (not over the whole popup), show a frontier-model loading badge: *"Saving rules..."* while `compiled-config` / `approve` / `ingestion/apply/` / FastAPI `/context/` finish.
2. Then show a table in that same dialog: **File**, **Status**, **Validation rules**, **Inserted rows** (`accepted_rows`), **Rejected rows** (`rejected_rows`).
3. Put a single **Close** button at the bottom center. The user closes the dialog; it does not close itself.

---

## 7. Auth the wrapper must use

| Method | Path | Auth |
| --- | --- | --- |
| POST | `/api/v1/auth/register/` | no; username, email, password, password_confirm |
| POST | `/api/v1/auth/login/` | no; username **or** email + password → `data.access` / `data.refresh` |
| POST | `/api/v1/auth/token/refresh/` | `{ "refresh" }` |
| GET | `/api/v1/auth/me/` | Bearer |
| POST | `/api/v1/auth/logout/` | Bearer + refresh to blacklist |

Liveness `GET /api/v1/health/` does **not** touch MySQL (Fargate django health uses this). Readiness `GET /api/v1/health/ready/` checks MySQL + Redis.

Nginx on Fargate: browser hits ALB `/` (Streamlit) or `/api/...` (Django). A wrapper on the public internet should call `http://<ALB_DNS>/api/v1/...`. A process **inside** the web task should call `http://127.0.0.1:8000/api/v1/...`.

---

## 8. How Fargate is shaped (deploy the wrapper here)

Do not create a new Express cluster. Attach to `market-data-cluster`.

| Service | Task family | Containers | Public |
| --- | --- | --- | --- |
| `market-data-web` | `market-data-web` | nginx + django + streamlit | ALB → **nginx:80** |
| `market-data-celery` | `market-data-celery` | celery-worker | none |

Same awsvpc task = localhost. Django `:8000`, Streamlit `:8501`, Nginx `:80`. Celery uses the **same** `market-data-web` image with a command override. That is why there are two ECR repos, not four.

JSON templates: `.aws/django-streamlit-task-def.json`, `.aws/celery-worker-task-def.json`.

Network that already works:

- Tasks in **private** subnets `subnet-083dfc79c2fb9ebb2` and `subnet-0ba81e138f69c529a`
- Public IP **off**
- SG `marketdata-ecs`
- NAT for ECR/CloudWatch/S3
- Redis/RabbitMQ `172.31.48.107` (start that EC2 first)
- RDS must be **Available** before register or migrate

### If the wrapper is HTTP (another Django/FastAPI process)

Preferred: **add a container to `market-data-web`** (same pattern as streamlit) and a new `location` in `nginx/nginx.conf`, rebuild **nginx** image, new task revision, force deploy. Talk to Django on `127.0.0.1:8000`.

Do not put the wrapper on a public subnet without NAT or public IP; ECR pull will time out.

### If the wrapper is only a Celery consumer / batch job

New task family **or** extra container on `market-data-celery`, same env as django (`DB_*`, `CACHE_URL`, `CELERY_BROKER_URL`). No ALB. Command must stay retry-safe; pass ids not DataFrames on the broker.

### If the wrapper is only a client of existing APIs

No new Fargate service. Use ALB `/api/v1/...` with JWT. Set `ENABLE_VALIDATION_RULES=true` on django if you need `/rules/`. Redeploy web after that env change.

### Deploy checklist (do not skip)

1. Images: `market-data-web:latest` and `market-data-nginx:latest` in ECR `eu-north-1` (confirm **Images**, not just the repo row).
2. New revision of the family you changed; env on **django** (and celery if workers need it).
3. Force new deployment; subnets stay private.
4. One-off `python manage.py migrate --noinput` on celery family if models changed.
5. Target health `/nginx-health`. Django health is not the ALB check.

Anti-patterns: Express Mode; a `market-data-nginx` **service**; Secrets Manager unless you accept the cost; AWS keys on the task; public subnets + public IP off; migrate inside every Gunicorn boot; a second Beat replica.

---

## 9. Neighbouring APIs a wrapper often needs

Not duplicated here; see `README.md`.

- Portfolios `/api/v1/portfolios/`
- Ingestion import `/api/v1/ingestion/files/import/`, then `POST /api/v1/ingestion/apply/` after approved rules exist
- Instruments `/api/v1/instruments/`
- Audit `/api/v1/audit/` (read-only)

Ingestion writes `DailyOHLCV` / `Trade`; aggregation and indicators will be empty until that data exists.
