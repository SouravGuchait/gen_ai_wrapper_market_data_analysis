# Self-Improvement & Engineering Learning Log

## 2026-12-11 05:00 IST — Keep the model switch in the env file

- **Timestamp:** 2026-12-11 05:00 IST
- **Feature/Task:** Remove the hardcoded OpenRouter defaults from `Settings` and Compose.
- **Problems Encountered:** `llm_provider`, `llm_model_id`, and `openrouter_base_url` had been given OpenRouter defaults in code. Those fields are the switch, so a code default would ignore the env choice whenever the variable is omitted.
- **Fixes Applied:** Restored the empty defaults. `.env.example` and `dev-ai.env` still name `openrouter` and `openrouter/free`.
- **Key Takeaways:** `config.py` declares the fields. The env file selects the provider and model.
- **Coding Standards Applied:** Model IDs and base URLs stay out of application defaults.
- **Maintenance Considerations:** An empty `LLM_PROVIDER` means the provider is not configured. Health does not require it.
- **Improvements Made:** Switching back to xAI is an env edit again.
- **Future Improvements:** None.

## 2026-12-11 04:55 IST — Default model placeholder is OpenRouter

- **Timestamp:** 2026-12-11 04:55 IST
- **Feature/Task:** Make the unset model placeholder OpenRouter `openrouter/free` in code, not only in the local env file.
- **Problems Encountered:** Settings, Compose, and the notebook still defaulted the chat client to the xAI `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL_ID` placeholders.
- **Fixes Applied:** `Settings.llm_provider` defaults to `openrouter`, `llm_model_id` to `openrouter/free`, and `openrouter_base_url` to `https://openrouter.ai/api/v1`. Compose uses the same fallbacks. The notebook client uses the OpenRouter key and base URL.
- **Key Takeaways:** An empty Compose value overrides a Pydantic default, so the fallback has to be in the Compose substitution as well.
- **Coding Standards Applied:** Defaults stay concrete. The API key is still read from the env file and is not hardcoded.
- **Maintenance Considerations:** Setting `LLM_PROVIDER=xai` still selects the xAI key and base URL.
- **Improvements Made:** A process with no model id now calls OpenRouter `openrouter/free`.
- **Future Improvements:** None.

## 2026-12-11 04:40 IST — Switch chat from Grok to OpenRouter

- **Timestamp:** 2026-12-11 04:40 IST
- **Feature/Task:** Stop using `grok-4.7` and send chat through OpenRouter `openrouter/free` with reasoning enabled.
- **Problems Encountered:** `dev-ai.env` still set `LLM_PROVIDER=xai` and `LLM_MODEL_ID=grok-4.7`. The OpenRouter key and base URL were already present, but calls did not send `reasoning.enabled`.
- **Fixes Applied:** Local env now selects OpenRouter and `openrouter/free`. The LangChain client sets `extra_body` reasoning only for that provider. `.env.example` and the README match that default.
- **Key Takeaways:** The API key stays in `~/.config/env_vars/dev-ai.env`. Chat still has no stored history, so there is no prior `reasoning_details` payload to send back.
- **Coding Standards Applied:** One provider factory, typed extra body, mocked provider tests, no secrets in the repo.
- **Maintenance Considerations:** xAI remains a selectable provider. OpenRouter reasoning applies to chat, structured output, and tool calls on that client.
- **Improvements Made:** Local runs use the OpenRouter key that was already in the env file.
- **Future Improvements:** A conversation store would be required before assistant `reasoning_details` can be passed back on a later turn.

## 2026-12-11 03:50 IST — Append the AI high-level design

- **Timestamp:** 2026-12-11 03:50 IST
- **Feature/Task:** Saved the platform high-level design as `docs/mda-ai-assisted-hld.png` and appended the rule-interpreter and assistant paths.
- **Problems Encountered:** The chat diagram could not be copied. The earlier draft also left out how a validation rule is compiled before a file is ingested.
- **Fixes Applied:** Kept sections 1–6 as the existing clients, API, metrics, Celery, MySQL, and observability design. Added section 7 for the draft rule graph and section 8 for LangGraph, RAG, Django analytics calls, Redis, and the read-only MySQL fallback.
- **Key Takeaways:** Interpretation returns a compiled draft. It does not approve the rule, index it, or write PriceRecord rows. Ingestion still uses its own checks.
- **Coding Standards Applied:** Diagram only. No service code changed.
- **Maintenance Considerations:** Regenerate the PNG if the rule graph or the cache routes change.
- **Improvements Made:** The design file is in the repo, so it can be copied without a screenshot of the chat.
- **Future Improvements:** None.

## 2026-12-10 23:14 IST — Remove the Gradio playground

- **Timestamp:** 2026-12-10 23:14 IST
- **Feature/Task:** Removed the local Gradio playground after the FastAPI service was deployed.
- **Problems Encountered:** The playground, its Compose profile, and `app/tests/unit/test_playground.py` were still in the tree after they stopped being used.
- **Fixes Applied:** Deleted `app/playground/gradio_app.py` and `app/tests/unit/test_playground.py`. Dropped the `gradio` pin, the Compose `playground` service, and the `GRADIO_*` example variables.
- **Key Takeaways:** Chat and analytics stay on the FastAPI routes. A local UI is not required once the service is deployed.
- **Coding Standards Applied:** No service behavior changed. Docs that described the current playground were updated; older log entries were left as history.
- **Maintenance Considerations:** `requirements.txt` and `pyproject.toml` no longer install Gradio. Rebuild the image so an existing environment drops the unused package.
- **Improvements Made:** The deployed service no longer carries a second HTTP client UI or tests that only covered it.
- **Future Improvements:** None.

## 2026-11-30 02:30 IST — Allowlist RETRIEVAL_AND_CACHE.md

- **Timestamp:** 2026-11-30 02:30 IST
- **Feature/Task:** Added `docs/RETRIEVAL_AND_CACHE.md` to the RAG ingest allowlist and public titles.
- **Problems Encountered:** The settings default used a comma between two string literals, so `rag_approved_sources` became a tuple and Pydantic rejected it.
- **Fixes Applied:** Joined the paths into one comma-separated string. Wired loader id `retrieval-and-cache`, public title `Retrieval and cache`, Compose/`.env.example`, and two evaluation questions.
- **Key Takeaways:** Adjacent string literals in a tuple must stay one `str` for Pydantic settings. Compose `${RAG_APPROVED_SOURCES:-...}` is ignored when the env file already sets the variable.
- **Coding Standards Applied:** Typed settings string, known-id map, unit coverage for the default list.
- **Maintenance Considerations:** Update `RAG_APPROVED_SOURCES` in `dev-ai.env` and re-run ingest after adding a Markdown source.
- **Improvements Made:** Hybrid retrieval / Redis cache notes can be ingested and cited as `Retrieval and cache`.
- **Future Improvements:** None.

## 2026-11-30 02:22 IST — Drop internal docs from RAG allowlist

- **Timestamp:** 2026-11-30 02:22 IST
- **Feature/Task:** Removed `docs/DJANGO_BACKEND_CONTEXT.md` and `docs/CODING_STANDARDS.md` from the RAG ingest allowlist.
- **Problems Encountered:** Those paths were still in `RAG_APPROVED_SOURCES` after their public titles were dropped, so ingest could still index them.
- **Fixes Applied:** Dropped them from settings defaults, Compose, `.env.example`, `dev-ai.env`, and loader known IDs.
- **Key Takeaways:** Public-title removal is not enough; the allowlist is what gets upserted to Pinecone.
- **Coding Standards Applied:** Mapping and config-only change.
- **Maintenance Considerations:** Vectors already upserted under those document ids stay in the index until deleted.
- **Improvements Made:** Ingest will no longer load those two files.
- **Future Improvements:** Delete stale `django-backend-context` / `docs-coding_standards` vectors if they were ingested.

## 2026-11-30 02:20 IST — Drop internal-doc public titles

- **Timestamp:** 2026-11-30 02:20 IST
- **Feature/Task:** Removed public titles for `docs/DJANGO_BACKEND_CONTEXT.md` and `docs/CODING_STANDARDS.md`.
- **Problems Encountered:** Those files are internal engineering docs, not user-facing knowledge titles.
- **Fixes Applied:** They now map to the generic `Approved documentation` label if retrieved.
- **Key Takeaways:** Public titles should only cover product/architecture docs users are meant to hear about.
- **Coding Standards Applied:** Mapping-only change; existing fallback path covered by unit tests.
- **Maintenance Considerations:** Ingest still uses `RAG_APPROVED_SOURCES`. Changing a public title does not require re-ingest.
- **Improvements Made:** Guardrail title map no longer names backend-context or coding-standards docs.
- **Future Improvements:** Consider dropping those two files from `RAG_APPROVED_SOURCES` if they should not be retrieved at all.

## 2026-11-30 02:20 IST — RAG disclosure guardrail

- **Timestamp:** 2026-11-30 02:20 IST
- **Feature/Task:** Blocked RAG questions that ask for source code or credentials, and stopped returning repository paths or secret material on retrieve, query, and evaluate.
- **Problems Encountered:** Evaluation cases and chunk metadata used ingest paths such as `docs/ARCHITECTURE.md`. The grounded prompt previously asked the model to cite file names. Approved docs also include a proposed `app/` tree.
- **Fixes Applied:** `RagDisclosureGuardrail` inspects queries before retrieval, maps sources to public titles, redacts secret patterns and repo paths from chunk text and answers, and maps blocked questions to HTTP 400. Ingest secret scanning now shares `secret_scan.py`. Prompt version is `grounded_rag_v2`.
- **Key Takeaways:** Internal ingest paths can stay on evaluation cases for scoring. HTTP clients should only see public titles. Do not log the blocked query text.
- **Coding Standards Applied:** Cohesive guardrail class, no `Any` / `cast` / `# type: ignore`, ruff complexity limits, mocked HTTP tests.
- **Maintenance Considerations:** Add a public title when a new allowlisted Markdown file is ingested. Full Feature 003B jailbreak/homoglyph coverage is still separate.
- **Improvements Made:** `/api/v1/rag/retrieve/`, `/query/`, and `/evaluate/` no longer expose repo paths or key material to callers.
- **Future Improvements:** Reuse this guardrail on chat once Feature 003B lands.

## 2026-11-30 01:53 IST — Feature 006 Pinecone RAG

- **Timestamp:** 2026-11-30 01:53 IST
- **Feature/Task:** Added allowlisted Markdown ingestion, heading-aware chunking, Pinecone Inference dense/sparse embeddings, hybrid retrieval with RRF, grounded RAG answers, and mocked tests.
- **Problems Encountered:** The existing `market-data-knowledge` index is dense, 1024-dim, cosine. Pinecone hybrid score mixing wants dotproduct; this feature fuses two ranked lists with RRF instead of mixing raw scores. Django `/api/v1/auth/me/` staff flags were not previously modeled.
- **Fixes Applied:** Embedding provider and model IDs come from environment variables. Dimension mismatches fail before upsert. Document updates embed first, then upsert, then drop stale ids. Retrieved chunks are tagged untrusted in `grounded_rag_v1`.
- **Key Takeaways:** Do not ingest `features/`, secrets, or SQL. Do not treat vector search as the source of truth for market records. LangSmith traces retrieval and grounded answers when `LANGSMITH_TRACING` is enabled; JWT and API keys stay out of logs.
- **Coding Standards Applied:** Flat Python 3.12, Pydantic models, no `Any` / `cast` / `type: ignore`, ruff complexity limits, mocked Pinecone and embeddings in the standard suite.
- **Maintenance Considerations:** If the embedding model dimension changes, recreate or retarget the index. Evaluation HTTP is staff-only and needs `is_staff` on `/auth/me/`. Reranking was not added.
- **Improvements Made:** `POST /api/v1/rag/retrieve/`, `/query/`, `/evaluate/`, and `python -m app.retrieval.ingest`.
- **Future Improvements:** Optional reranker after measuring baseline recall. Confirm Django staff fields against the live OpenAPI schema.

## 2026-11-30 20:15 UTC — README package inventory

- **Timestamp:** 2026-11-30 20:15 UTC
- **Feature/Task:** Listed direct `requirements.txt` and `requirements-dev.txt` packages at the end of `README.md`, with the version installed in `.venv`.
- **Problems Encountered:** Several pinned packages are not installed in this virtualenv. Recording only `pip freeze` would hide that, and recording only the pin would hide the resolved version.
- **Fixes Applied:** The README table shows the installed version when `.venv/bin/pip freeze` contained it, and a dash when it did not. `requirements.txt` now pins those installed runtime packages to the same versions. `pandas` is `3.1.1` and `python-dateutil` is `4.0.0`, both above the old upper bounds.
- **Key Takeaways:** `requirements.txt` is the image install set. `pyproject.toml` still installs a smaller runtime set.
- **Coding Standards Applied:** No application code changed. Versions were copied from the local virtualenv, not guessed.
- **Maintenance Considerations:** Re-check the table after `pip install -r requirements.txt` because many pins are still absent.
- **Improvements Made:** The install commands and the package list sit together at the end of the README.
- **Future Improvements:** None for this inventory.

## 2026-11-29 16:40 UTC — Black and isort replace Ruff format

- **Timestamp:** 2026-11-29 16:40 UTC
- **Feature/Task:** Removed `ruff format` from the pre-commit hook and CI. Black 26.10.1 and isort 9.0.2 now own formatting and import order, including the commit hook.
- **Problems Encountered:** Ruff still selected the `I` (isort) lint rule, which would disagree with the standalone isort run.
- **Fixes Applied:** Dropped the `I` selector and `[lint.isort]` from `ruff.toml`. Added Black and isort settings at line length 100, matching the previous Ruff width. Pre-commit and CI run both tools in check-only mode.
- **Key Takeaways:** Ruff still lints. It no longer formats. Import order belongs to isort with `profile = "black"`.
- **Coding Standards Applied:** No application behavior changed. Dev dependencies are pinned in `pyproject.toml` and `requirements-dev.txt`.
- **Maintenance Considerations:** The hook revisions are git tags `26.10.1` (Black) and `9.0.2` (isort). basedpyright still runs from `.venv/bin/basedpyright`.
- **Improvements Made:** Commit-time checks match CI: `ruff check`, `black --check`, `isort --check-only`, basedpyright.
- **Future Improvements:** Reinstall the hook with `pre-commit install` on machines that already had the old config.

## 2026-11-21 00:40 UTC — Feature 003.1 LangChain provider abstraction

- **Timestamp:** 2026-11-21 00:40 UTC
- **Feature/Task:** Replaced the direct OpenAI SDK chat call with one LangChain `ChatOpenAI` client for xAI and OpenRouter, added versioned prompts, Pydantic structured output, the authenticated chat response, and a local Gradio client.
- **Problems Encountered:** `langchain-openai` 1.8 required OpenAI 2.x, whose errors use `httpx2` rather than `httpx`. `ChatOpenAI` is a Pydantic model, so patching `ainvoke` on an instance fails. The typed constructor has no `max_tokens` parameter even though the field exists. Ruff allows only three returns in the error mapper. A class-level mock receives `self` as the first argument.
- **Fixes Applied:** Pinned `openai>=2.45,<4`. Tests patch `ChatOpenAI.ainvoke` and build OpenAI errors with `httpx2`. The factory assigns `max_tokens` after construction. Status mapping uses one return. The chat test's fake invoke accepts the model instance.
- **Key Takeaways:** Keep one provider class. Do not store conversations until ownership and storage are specified. Invalid structured output is not a transient error. The playground must call FastAPI and must not hold provider credentials.
- **Coding Standards Applied:** Flat Python 3.12, Pydantic models, no `Any` / `cast` / `type: ignore`, prompt text outside the route, and mocked provider calls.
- **Maintenance Considerations:** `LLM_MAX_RETRIES` still applies only to timeout, rate limit, and availability failures. Chat success uses `"errors": null`; the existing LLM test envelope still uses `"errors": []`. Gradio is behind the Compose `playground` profile and is published on `127.0.0.1:7860`.
- **Improvements Made:** Prompt versions are explicit. Token counts, provider, model, latency, and error type are logged without the prompt or credentials. User identity still comes from Django `/api/v1/auth/me/`.
- **Future Improvements:** Bedrock is not wired. There is no conversation store. The `langchain` distribution pulls LangGraph transitively; this feature does not import it.

## 2026-11-20 18:30 UTC — Install the Git pre-commit hook

- **Timestamp:** 2026-11-20 18:30 UTC
- **Feature/Task:** Installed an executable Git `pre-commit` hook so commits run `ruff check`, `ruff format --check`, and basedpyright. Feature 004 was not started.
- **Problems Encountered:** `.git/hooks/pre-commit` did not exist, and `pre-commit` was not installed. `ruff-format` was configured with `--fix`, which `ruff format` does not accept.
- **Fixes Applied:** Added `pre-commit` to the dev dependencies, removed the invalid formatter argument, and ran `pre-commit install`.
- **Key Takeaways:** The sample hook in `.git/hooks` does not run project checks. `pre-commit install` is what creates the executable hook from `.pre-commit-config.yaml`.
- **Coding Standards Applied:** No application Python was changed.
- **Maintenance Considerations:** basedpyright is invoked from `.venv/bin/basedpyright`, so the virtualenv must exist before a commit. The first `ruff` hook run downloads the pinned `ruff-pre-commit` revision.
- **Improvements Made:** Commit-time checks now match the CI lint, format, and type commands.
- **Future Improvements:** None for this hook.

## 2026-11-20 15:56 UTC — Feature 003 direct LLM provider integration

- **Timestamp:** 2026-11-20 15:56 UTC
- **Feature/Task:** Added a configuration-selected xAI and OpenRouter client through the official OpenAI SDK, a protected `POST /api/v1/llm/test` endpoint, normalized responses, and mocked tests.
- **Problems Encountered:** A `Protocol` method with a docstring was type-checked as returning `None`. A second `TestClient` reused the Django client after the first lifespan had closed it. Ruff rejected literal HTTP status comparisons and a provider-selection helper that always raised. Writing `~/.config/env_vars/dev-ai.env` needed approval because that file holds secrets.
- **Fixes Applied:** Protocol methods use an ellipsis body. The API failure test sends both provider errors through one test client. Status checks use `HTTPStatus`, and unsupported providers raise directly from the selection function. Local env names were appended without printing values. The untracked notebook is excluded from ruff and basedpyright so a scratch file does not fail the service checks.
- **Key Takeaways:** Keep the SDK exception, its message, and its request out of logs and API bodies. Select the API key from the provider name so an unused provider's key is not sent. Do not fail application startup when the LLM settings are incomplete; health must stay independent of the provider.
- **Coding Standards Applied:** Python 3.12, Pydantic settings, thin route, service-layer orchestration, `collections.abc` callables, no `Any` / `cast` / `type: ignore`, ruff complexity limits, and mocked external calls.
- **Maintenance Considerations:** `LLM_MAX_RETRIES` must stay limited to transient failures. `ProviderConfig.__repr__` and `OpenAICompatibleProvider.__repr__` must not include the API key. The in-process rate limiter is not shared across workers. OpenRouter attribution headers must stay optional.
- **Improvements Made:** One provider class serves both OpenAI-compatible APIs. Credentials, prompts, and bearer tokens are kept out of the normalized error text and the log line. Token usage stays optional when the provider omits it.
- **Future Improvements:** The local limit will not coordinate multiple processes. Django audit remains a log of the user id from `/api/v1/auth/me/` because the documented audit API is read-only. Live provider calls are still outside the default test suite. `OPENROUTER_API_KEY` is blank until an OpenRouter key is placed in the local env file.

## 2026-11-20 17:40 UTC — Refactor to the updated coding standards

- **Timestamp:** 2026-11-20 17:40 UTC
- **Feature/Task:** Refactored the Feature 003 LLM path to match the updated `AGENTS.md` and `docs/CODING_STANDARDS.md`.
- **Problems Encountered:** The service parsed `/api/v1/auth/me/` as `dict[str, object]` and then dug for `id`. Logging, duration, and token formatting were split into one-use helpers. Provider construction accepted optional client and sleeper arguments and then branched on `None`. A partial edit had also turned token-count checks into identity comparisons against the `str` type.
- **Fixes Applied:** Auth responses validate as `DjangoAuthMe`. `run_llm_test` logs in place. `OpenAICompatibleProvider` requires its client and sleeper. `RateLimiter.allow` requires the timestamp. Missing provider usage is stored as `0`. Successful envelopes use `"errors": []`.
- **Key Takeaways:** Optional `None` stays only where the API contract needs a missing payload. External JSON gets a Pydantic model before business code reads it. One-use helpers belong in the caller.
- **Coding Standards Applied:** Flat Python 3.12, no `Any` / `cast` / `type: ignore`, no untyped dict digging, no inline `if/else` expressions, and ruff limits without running `ruff format`.
- **Maintenance Considerations:** Keep `ProviderConfig.__repr__` free of the API key. Do not reintroduce a dict walker for the Django user id. `data: null` on a failed LLM envelope means there is no payload.
- **Improvements Made:** One typed auth model, one provider constructor, and one request function own the LLM test flow.
- **Future Improvements:** None identified beyond the limits already recorded for Feature 003.
