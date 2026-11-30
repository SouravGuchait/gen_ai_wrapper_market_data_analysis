# FastAPI AI Wrapper Project

## Objective

Create an independent AI service that integrates with the existing Django
Market Data Analysis platform.

docs/genai_architecture.png - project architecture diagram.

## Initial flow
1. Natural-language validation rule interpretation.
2. Validation rule clarification and ambiguity detection.
3. Approval, rejection and retry workflow integration.
4. AI Assistance for general questions about the market-data platform.
5. Filesystem MCP access to approved documentation.
6. Read-only MySQL MCP fallback for analytical questions.
7. RAG using Pinecone.
8. Hybrid retrieval using lexical and vector retrieval.
9. Redis caching for token and latency optimization.
10. LangGraph workflow orchestration.
11. LangSmith observability.
12. Gradio interface for independent testing.
13. Production deployment on AWS ECS Fargate.
14. AWS Bedrock provider integration at deployment stage.
Feature 001 builds only the FastAPI foundation and integration boundary. It does not add chat or an LLM.

## Later, separately approved features
## System Ownership

### Django owns

- Authentication
- Users and permissions
- File uploads
- File metadata
- Validation rule records
- Validation rule versions
- Rule approvals
- Approval/rejection status
- Retry requests
- Validation job execution
- Financial data
- Analytical API endpoints
- Audit history

### FastAPI owns

- AI API endpoints
- LLM interaction
- Rule interpretation
- Structured AI output
- Ambiguity detection
- AI Assistance
- Retrieval orchestration
- MCP orchestration
- Prompt management
- AI request logging
- AI caching

Do not add these during Feature 001.

### FastAPI must not

- Directly modify Django-owned business tables
- Execute generated Python
- Execute arbitrary SQL
- Automatically approve financial validation rules
- Modify production financial records through MCP
- Bypass Django authentication or authorization

## Initial LLM Providers

Support OpenAI-compatible SDK integrations:

- xAI
- OpenRouter

AWS Bedrock will be added later.

## Required Development Behavior

The developer manually runs commands.

The coding agent must:

- Show commands before asking the developer to run them.
- Explain commands.
- Never assume commands succeeded.
- Never automatically provision AWS infrastructure.
- Never expose secrets in logs.
- Never commit .env files.
- Use feature branches.
- Add tests with every feature.

## Authority and security
Django owns user authorization, canonical market data, and analytics calculations. FastAPI must not independently calculate returns, moving averages, volatility, or drawdown. Do not bypass owner-scoped access. Use server-side credentials, HTTP timeouts, bounded responses, and redacted logs. Future MySQL MCP must use a dedicated read-only account and allowlisted operations, never unrestricted SQL execution.

## Proposed folder structure
app/
├── main.py
├── api/
│   ├── routes/
│   │   ├── health.py
│   │   ├── rules.py
│   │   └── assistance.py
│   └── dependencies.py
│
├── core/
│   ├── config.py
│   ├── logging.py
│   └── security.py
│
├── providers/
│   ├── base.py
│   ├── xai.py
│   ├── openrouter.py
│   └── bedrock.py
│
├── services/
│   ├── rule_interpreter.py
│   ├── assistance_service.py
│   ├── retrieval_service.py
│   └── caching_service.py
│
├── workflows/
│   ├── rule_workflow.py
│   └── assistance_workflow.py
│
├── schemas/
│   ├── rule_schemas.py
│   └── assistance_schemas.py
│
├── mcp/
│   ├── filesystem_client.py
│   └── mysql_client.py
│
└── tests/
