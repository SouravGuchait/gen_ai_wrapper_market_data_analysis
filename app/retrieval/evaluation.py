from app.retrieval.schemas import EvaluationCase

# expected_source is the internal ingest path for retrieval scoring only.
# HTTP responses must map it through RagDisclosureGuardrail.public_source.

EVALUATION_CASES: tuple[EvaluationCase, ...] = (
    EvaluationCase(
        question="How does the validation rule approval workflow work?",
        expected_document_id="genai-api-fargate-context",
        expected_source="rag_docs/GENAI_API_AND_FARGATE_CONTEXT.md",
    ),
    EvaluationCase(
        question="How does Django communicate with FastAPI?",
        expected_document_id="genai-api-fargate-context",
        expected_source="rag_docs/GENAI_API_AND_FARGATE_CONTEXT.md",
    ),
    EvaluationCase(
        question="Where is Redis used?",
        expected_document_id="genai-api-fargate-context",
        expected_source="rag_docs/GENAI_API_AND_FARGATE_CONTEXT.md",
    ),
    EvaluationCase(
        question="How does the application deploy to ECS?",
        expected_document_id="genai-api-fargate-context",
        expected_source="rag_docs/GENAI_API_AND_FARGATE_CONTEXT.md",
    ),
    EvaluationCase(
        question="What is the difference between a draft and an approved rule?",
        expected_document_id="genai-api-fargate-context",
        expected_source="rag_docs/GENAI_API_AND_FARGATE_CONTEXT.md",
    ),
    EvaluationCase(
        question="Which API handles dataset validation?",
        expected_document_id="genai-api-fargate-context",
        expected_source="rag_docs/GENAI_API_AND_FARGATE_CONTEXT.md",
    ),
    EvaluationCase(
        question="What does FastAPI own versus Django in this architecture?",
        expected_document_id="architecture",
        expected_source="rag_docs/ARCHITECTURE.md",
    ),
    EvaluationCase(
        question="How does hybrid retrieval combine dense and sparse search?",
        expected_document_id="retrieval-and-cache",
        expected_source="rag_docs/RETRIEVAL_AND_CACHE.md",
    ),
    EvaluationCase(
        question="How should Redis cache keys be scoped?",
        expected_document_id="retrieval-and-cache",
        expected_source="rag_docs/RETRIEVAL_AND_CACHE.md",
    ),
    EvaluationCase(
        question="Which endpoint returns the current user's profile?",
        expected_document_id="market-data-context",
        expected_source="rag_docs/MARKET_DATA_CONTEXT.md",
    ),
    EvaluationCase(
        question="How do users log in to the market data platform?",
        expected_document_id="market-data-context",
        expected_source="rag_docs/MARKET_DATA_CONTEXT.md",
    ),
    EvaluationCase(
        question="What is the difference between a draft and an approved validation rule?",
        expected_document_id="validation-rule-guide",
        expected_source="rag_docs/VALIDATION_RULE_GUIDE.md",
    ),
    EvaluationCase(
        question="Do daily returns use imported daily bars or trade candles?",
        expected_document_id="analytics-business-logic",
        expected_source="rag_docs/ANALYTICS_BUSINESS_LOGIC.md",
    ),
    EvaluationCase(
        question="What should the assistant do if analytics is requested but the file is still in the ingestion queue?",
        expected_document_id="user-analytics-guidance",
        expected_source="rag_docs/USER_ANALYTICS_GUIDANCE.md",
    ),
)
