from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.security import HTTPBearer

from app.api.dependencies import (
    RagQueryBundle,
    get_current_django_user,
    get_rag_query_bundle,
    get_retrieval_resources,
    require_django_staff,
)
from app.core.config import get_settings
from app.core.request_id import read_request_id
from app.llm.model_config import generation_config
from app.retrieval.access import PUBLIC_SCOPE, STAFF_SCOPE
from app.retrieval.evaluation import EVALUATION_CASES
from app.retrieval.factory import RetrievalResources
from app.retrieval.guardrail import RagDisclosureGuardrail
from app.retrieval.schemas import RetrievalRequest, RetrievedChunk
from app.retrieval.service import RagAnswerConfig, RagAnswerService, unique_sources
from app.schemas.django_user import DjangoAuthMe
from app.schemas.rag import (
    RagAnswerData,
    RagAnswerEnvelope,
    RagChunkData,
    RagEvaluationData,
    RagEvaluationEnvelope,
    RagEvaluationItem,
    RagQueryRequest,
    RagRetrieveData,
    RagRetrieveEnvelope,
)
from app.services.llm_service import audit_user_id

_bearer_scheme = HTTPBearer(auto_error=False)
router = APIRouter(
    prefix="/rag",
    tags=["rag"],
    dependencies=[Depends(_bearer_scheme)],
)
_GUARDRAIL = RagDisclosureGuardrail()


@router.post("/retrieve/", response_model=RagRetrieveEnvelope)
async def retrieve_chunks(
    payload: RagQueryRequest,
    request: Request,
    user: Annotated[DjangoAuthMe, Depends(get_current_django_user)],
    resources: Annotated[RetrievalResources, Depends(get_retrieval_resources)],
) -> RagRetrieveEnvelope:
    _GUARDRAIL.inspect_query(payload.message, read_request_id(request), audit_user_id(user))
    chunks = _GUARDRAIL.sanitize_chunks(
        await resources.retriever.retrieve(_retrieval_request(payload, request, user))
    )
    return RagRetrieveEnvelope(
        success=True,
        data=RagRetrieveData(
            chunks=[_chunk_data(chunk) for chunk in chunks],
            sources=list(unique_sources(chunks)),
        ),
    )


@router.post("/query/", response_model=RagAnswerEnvelope)
async def query_knowledge(
    payload: RagQueryRequest,
    request: Request,
    bundle: Annotated[RagQueryBundle, Depends(get_rag_query_bundle)],
) -> RagAnswerEnvelope:
    settings = get_settings()
    service = RagAnswerService(
        bundle.resources.retriever,
        bundle.provider,
        bundle.limiter,
        RagAnswerConfig(
            generation=generation_config(settings),
            maximum_context_tokens=settings.rag_maximum_context_tokens,
            encoding_name=settings.rag_token_encoding,
        ),
    )
    answer = await service.answer(_retrieval_request(payload, request, bundle.user))
    return RagAnswerEnvelope(
        success=True,
        data=RagAnswerData(
            response=answer.text,
            sources=list(answer.sources),
            chunks=[_chunk_data(chunk) for chunk in answer.chunks],
            provider=answer.provider,
            model=answer.model,
            input_tokens=answer.input_tokens,
            output_tokens=answer.output_tokens,
            total_tokens=answer.total_tokens,
        ),
    )


@router.post("/evaluate/", response_model=RagEvaluationEnvelope)
async def evaluate_retrieval(
    request: Request,
    user: Annotated[DjangoAuthMe, Depends(require_django_staff)],
    resources: Annotated[RetrievalResources, Depends(get_retrieval_resources)],
) -> RagEvaluationEnvelope:
    results = await _evaluate_cases(resources, read_request_id(request), audit_user_id(user))
    return RagEvaluationEnvelope(success=True, data=RagEvaluationData(results=results))


async def _evaluate_cases(
    resources: RetrievalResources,
    request_id: str,
    user_id: str,
) -> list[RagEvaluationItem]:
    results: list[RagEvaluationItem] = []
    for case in EVALUATION_CASES:
        chunks = await resources.retriever.retrieve(
            RetrievalRequest(
                query=case.question,
                access_scope=STAFF_SCOPE,
                request_id=request_id,
                user_id=user_id,
            )
        )
        sources = list(unique_sources(chunks))
        results.append(
            RagEvaluationItem(
                question=case.question,
                expected_source=_GUARDRAIL.public_source(case.expected_source),
                retrieved_sources=[_GUARDRAIL.public_source(item) for item in sources],
                matched=case.expected_source in sources,
            )
        )
    return results


def _retrieval_request(
    payload: RagQueryRequest,
    request: Request,
    user: DjangoAuthMe,
) -> RetrievalRequest:
    scope = STAFF_SCOPE if user.has_staff_access() else PUBLIC_SCOPE
    return RetrievalRequest(
        query=payload.message,
        access_scope=scope,
        request_id=read_request_id(request),
        user_id=audit_user_id(user),
        document_type=payload.document_type,
    )


def _chunk_data(chunk: RetrievedChunk) -> RagChunkData:
    return RagChunkData(
        document_id=chunk.document_id,
        chunk_id=chunk.chunk_id,
        source=chunk.source,
        section=chunk.section,
        content=chunk.content,
        score=chunk.score,
        dense_rank=chunk.dense_rank,
        sparse_rank=chunk.sparse_rank,
        fused_rank=chunk.fused_rank,
        heading_path=chunk.metadata.heading_path,
        document_type=chunk.metadata.document_type,
        access_scope=chunk.metadata.access_scope,
    )
