from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RagQueryRequest(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=4000)
    document_type: str = Field(default="", max_length=64)

    @field_validator("message")
    @classmethod
    def reject_blank_message(cls, value: str) -> str:
        if value.strip() == "":
            raise ValueError("message must contain non-whitespace characters")
        return value

    @field_validator("document_type")
    @classmethod
    def normalize_document_type(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if cleaned == "":
            return ""
        if not cleaned.replace("-", "").isalnum():
            raise ValueError("document_type must be alphanumeric")
        return cleaned


class RagChunkData(BaseModel):
    document_id: str
    chunk_id: str
    source: str
    section: str
    content: str
    score: float
    dense_rank: int
    sparse_rank: int
    fused_rank: int
    heading_path: str = ""
    document_type: str = ""
    access_scope: str = ""


class RagRetrieveData(BaseModel):
    chunks: list[RagChunkData] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)


class RagAnswerData(BaseModel):
    response: str
    sources: list[str] = Field(default_factory=list)
    chunks: list[RagChunkData] = Field(default_factory=list)
    provider: str = ""
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class RagRetrieveEnvelope(BaseModel):
    success: bool
    data: RagRetrieveData | None = None
    errors: list[str] | None = None


class RagAnswerEnvelope(BaseModel):
    success: bool
    data: RagAnswerData | None = None
    errors: list[str] | None = None


class RagEvaluationItem(BaseModel):
    question: str
    expected_source: str
    retrieved_sources: list[str] = Field(default_factory=list)
    matched: bool = False


class RagEvaluationData(BaseModel):
    results: list[RagEvaluationItem] = Field(default_factory=list)


class RagEvaluationEnvelope(BaseModel):
    success: bool
    data: RagEvaluationData | None = None
    errors: list[str] | None = None
