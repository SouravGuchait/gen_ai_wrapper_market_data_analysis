from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ChatRequest(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = Field(default=None, max_length=128)

    @field_validator("message")
    @classmethod
    def reject_blank_message(cls, value: str) -> str:
        if value.strip() == "":
            raise ValueError("message must contain non-whitespace characters")
        return value

    @field_validator("conversation_id")
    @classmethod
    def blank_conversation_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if cleaned == "":
            return None
        return cleaned


class ChatData(BaseModel):
    conversation_id: str | None = None
    response: str
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class ChatEnvelope(BaseModel):
    success: bool
    data: ChatData | None = None
    errors: list[str] | None = None
