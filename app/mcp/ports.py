from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel

from app.llm.schemas import GenerationConfig, LLMResponse
from app.schemas.analytics import AnalyticsAnswer
from app.schemas.mysql import QueryPage


@dataclass(frozen=True)
class FallbackRequest:
    message: str
    config: GenerationConfig
    conversation_id: str
    request_id: str
    user_id: str


class MysqlAnalyticsFallback(Protocol):
    async def propose(self, request: FallbackRequest) -> AnalyticsAnswer: ...


class SqlCompiler(Protocol):
    async def generate(
        self,
        *,
        system_message: str,
        user_message: str,
        config: GenerationConfig,
    ) -> LLMResponse: ...

    async def generate_structured[T: BaseModel](
        self,
        *,
        system_message: str,
        user_message: str,
        config: GenerationConfig,
        schema: type[T],
    ) -> T: ...


class MysqlQueryClient(Protocol):
    async def mysql_query(self, query: str, params: list[str]) -> QueryPage: ...
