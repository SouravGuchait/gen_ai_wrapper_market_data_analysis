from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from app.rules.schemas import ApprovedRuleVector, OwnedRule, RuleSearchHit, RuleSearchQuery


class ApprovedRuleReader(Protocol):
    async def read(self, configuration_id: str, authorization: str) -> OwnedRule: ...


class DenseEmbedder(Protocol):
    async def embed_dense(self, texts: Sequence[str], input_type: str) -> list[list[float]]: ...


class RuleVectorStore(Protocol):
    async def assert_dimension(self) -> None: ...

    async def upsert_rule(self, record: ApprovedRuleVector) -> None: ...

    async def query_rules(
        self, vector: list[float], query: RuleSearchQuery
    ) -> list[RuleSearchHit]: ...


class AsyncCloser(Protocol):
    async def close(self) -> None: ...


@dataclass
class RuleRuntime:
    embedder: DenseEmbedder
    store: RuleVectorStore
    index_name: str
    dimensions: int
    closers: tuple[AsyncCloser, ...] = ()

    async def aclose(self) -> None:
        for closer in self.closers:
            await closer.close()
