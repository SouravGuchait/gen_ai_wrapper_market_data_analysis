from typing import Literal

from pydantic import BaseModel


class RuleContextResponse(BaseModel):
    configuration_id: str
    version: int
    asset_type: str
    index_name: str
    status: Literal["indexed", "skipped"]
