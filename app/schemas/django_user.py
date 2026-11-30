from typing import Annotated, ClassVar

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator


def coerce_user_id(value: object) -> str:
    cleaned = ""
    if isinstance(value, int) and not isinstance(value, bool):
        cleaned = str(value)
    elif isinstance(value, str):
        cleaned = value.strip()
    return cleaned


UserId = Annotated[str, BeforeValidator(coerce_user_id)]


class DjangoUserData(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    id: UserId = ""
    is_staff: bool = False
    is_superuser: bool = False


class DjangoAuthMe(BaseModel):
    """User payload from Django GET /api/v1/auth/me/."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    id: UserId = ""
    is_staff: bool = False
    is_superuser: bool = False
    data: DjangoUserData = Field(default_factory=DjangoUserData)

    def has_staff_access(self) -> bool:
        return self.is_staff or self.is_superuser or self.data.is_staff or self.data.is_superuser

    @model_validator(mode="before")
    @classmethod
    def reject_empty_payload(cls, value: object) -> object:
        if not isinstance(value, dict) or len(value) == 0:
            raise ValueError("Django returned an empty user payload")
        nested = value.get("data")
        if not isinstance(nested, dict):
            return value
        merged = dict(value)
        for key in ("id", "is_staff", "is_superuser"):
            if key not in merged and key in nested:
                merged[key] = nested[key]
        return merged
