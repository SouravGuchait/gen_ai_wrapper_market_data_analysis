import json
import logging

from pydantic import ValidationError

from app.schemas.mysql import ApprovedView

logger = logging.getLogger(__name__)


class SchemaCatalog:
    """Allowlisted reporting views. This is the only schema text the model may see."""

    def __init__(self, views: tuple[ApprovedView, ...]) -> None:
        self.views = views
        self._by_name = {view.name: view for view in views}

    def get(self, name: str) -> ApprovedView | None:
        return self._by_name.get(name)

    def prompt_text(self) -> str:
        payload = [view.model_dump() for view in self.views]
        return json.dumps(payload, separators=(",", ":"))


def load_catalog(raw: str) -> SchemaCatalog:
    text = raw.strip()
    if text == "":
        return SchemaCatalog(())
    try:
        parsed = json.loads(text)
        views = _views(parsed)
    except (json.JSONDecodeError, ValidationError, TypeError, ValueError):
        logger.info("mysql_mcp_schema_invalid")
        return SchemaCatalog(())
    return SchemaCatalog(tuple(views))


def _views(parsed: object) -> list[ApprovedView]:
    if not isinstance(parsed, list):
        raise ValueError("Approved schema must be a list")
    return [ApprovedView.model_validate(item) for item in parsed]
