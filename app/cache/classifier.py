from app.services.question_kind import asks_for_figures

STABLE_FAQ = "stable_faq"
DOCUMENTATION = "documentation"
LIVE_ANALYTICS = "live_analytics"
MIXED = "mixed"
GENERAL = "general"

_DEFINITION_PREFIXES = ("what is ", "what's ", "whats ", "define ", "explain ")
_DOC_MARKERS = ("formula", "documentation", "which ", "project use", "does the project")
_INDICATOR_MARKERS = (
    " volume indicator",
    " price action",
    " price-action",
    " statistical indicator",
)


class RequestClassifier:
    """Pick a fast path before the full assistance graph."""

    def classify(self, message: str) -> str:
        lowered = message.lower().strip()
        route = GENERAL
        if _needs_live_indicator(lowered):
            route = LIVE_ANALYTICS
        elif _is_mixed(lowered):
            route = MIXED
        elif asks_for_figures(message):
            route = LIVE_ANALYTICS
        elif _is_faq(lowered):
            route = STABLE_FAQ
        elif _is_documentation(lowered):
            route = DOCUMENTATION
        return route


def _needs_live_indicator(lowered: str) -> bool:
    if lowered.startswith(_DEFINITION_PREFIXES):
        return False
    padded = f" {lowered} "
    return any(marker in padded for marker in _INDICATOR_MARKERS)


def _is_mixed(lowered: str) -> bool:
    if "explain the difference" in lowered:
        return True
    if "three" in lowered and "instrument" in lowered:
        return True
    return _is_documentation(lowered) and asks_for_figures(lowered)


def _is_faq(lowered: str) -> bool:
    if not lowered.startswith(_DEFINITION_PREFIXES):
        return False
    return not asks_for_figures(lowered) and not _has_live_scope(lowered)


def _is_documentation(lowered: str) -> bool:
    return any(marker in lowered for marker in _DOC_MARKERS)


def _has_live_scope(lowered: str) -> bool:
    markers = (
        " for ",
        " on ",
        " of ",
        " vs ",
        " versus ",
        " compare ",
        " portfolio ",
        " my ",
        " last ",
    )
    return any(marker in f" {lowered} " for marker in markers)
