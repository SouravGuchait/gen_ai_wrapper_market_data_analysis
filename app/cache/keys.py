import hashlib
import json
from collections.abc import Mapping


def normalize_question(message: str) -> str:
    """Lower-case and collapse whitespace so repeated wording shares one key."""
    return " ".join(message.lower().split()).rstrip("?.!")


def cache_key(namespace: str, parts: Mapping[str, str]) -> str:
    """Hash the parts. The Redis key does not contain the question or the payload."""
    canonical = json.dumps(parts, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"mda-ai:{namespace}:{digest}"
