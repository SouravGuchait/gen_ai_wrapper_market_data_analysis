PUBLIC_SCOPE = "approved"
STAFF_SCOPE = "staff"
PUBLIC_SOURCES = frozenset(
    {
        "rag_docs/VALIDATION_RULE_GUIDE.md",
        "rag_docs/ANALYTICS_BUSINESS_LOGIC.md",
        "rag_docs/USER_ANALYTICS_GUIDANCE.md",
    }
)


def query_access_scopes(role: str) -> tuple[str, ...]:
    if role == STAFF_SCOPE:
        return (PUBLIC_SCOPE, STAFF_SCOPE)
    return (PUBLIC_SCOPE,)
