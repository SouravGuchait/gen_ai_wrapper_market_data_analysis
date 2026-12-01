from app.tests.api.test_rule_context import _TOKEN, _compiled, _post, _rule_body

_JWT = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxIn0.signature12"


def test_sync_error_does_not_echo_the_token_or_jwt() -> None:
    status_code, payload, seen, _cache, store = _post(
        _rule_body(
            status="approved",
            compiled=_compiled(),
            description=f"close must be positive {_JWT}",
        )
    )
    rendered = str(payload)
    assert status_code == 400
    assert _JWT not in rendered
    assert _TOKEN not in rendered
    assert store.records == {}
    assert all(method == "GET" for method, _path in seen)


def test_dimension_mismatch_is_unavailable_and_does_not_approve() -> None:
    status_code, payload, seen, _cache, store = _post(
        _rule_body(status="approved", compiled=_compiled()),
        store_fail="dimension",
    )
    assert status_code == 503
    assert payload["errors"] == ["Pinecone index dimension does not match the embedding model"]
    assert store.records == {}
    assert all(method == "GET" for method, _path in seen)
    assert not any("approve" in path or "reject" in path for _method, path in seen)
