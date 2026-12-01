from http import HTTPStatus

from app.rules.exceptions import (
    RuleAuthRejected,
    RuleError,
    RuleNotFound,
    RulePayloadRejected,
    RuleUpstreamInvalid,
    RuleUpstreamUnavailable,
)

_HTTP_ERRORS: dict[type[RuleError], tuple[int, str]] = {
    RuleNotFound: (HTTPStatus.NOT_FOUND, "Validation configuration was not found"),
    RuleAuthRejected: (HTTPStatus.UNAUTHORIZED, "Invalid or expired access token"),
    RuleUpstreamUnavailable: (HTTPStatus.SERVICE_UNAVAILABLE, "Validation rules are unavailable"),
    RuleUpstreamInvalid: (HTTPStatus.BAD_GATEWAY, "Validation rules returned an invalid response"),
    RulePayloadRejected: (HTTPStatus.BAD_REQUEST, "Rule payload contains forbidden fields"),
}


def rule_http_error(error: RuleError) -> tuple[int, str]:
    mapped = _HTTP_ERRORS.get(type(error))
    if mapped is None:
        return (HTTPStatus.BAD_GATEWAY, "Approved rule sync failed")
    return mapped
