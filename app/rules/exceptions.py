class RuleError(Exception):
    """Safe approved-rule failure. The message must never include credentials."""


class RuleNotFound(RuleError):
    """Django has no configuration for this caller and id."""


class RuleAuthRejected(RuleError):
    """Django rejected the bearer token while reading a rule."""


class RuleUpstreamUnavailable(RuleError):
    """Django or the network could not return the configuration."""


class RuleUpstreamInvalid(RuleError):
    """Django returned a configuration payload this service cannot read."""


class RulePayloadRejected(RuleError):
    """The approved document contains fields that must not be stored."""
