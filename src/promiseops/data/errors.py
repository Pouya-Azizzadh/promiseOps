"""Errors raised by the data layer."""


class BatchRejected(ValueError):
    """The batch is bad data (not an outage): it is quarantined and must not be retried unchanged."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason
