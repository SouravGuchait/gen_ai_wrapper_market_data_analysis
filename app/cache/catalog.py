from typing import ClassVar


class CuratedAnswers:
    """Stable definitions. These skip the model on the first request as well as later ones."""

    _TEXT: ClassVar[dict[str, str]] = {
        "what is a moving average": (
            "A moving average is the average price over a rolling window. "
            "A simple moving average weights each price equally. "
            "An exponential moving average weights recent prices more heavily. "
            "Django calculates both. This service only explains those results."
        ),
        "what is an sma": (
            "SMA means simple moving average: the mean of prices over a window. "
            "Django calculates it. This service does not."
        ),
        "what is sma": (
            "SMA means simple moving average: the mean of prices over a window. "
            "Django calculates it. This service does not."
        ),
        "what is a simple moving average": (
            "A simple moving average is the mean of prices over a window. "
            "Django calculates it. This service does not."
        ),
    }

    def answer(self, normalized: str) -> str:
        return self._TEXT.get(normalized, "")
