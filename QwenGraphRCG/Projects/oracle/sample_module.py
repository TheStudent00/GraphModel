"""Sample passing module for reverse_planplan_oracle verification."""


class Counter:
    """Simple deterministic counter."""

    def __init__(self, start: int = 0) -> None:
        self.value = start

    def inc(self, step: int = 1) -> int:
        """Increment counter by step."""
        self.value += step
        return self.value


def double(x: int) -> int:
    """Return 2 * x."""
    return x * 2
