"""1-to-1 Python translation of upstream SyPet tuple models:
  - `edu/utexas/sypet/synthesis/model/Pair.java` (commit 82cbf47)
  - `edu/utexas/sypet/synthesis/model/Trio.java` (commit 82cbf47)
  - `edu/utexas/sypet/synthesis/model/Quad.java` (commit 82cbf47)
  - `edu/utexas/sypet/synthesis/model/Pent.java` (commit 82cbf47)
"""

from __future__ import annotations

from typing import Generic, TypeVar

T0 = TypeVar("T0")
T1 = TypeVar("T1")
T2 = TypeVar("T2")
T3 = TypeVar("T3")
T4 = TypeVar("T4")


class Pair(Generic[T0, T1]):
    """Exact port of `edu.utexas.sypet.synthesis.model.Pair`."""

    __slots__ = ("val0", "val1")

    def __init__(self, v0: T0, v1: T1) -> None:
        self.val0: T0 = v0
        self.val1: T1 = v1

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Pair):
            return False
        return self.val0 == other.val0 and self.val1 == other.val1

    def __hash__(self) -> int:
        return hash((self.val0, self.val1))

    def __str__(self) -> str:
        return f"<{self.val0}, {self.val1}>"

    __repr__ = __str__


class Trio(Generic[T0, T1, T2]):
    """Exact port of `edu.utexas.sypet.synthesis.model.Trio`."""

    __slots__ = ("val0", "val1", "val2")

    def __init__(self, v0: T0, v1: T1, v2: T2) -> None:
        self.val0: T0 = v0
        self.val1: T1 = v1
        self.val2: T2 = v2

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Trio):
            return False
        return self.val0 == other.val0 and self.val1 == other.val1 and self.val2 == other.val2

    def __hash__(self) -> int:
        return hash((self.val0, self.val1, self.val2))

    def __str__(self) -> str:
        return f"<{self.val0}, {self.val1}, {self.val2}>"

    __repr__ = __str__


class Quad(Generic[T0, T1, T2, T3]):
    """Exact port of `edu.utexas.sypet.synthesis.model.Quad`."""

    __slots__ = ("val0", "val1", "val2", "val3")

    def __init__(self, v0: T0, v1: T1, v2: T2, v3: T3) -> None:
        self.val0: T0 = v0
        self.val1: T1 = v1
        self.val2: T2 = v2
        self.val3: T3 = v3

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Quad):
            return False
        return (
            self.val0 == other.val0
            and self.val1 == other.val1
            and self.val2 == other.val2
            and self.val3 == other.val3
        )

    def __hash__(self) -> int:
        return hash((self.val0, self.val1, self.val2, self.val3))

    def __str__(self) -> str:
        return f"<{self.val0}, {self.val1}, {self.val2}, {self.val3}>"

    __repr__ = __str__


class Pent(Generic[T0, T1, T2, T3, T4]):
    """Exact port of `edu.utexas.sypet.synthesis.model.Pent`."""

    __slots__ = ("val0", "val1", "val2", "val3", "val4")

    def __init__(self, v0: T0, v1: T1, v2: T2, v3: T3, v4: T4) -> None:
        self.val0: T0 = v0
        self.val1: T1 = v1
        self.val2: T2 = v2
        self.val3: T3 = v3
        self.val4: T4 = v4

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Pent):
            return False
        return (
            self.val0 == other.val0
            and self.val1 == other.val1
            and self.val2 == other.val2
            and self.val3 == other.val3
            and self.val4 == other.val4
        )

    def __hash__(self) -> int:
        return hash((self.val0, self.val1, self.val2, self.val3, self.val4))

    def __str__(self) -> str:
        return f"<{self.val0}, {self.val1}, {self.val2}, {self.val3}, {self.val4}>"

    __repr__ = __str__
