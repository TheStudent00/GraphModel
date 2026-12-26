"""1-to-1 Python translation of `edu/utexas/sypet/synthesis/model/BinTree.java` (commit 82cbf47)."""

from __future__ import annotations


class BinTree:
    """Exact port of `edu.utexas.sypet.synthesis.model.BinTree`."""

    def __init__(self, s: str, lft: str, rt: str, tt: str) -> None:
        self.id: str = s
        self.left: str = lft
        self.right: str = rt
        self.type: str = tt

    def getId(self) -> str:
        return self.id

    def setId(self, id_: str) -> None:
        self.id = id_

    def getLeft(self) -> str:
        return self.left

    def setLeft(self, left: str) -> None:
        self.left = left

    def getRight(self) -> str:
        return self.right

    def setRight(self, right: str) -> None:
        self.right = right

    def getType(self) -> str:
        return self.type

    def setType(self, type_: str) -> None:
        self.type = type_
