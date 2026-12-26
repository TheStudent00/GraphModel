"""1-to-1 Python translation of `edu/utexas/sypet/synthesis/model/SigWrapper.java` (commit 82cbf47)."""

from __future__ import annotations

from typing import List, Set

from .tuples import Pair


class SigWrapper:
    """Exact port of `edu.utexas.sypet.synthesis.model.SigWrapper`."""

    def __init__(
        self,
        meth_name: str,
        ret: str,
        paramlist: List[str],
        pkgs: Set[str],
        arguments: List[Pair[str, str]],
    ) -> None:
        self._name: str = meth_name
        self._ret_type: str = ret
        self._params: List[str] = list(paramlist)
        self._pkg_list: Set[str] = set(pkgs)
        self._args: List[Pair[str, str]] = list(arguments)

    def getName(self) -> str:
        return self._name

    def setName(self, name: str) -> None:
        self._name = name

    def getRetType(self) -> str:
        return self._ret_type

    def setRetType(self, ret_type: str) -> None:
        self._ret_type = ret_type

    def getParams(self) -> List[str]:
        return self._params

    def setParams(self, params: List[str]) -> None:
        self._params = list(params)

    def getPkgList(self) -> Set[str]:
        return self._pkg_list

    def setPkgList(self, pkg_list: Set[str]) -> None:
        self._pkg_list = set(pkg_list)

    def getArgs(self) -> List[Pair[str, str]]:
        return self._args

    def setArgs(self, args: List[Pair[str, str]]) -> None:
        self._args = list(args)

    def __str__(self) -> str:
        return (
            f"name: {self._name}\n"
            f"retType: {self._ret_type}\n"
            f"params: {self._params}\n"
            f"pkgList: {self._pkg_list}"
        )

    __repr__ = __str__
