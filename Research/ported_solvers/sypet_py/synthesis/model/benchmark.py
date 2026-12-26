"""1-to-1 Python translation of `edu/utexas/sypet/synthesis/model/Benchmark.java` (commit 82cbf47)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set


@dataclass
class Benchmark:
    """Exact port of `edu.utexas.sypet.synthesis.model.Benchmark`."""

    id: int = 0
    methodName: str = ""
    srcTypes: List[str] = field(default_factory=list)
    tgtType: str = ""
    packages: Set[str] = field(default_factory=set)
    solutions: List[str] = field(default_factory=list)
    libs: List[str] = field(default_factory=list)
    paramNames: List[str] = field(default_factory=list)
    methodHeader: str = ""
    testPath: str = ""
    testBody: str = ""
    body: str = ""
    # Python-mode optional structured test cases & execution namespace
    test_cases: List[Dict[str, Any]] = field(default_factory=list)
    exec_namespace: Dict[str, Any] = field(default_factory=dict)
    test_callable: Optional[Callable[[Callable[..., Any]], bool]] = None

    @classmethod
    def from_json_dict(cls, data: Dict[str, Any]) -> "Benchmark":
        return cls(
            id=int(data.get("id", 0)),
            methodName=str(data.get("methodName", "")),
            srcTypes=list(data.get("srcTypes", [])),
            tgtType=str(data.get("tgtType", "")),
            packages=set(data.get("packages", [])),
            solutions=list(data.get("solutions", [])),
            libs=list(data.get("libs", [])),
            paramNames=list(data.get("paramNames", [])),
            methodHeader=str(data.get("methodHeader", "")),
            testPath=str(data.get("testPath", "")),
            testBody=str(data.get("testBody", "")),
            body=str(data.get("body", "")),
            test_cases=list(data.get("test_cases", [])),
        )

    @classmethod
    def from_json_file(cls, path: str | Path) -> "Benchmark":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_json_dict(data)

    def getId(self) -> int:
        return self.id

    def setId(self, id_: int) -> None:
        self.id = id_

    def getMethodName(self) -> str:
        return self.methodName

    def setMethodName(self, method_name: str) -> None:
        self.methodName = method_name

    def getSrcTypes(self) -> List[str]:
        return self.srcTypes

    def setSrcTypes(self, src_types: List[str]) -> None:
        self.srcTypes = list(src_types)

    def getTgtType(self) -> str:
        return self.tgtType

    def setTgtType(self, tgt_type: str) -> None:
        self.tgtType = tgt_type

    def getPackages(self) -> Set[str]:
        return self.packages

    def setPackages(self, packages: Set[str]) -> None:
        self.packages = set(packages)

    def getSolutions(self) -> List[str]:
        return self.solutions

    def setSolutions(self, solutions: List[str]) -> None:
        self.solutions = list(solutions)

    def getLibs(self) -> List[str]:
        return self.libs

    def setLibs(self, libs: List[str]) -> None:
        self.libs = list(libs)

    def getMethodHeader(self) -> str:
        return self.methodHeader

    def setMethodHeader(self, method_header: str) -> None:
        self.methodHeader = method_header

    def getTestPath(self) -> str:
        return self.testPath

    def setTestPath(self, test_path: str) -> None:
        self.testPath = test_path

    def getTestBody(self) -> str:
        return self.testBody

    def setTestBody(self, test_body: str) -> None:
        self.testBody = test_body

    def getParamNames(self) -> List[str]:
        return self.paramNames

    def setParamNames(self, param_names: List[str]) -> None:
        self.paramNames = list(param_names)

    def getBody(self) -> str:
        return self.body

    def setBody(self, body: str) -> None:
        self.body = body
