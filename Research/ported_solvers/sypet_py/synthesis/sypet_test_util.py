"""1-to-1 Python translation of `edu/utexas/sypet/synthesis/SypetTestUtil.java` (commit 82cbf47).

Swaps Java's in-memory `JavaCompiler` + `SpecialClassLoader` + `test()` reflection invocation
for Python's in-memory `ast.parse` + `compile` + isolated namespace execution while preserving
every timing metric and method signature (`runTest`, `getCompilationTime`, `getRunningTime`,
`isCompilationSuccess`).
"""

from __future__ import annotations

import ast
import math
import time
from typing import Any, Callable, Dict, Optional

from ..util.time_util import TimeUtil
from .model.benchmark import Benchmark


def _values_match(got: Any, expected: Any, float_tol: float = 1e-6) -> bool:
    if isinstance(got, float) and isinstance(expected, (int, float)):
        if math.isnan(got) and math.isnan(float(expected)):
            return True
        return math.isclose(got, float(expected), rel_tol=float_tol, abs_tol=float_tol)
    if isinstance(got, (list, tuple)) and type(got) is type(expected):
        return len(got) == len(expected) and all(
            _values_match(a, b, float_tol) for a, b in zip(got, expected)
        )
    if isinstance(got, dict) and isinstance(expected, dict):
        return got.keys() == expected.keys() and all(
            _values_match(got[k], expected[k], float_tol) for k in got
        )
    return bool(got == expected)


class SypetTestUtil:
    """Exact port of `edu.utexas.sypet.synthesis.SypetTestUtil` for Python AST execution."""

    DISPLAY_ERROR: bool = False
    CLASSNAME: str = "Source"
    mTimeCompile: float = 0.0
    mTimeRun: float = 0.0
    mCompilationSuccess: bool = True

    @classmethod
    def runTest(cls, bench: Benchmark) -> bool:
        start1 = time.perf_counter_ns()
        ns = cls._compile_python_module(bench)
        end1 = time.perf_counter_ns()
        cls.mTimeCompile = TimeUtil.computeTime(start1, end1)
        if ns is None:
            cls.mTimeRun = 0.0
            return False

        start2 = time.perf_counter_ns()
        success = False
        try:
            if bench.test_callable is not None:
                fn = ns[bench.getMethodName()]
                success = bool(bench.test_callable(fn))
            elif bench.test_cases:
                fn = ns[bench.getMethodName()]
                success = True
                for case in bench.test_cases:
                    ins = case.get("inputs", {})
                    if isinstance(ins, dict):
                        got = fn(**ins)
                    else:
                        got = fn(*ins)
                    if not _values_match(got, case["expected"]):
                        success = False
                        break
            elif "test" in ns and callable(ns["test"]):
                success = bool(ns["test"]())
            else:
                success = False
        except Exception:
            if cls.DISPLAY_ERROR:
                import traceback

                traceback.print_exc()
            success = False
        end2 = time.perf_counter_ns()
        cls.mTimeRun = TimeUtil.computeTime(start2, end2)
        return success

    @classmethod
    def getCompilationTime(cls) -> float:
        return cls.mTimeCompile

    @classmethod
    def getRunningTime(cls) -> float:
        return cls.mTimeRun

    @classmethod
    def isCompilationSuccess(cls) -> bool:
        return cls.mCompilationSuccess

    @classmethod
    def gen_python_program(cls, bench: Benchmark) -> str:
        header = bench.getMethodHeader()
        if not header:
            params = ", ".join(bench.getParamNames())
            header = f"def {bench.getMethodName()}({params}):"
        body_lines = [ln for ln in bench.getBody().splitlines() if ln.strip()]
        indented_body = "\n".join(f"    {ln}" for ln in body_lines) if body_lines else "    pass"
        parts = [f"{header}\n{indented_body}\n"]
        if bench.getTestBody().strip():
            parts.append(bench.getTestBody())
        return "\n".join(parts)

    @classmethod
    def _compile_python_module(cls, bench: Benchmark) -> Optional[Dict[str, Any]]:
        program = cls.gen_python_program(bench)
        if cls.DISPLAY_ERROR:
            print(program)
        try:
            tree = ast.parse(program)
            code_obj = compile(tree, f"<{cls.CLASSNAME}>", "exec")
            ns: Dict[str, Any] = dict(bench.exec_namespace)
            exec(code_obj, ns)
            cls.mCompilationSuccess = True
            return ns
        except Exception:
            cls.mCompilationSuccess = False
            if cls.DISPLAY_ERROR:
                import traceback

                traceback.print_exc()
            return None
