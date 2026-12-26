"""1-to-1 Python translation of `edu/utexas/sypet/synthesis/SypetTestUtil.java` (commit 82cbf47).

Swaps Java's in-memory `JavaCompiler` + `SpecialClassLoader` + `test()` reflection invocation
for Python's in-memory `ast.parse` + `compile` + isolated namespace execution while preserving
every timing metric and method signature (`runTest`, `getCompilationTime`, `getRunningTime`,
`isCompilationSuccess`).
"""

from __future__ import annotations

import ast
import inspect
import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..util.time_util import TimeUtil
from .model.benchmark import Benchmark


def _values_match(got: Any, expected: Any, float_tol: float = 1e-6) -> bool:
    if isinstance(expected, dict) and expected.get("__type__") == "object_repr":
        if isinstance(got, dict) and got.get("__type__") == "object_repr":
            return got.get("cls") == expected.get("cls") and got.get("repr") == expected.get("repr")
        return type(got).__qualname__ == expected.get("cls") and repr(got) == expected.get("repr")
    if (type(got) is bool) != (type(expected) is bool):
        return False
    if got is None or expected is None:
        return got is expected
    if isinstance(got, float) or isinstance(expected, float):
        if isinstance(got, (int, float)) and isinstance(expected, (int, float)):
            fg, fe = float(got), float(expected)
            if math.isnan(fg) and math.isnan(fe):
                return True
            if math.isinf(fg) or math.isinf(fe):
                return fg == fe
            return math.isclose(fg, fe, rel_tol=float_tol, abs_tol=float_tol)
        return False
    if isinstance(got, complex) and isinstance(expected, complex):
        return _values_match(got.real, expected.real, float_tol) and _values_match(
            got.imag, expected.imag, float_tol
        )
    if type(got) is not type(expected):
        return False
    if isinstance(got, (list, tuple)):
        return len(got) == len(expected) and all(
            _values_match(a, b, float_tol) for a, b in zip(got, expected)
        )
    if isinstance(got, (set, frozenset)):
        return got == expected
    if isinstance(got, dict):
        return got.keys() == expected.keys() and all(
            _values_match(got[k], expected[k], float_tol) for k in got
        )
    try:
        return bool(got == expected)
    except Exception:
        return False


def _canon_obs_val(val: Any) -> Any:
    """Canonical hashable representation for observational equivalence deduplication."""
    if val is None or isinstance(val, (bool, int, str, bytes)):
        return (type(val).__name__, val)
    if isinstance(val, float):
        if math.isnan(val):
            return ("float", "nan")
        if math.isinf(val):
            return ("float", "inf" if val > 0 else "-inf")
        return ("float", round(val, 7))
    if isinstance(val, (list, tuple)):
        return (type(val).__name__, tuple(_canon_obs_val(x) for x in val[:32]))
    if isinstance(val, (set, frozenset)):
        return (type(val).__name__, tuple(sorted(repr(x) for x in val)[:32]))
    if isinstance(val, dict):
        return ("dict", tuple((repr(k), _canon_obs_val(v)) for k, v in list(val.items())[:32]))
    return (type(val).__qualname__, repr(val)[:120])


def _call_fn_safe(fn: Callable[..., Any], ins: Any) -> Any:
    if not isinstance(ins, dict):
        return fn(*ins)
    try:
        sig = inspect.signature(fn)
        pos: List[Any] = []
        kw: Dict[str, Any] = {}
        for pn, param in sig.parameters.items():
            if pn not in ins:
                continue
            if param.kind == inspect.Parameter.POSITIONAL_ONLY:
                pos.append(ins[pn])
            else:
                kw[pn] = ins[pn]
        return fn(*pos, **kw)
    except (ValueError, TypeError):
        return fn(**ins)


class SypetTestUtil:
    """Exact port of `edu.utexas.sypet.synthesis.SypetTestUtil` for Python AST execution."""

    DISPLAY_ERROR: bool = False
    CLASSNAME: str = "Source"
    mTimeCompile: float = 0.0
    mTimeRun: float = 0.0
    mCompilationSuccess: bool = True

    @classmethod
    def run_test_with_obs(cls, bench: Benchmark) -> Tuple[bool, Optional[Tuple[Any, ...]]]:
        """Run tests and also return canonical observational signature over `bench.test_cases`."""
        start1 = time.perf_counter_ns()
        ns = cls._compile_python_module(bench)
        end1 = time.perf_counter_ns()
        cls.mTimeCompile = TimeUtil.computeTime(start1, end1)
        if ns is None:
            cls.mTimeRun = 0.0
            return False, None

        start2 = time.perf_counter_ns()
        success = False
        obs_sig: Optional[Tuple[Any, ...]] = None
        try:
            if bench.test_callable is not None:
                fn = ns[bench.getMethodName()]
                success = bool(bench.test_callable(fn))
            elif bench.test_cases:
                fn = ns[bench.getMethodName()]
                success = True
                obs_items: List[Any] = []
                for case in bench.test_cases:
                    ins = case.get("inputs", {})
                    try:
                        got = _call_fn_safe(fn, ins)
                        obs_items.append(("ok", _canon_obs_val(got)))
                        if not _values_match(got, case["expected"]):
                            success = False
                            break
                    except Exception as exc:
                        obs_items.append(("err", type(exc).__name__))
                        success = False
                        break
                obs_sig = tuple(obs_items)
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
        return success, obs_sig

    @classmethod
    def runTest(cls, bench: Benchmark) -> bool:
        ok, _ = cls.run_test_with_obs(bench)
        return ok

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
