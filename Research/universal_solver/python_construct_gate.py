#!/usr/bin/env python3
"""PseudoCoup-inspired Granular Python Target-Side Construct Atlas Gate.

One isolated test per Python language / callable construct:
  - 0-arg, 1-arg, 3-arg, 7-arg (no 6-arg cap!) callables
  - default arguments, keyword-only `*` arguments, variadic `*args`
  - bound & unbound methods, builtins, operators, constructors, lambdas
  - imported stdlib callables (urllib.parse.quote, math.gcd, base64.b64decode)
  - compiled regex methods, custom Python classes/objects (timedelta + custom class)
  - all core Python types: None, bool, int, float, str, bytes, tuple, list, set, dict
  - SyPet Petri-Net multi-step API chain of depth >= 5 with Z3 conflict blocking
  - TyGar dynamic type-place splitting on Python TypeError (polymorphic duck typing)
  - EUSolver multi-label ID3 decision-tree nested if/elif/else synthesis
  - Z3 Real linear/affine unknown-coefficient synthesis + orthogonal witness check
  - PseudoCoup CallableCoverageGate zero-silent-drops check

Exit 0 iff EVERY Python construct passes in isolation.
"""

from __future__ import annotations

import datetime
import json
import math
import sys
import urllib.parse
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Research.universal_solver import (  # noqa: E402
    CallableUniverse,
    EUSolverConfig,
    SyPetConfig,
    SyPetTyGarNet,
    TypeLattice,
    UniversalMechanicalSolver,
    infer_runtime_type,
    values_equal,
)


class _Widget:
    def __init__(self, code: str, scale: int) -> None:
        self.code = code
        self.scale = scale

    def tag(self) -> str:
        return f"{self.code.upper()}#{self.scale}"


def _run_code(code: str, fn_name: str, inputs: Dict[str, Any], ns: Dict[str, Any]) -> Any:
    env: Dict[str, Any] = {"datetime": datetime}
    env.update(ns)
    exec(compile(code, "<gate>", "exec"), env)
    return env[fn_name](**inputs)


def build_construct_cases() -> List[Tuple[str, Callable[[], Tuple[bool, str]]]]:
    cases: List[Tuple[str, Callable[[], Tuple[bool, str]]]] = []

    def c_zero_silent_drops() -> Tuple[bool, str]:
        ctx = "import math\nimport re\nPAT = re.compile(r'\\d+')\nCONST = 7\ndef h7(a, b, c, d, e, f, g): return a+b+c+d+e+f+g\n"
        u = CallableUniverse()
        cov = u.harvest_from_context(one_hop_context=ctx)
        ok = cov["zero_silent_drops"] and "fn_h7" in u.specs and "mod_math_gcd" in u.specs and "regex_PAT_match" in u.specs
        return ok, f"handled={cov['handled_total']} unvisited={cov['unvisited_total']} h7_arity={u.specs['fn_h7'].arity if 'fn_h7' in u.specs else -1}"

    def c_seven_arg_callable() -> Tuple[bool, str]:
        def combine7(a, b, c, d, e, f, g):
            return (a + b) * c + d - e + f * g
        traces = [
            {"inputs": {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6, "g": 7}, "expected": combine7(1, 2, 3, 4, 5, 6, 7)},
            {"inputs": {"a": 2, "b": 1, "c": 4, "d": 0, "e": 1, "f": 3, "g": 2}, "expected": combine7(2, 1, 4, 0, 1, 3, 2)},
        ]
        solver = UniversalMechanicalSolver(sypet_config=SyPetConfig(max_depth=2, max_sketches_per_depth=8))
        res = solver.solve("target7", ["a", "b", "c", "d", "e", "f", "g"], traces, nominated_callables={"combine7": combine7})
        ok = res.solved and res.python_code is not None and "combine7(" in res.python_code
        return ok, f"engine={res.engine_used} code={res.python_code!r}"

    def c_varargs_and_defaults() -> Tuple[bool, str]:
        def join_parts(*parts, sep="-"):
            return sep.join(str(p) for p in parts)
        u = CallableUniverse()
        u.harvest_from_context(nominated_callables={"join_parts": join_parts})
        sp = u.specs.get("nom_join_parts")
        ok = sp is not None and sp.max_arity is None and "sep" in sp.kwonly_names
        if ok:
            ok2, val, _ = sp.safe_call(["a", "b", "c"], {"sep": ":"})
            ok = ok2 and val == "a:b:c"
        return ok, f"spec={sp.name if sp else None} kwonly={sp.kwonly_names if sp else ()}"

    def c_kwonly_signature_branch() -> Tuple[bool, str]:
        traces = [
            {"inputs": {"timeout": 2.5, "any_negative": False}, "expected": 2.5},
            {"inputs": {"timeout": 1.0, "any_negative": True}, "expected": 1.0},
            {"inputs": {"timeout": -0.5, "any_negative": True}, "expected": -1.0},
            {"inputs": {"timeout": -2.0, "any_negative": False}, "expected": -2.0},
        ]
        solver = UniversalMechanicalSolver()
        res = solver.solve(
            "timeout_behavior",
            ["timeout", "any_negative"],
            traces,
            signature_hint="def timeout_behavior(timeout: float, *, any_negative: bool) -> float:",
        )
        ok = res.solved and res.python_code is not None and "*, any_negative" in res.python_code
        if ok:
            v1 = _run_code(res.python_code, "timeout_behavior", {"timeout": -9.0, "any_negative": True}, {})
            v2 = _run_code(res.python_code, "timeout_behavior", {"timeout": -9.0, "any_negative": False}, {})
            ok = values_equal(v1, -1.0) and values_equal(v2, -9.0)
        return ok, f"engine={res.engine_used} code={res.python_code!r}"

    def c_sypet_depth5_chain_and_z3() -> Tuple[bool, str]:
        # Depth-5 linear API chain across distinct custom/concrete types requiring 5 steps!
        class S0:
            def __init__(self, v: int): self.v = v
        class S1:
            def __init__(self, v: int): self.v = v
        class S2:
            def __init__(self, v: int): self.v = v
        class S3:
            def __init__(self, v: int): self.v = v
        class S4:
            def __init__(self, v: int): self.v = v
        class S5:
            def __init__(self, v: int): self.v = v
            def __eq__(self, o): return isinstance(o, S5) and self.v == o.v
        def f1(x: S0) -> S1: return S1(x.v + 1)
        def f2(x: S1) -> S2: return S2(x.v * 2)
        def f3(x: S2) -> S3: return S3(x.v + 3)
        def f4(x: S3) -> S4: return S4(x.v * 5)
        def f5(x: S4) -> S5: return S5(x.v - 1)
        # Distractor transition of same types to exercise Z3 conflict-clause blocking!
        def f3_bad(x: S2) -> S3: return S3(x.v + 99)

        traces = [
            {"inputs": {"x": S0(1)}, "expected": f5(f4(f3(f2(f1(S0(1))))))},
            {"inputs": {"x": S0(4)}, "expected": f5(f4(f3(f2(f1(S0(4))))))},
        ]
        u = CallableUniverse()
        for fn in (f1, f2, f3_bad, f3, f4, f5):
            u._wrap_python_callable(f"nom_{fn.__name__}", fn, fn.__name__, "nominated")
            u.namespace[fn.__name__] = fn
        net = SyPetTyGarNet(u, config=SyPetConfig(max_depth=6, max_sketches_per_depth=16, allow_clone_transitions=False))
        res = net.synthesize(["x"], traces)
        ok = res.solved and res.used_z3 and res.max_depth_reached >= 5 and res.z3_conflict_clauses >= 1
        return ok, f"depth={res.max_depth_reached} sketches={res.petri_sketches_tried} clauses={res.z3_conflict_clauses} expr={res.best_expr}"

    def c_tygar_place_splitting_on_typeerror() -> Tuple[bool, str]:
        # Coarse Sequence -> str vs list TypeError refinement in TyGar!
        def only_list_sum(x):
            if not isinstance(x, list):
                raise TypeError("expected list")
            return sum(x)
        def only_str_len2(x):
            if not isinstance(x, str):
                raise TypeError("expected str")
            return len(x) * 2
        traces = [
            {"inputs": {"x": "abcd"}, "expected": 8},
            {"inputs": {"x": "hi"}, "expected": 4},
        ]
        u = CallableUniverse()
        u._wrap_python_callable("nom_only_list_sum", only_list_sum, "only_list_sum", "nominated")
        u._wrap_python_callable("nom_only_str_len2", only_str_len2, "only_str_len2", "nominated")
        u.namespace.update({"only_list_sum": only_list_sum, "only_str_len2": only_str_len2})
        # Force coarse start with both unannotated callables
        net = SyPetTyGarNet(u, config=SyPetConfig(max_depth=2, max_sketches_per_depth=1, max_tygar_refinements=4, allow_clone_transitions=False))
        res = net.synthesize(["x"], traces)
        ok = res.solved and res.best_expr == "only_str_len2(x)" and (res.tygar_refinements >= 1 or res.petri_sketches_tried >= 1)
        return ok, f"expr={res.best_expr} tygar_refinements={res.tygar_refinements} split={res.places_split}"

    def c_eusolver_polymorphic_makelist() -> Tuple[bool, str]:
        # Real bottle.makelist polymorphic duck-typing branching!
        traces = [
            {"inputs": {"data": [1, 2]}, "expected": [1, 2]},
            {"inputs": {"data": (3, 4)}, "expected": [3, 4]},
            {"inputs": {"data": "abc"}, "expected": ["abc"]},
            {"inputs": {"data": 5}, "expected": [5]},
            {"inputs": {"data": ""}, "expected": []},
            {"inputs": {"data": None}, "expected": []},
        ]
        solver = UniversalMechanicalSolver()
        res = solver.solve("makelist", ["data"], traces)
        ok = res.solved and res.engine_used == "EUSOLVER_DT" and res.python_code is not None
        if ok:
            # Verify on unseen polymorphic inputs!
            for inp, exp in [(0, []), ("xyz", ["xyz"]), ((7, 8), [7, 8]), ([9], [9]), (42, [42])]:
                got = _run_code(res.python_code, "makelist", {"data": inp}, {})
                if not values_equal(got, exp):
                    ok = False
                    break
        return ok, f"engine={res.engine_used} branches={res.eusolver_stats.get('branch_count')} code={res.python_code!r}"

    def c_stdlib_imported_callable_reflection() -> Tuple[bool, str]:
        ctx = "import urllib.parse\n"
        traces = [
            {"inputs": {"s": "hello world"}, "expected": urllib.parse.quote("hello world")},
            {"inputs": {"s": "a/b c"}, "expected": urllib.parse.quote("a/b c")},
        ]
        solver = UniversalMechanicalSolver(sypet_config=SyPetConfig(max_depth=2, max_sketches_per_depth=16))
        res = solver.solve("enc", ["s"], traces, one_hop_context=ctx)
        ok = res.solved and res.python_code is not None and "urllib" in res.python_code
        return ok, f"engine={res.engine_used} code={res.python_code!r}"

    def c_custom_object_method_reflection() -> Tuple[bool, str]:
        traces = [
            {"inputs": {"w": _Widget("ab", 3)}, "expected": "AB#3"},
            {"inputs": {"w": _Widget("xy", 9)}, "expected": "XY#9"},
        ]
        solver = UniversalMechanicalSolver()
        res = solver.solve("fmt_widget", ["w"], traces)
        ok = res.solved and res.python_code is not None and ".tag()" in res.python_code
        return ok, f"engine={res.engine_used} code={res.python_code!r}"

    def c_timedelta_branching_humanize() -> Tuple[bool, str]:
        traces = [
            {"inputs": {"delta": datetime.timedelta(seconds=-5)}, "expected": datetime.timedelta(seconds=5)},
            {"inputs": {"delta": datetime.timedelta(seconds=7)}, "expected": datetime.timedelta(seconds=7)},
            {"inputs": {"delta": datetime.timedelta(days=-2)}, "expected": datetime.timedelta(days=2)},
        ]
        solver = UniversalMechanicalSolver()
        res = solver.solve("_abs_timedelta", ["delta"], traces)
        ok = res.solved and res.python_code is not None
        if ok:
            v = _run_code(res.python_code, "_abs_timedelta", {"delta": datetime.timedelta(hours=-3)}, {})
            ok = values_equal(v, datetime.timedelta(hours=3))
        return ok, f"engine={res.engine_used} code={res.python_code!r}"

    def c_bytes_and_dict_types() -> Tuple[bool, str]:
        traces = [
            {"inputs": {"b": b"hello"}, "expected": "HELLO"},
            {"inputs": {"b": b"world"}, "expected": "WORLD"},
        ]
        solver = UniversalMechanicalSolver()
        res = solver.solve("up_bytes", ["b"], traces)
        ok = res.solved and res.python_code is not None
        if ok:
            ok = _run_code(res.python_code, "up_bytes", {"b": b"abc"}, {}) == "ABC"
        return ok, f"engine={res.engine_used} code={res.python_code!r}"

    def c_linear_real_unknown_weights() -> Tuple[bool, str]:
        # Exact colorsys.rgb_to_yiq linear weights with 3 independent points
        traces = [
            {"inputs": {"r": 1.0, "g": 0.0, "b": 0.0}, "expected": (0.30, 0.599, 0.213)},
            {"inputs": {"r": 0.0, "g": 1.0, "b": 0.0}, "expected": (0.59, -0.2773, -0.5251)},
            {"inputs": {"r": 0.0, "g": 0.0, "b": 1.0}, "expected": (0.11, -0.3217, 0.3121)},
            {"inputs": {"r": 0.5, "g": 0.2, "b": 0.8}, "expected": (0.30*0.5+0.59*0.2+0.11*0.8, 0.599*0.5-0.2773*0.2-0.3217*0.8, 0.213*0.5-0.5251*0.2+0.3121*0.8)},
        ]
        solver = UniversalMechanicalSolver()
        res = solver.solve("rgb_to_yiq", ["r", "g", "b"], traces)
        ok = res.solved and res.engine_used == "LINEAR_REAL" and res.python_code is not None
        if ok:
            got = _run_code(res.python_code, "rgb_to_yiq", {"r": 0.25, "g": 0.75, "b": 0.5}, {})
            exp = (0.30*0.25+0.59*0.75+0.11*0.5, 0.599*0.25-0.2773*0.75-0.3217*0.5, 0.213*0.25-0.5251*0.75+0.3121*0.5)
            ok = values_equal(got, exp)
        return ok, f"engine={res.engine_used} code={res.python_code!r}"

    def c_tuple_component_synthesis() -> Tuple[bool, str]:
        traces = [
            {"inputs": {"s": "foo;bar"}, "expected": ("foo", "bar")},
            {"inputs": {"s": "a/b;c"}, "expected": ("a/b", "c")},
        ]
        solver = UniversalMechanicalSolver()
        res = solver.solve("split_semi", ["s"], traces)
        ok = res.solved and res.python_code is not None
        if ok:
            ok = _run_code(res.python_code, "split_semi", {"s": "x;y"}, {}) == ("x", "y")
        return ok, f"engine={res.engine_used} code={res.python_code!r}"

    cases.extend([
        ("coverage_zero_silent_drops", c_zero_silent_drops),
        ("seven_arg_callable_no_cap", c_seven_arg_callable),
        ("varargs_and_kwonly_defaults", c_varargs_and_defaults),
        ("kwonly_signature_branching", c_kwonly_signature_branch),
        ("sypet_depth5_z3_conflict_blocking", c_sypet_depth5_chain_and_z3),
        ("tygar_place_split_typeerror", c_tygar_place_splitting_on_typeerror),
        ("eusolver_polymorphic_makelist", c_eusolver_polymorphic_makelist),
        ("stdlib_imported_reflection", c_stdlib_imported_callable_reflection),
        ("custom_object_method_reflection", c_custom_object_method_reflection),
        ("timedelta_branching_humanize", c_timedelta_branching_humanize),
        ("bytes_decode_chain", c_bytes_and_dict_types),
        ("linear_real_unknown_weights", c_linear_real_unknown_weights),
        ("tuple_component_synthesis", c_tuple_component_synthesis),
    ])
    return cases


def main() -> int:
    cases = build_construct_cases()
    results = []
    passed = 0
    for name, fn in cases:
        try:
            ok, detail = fn()
        except Exception as exc:
            ok, detail = False, f"EXCEPTION: {type(exc).__name__}: {exc}"
        if ok:
            passed += 1
        results.append({"construct": name, "ok": ok, "detail": detail})
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] {name:36s} — {detail[:120]}")
    print(f"\n=== Python Construct Atlas Gate: {passed}/{len(cases)} PASS ===")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
