"""Strictly zero-LLM M4 Laboratory Verification module (`M4LaboratoryVerificationModule`).

Implements `[0_5_4_3]` (`m4_laboratory_verification`):
- Strictly zero-LLM (`m4_llm_calls == 0`) enforced mechanically (holds zero LLM clients)
- Validates inbound `RCGReferenceEnvelope` packets (`assert_reference_only_envelope`)
- Dereferences candidate code, `M3C` `IO_CASES`, and `M1` `@rcg/input_analysis/data/*`
  worked examples in `O(1)` via `dereference_envelope_bundle`
- Drives duck-typed Pillar 3 (`code_runner`, `mechanical_solvers`, `blame_and_verdict`)
  and Pillar 0 (`belief_revision` / `revise_stratified_beliefs`)
- Enforces `structural_only=True` (`certainty_u < 0.70`) anti-rubber-stamp ceiling vs.
  behavioral proof (`>= 0.92`) and mechanical proof (`1.00`)
- Stamps sacred `Rung 0` observations, preserves `CONFLICT_FLAGGED_M3B_VS_M3C`
  records, emits `blames_sub_node` connector edges, and returns strictly validated
  `RCGReferenceEnvelope` packets.

Strict PlanPlan lexical purity: uses ONLY `super_node`, `node`, `sub_node`, `co-node`.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import math
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

try:
    import z3  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional when z3-solver is absent
    z3 = None

_THIS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
_PKG_DIR = Path(os.path.dirname(str(_THIS_DIR)))
_RESEARCH_DIR = Path(os.path.dirname(str(_PKG_DIR)))
_REPO_ROOT = Path(os.path.dirname(str(_RESEARCH_DIR)))
for _p in (str(_REPO_ROOT), str(_RESEARCH_DIR), str(_PKG_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

if (__package__ or "").startswith("Research."):
    from ..protocol import (  # noqa: E402
        DereferencedEnvelopeBundle,
        RCGReferenceEnvelope,
        assert_reference_only_envelope,
        build_reference_envelope,
        dereference_envelope_bundle,
    )
else:
    try:
        from protocol import (  # type: ignore[no-redef] # noqa: E402
            DereferencedEnvelopeBundle,
            RCGReferenceEnvelope,
            assert_reference_only_envelope,
            build_reference_envelope,
            dereference_envelope_bundle,
        )
    except ImportError:
        from ..protocol import (  # noqa: E402
            DereferencedEnvelopeBundle,
            RCGReferenceEnvelope,
            assert_reference_only_envelope,
            build_reference_envelope,
            dereference_envelope_bundle,
        )

from .m3.m3a_architecture_planning import sanitize_planplan_text  # noqa: E402
from .m3.m3b_code_building_and_repair import (  # noqa: E402
    MAX_ISOLATED_NODE_LINES,
    _extract_defined_names,
    is_unimplemented_stub_function,
)

def _import_rcg_continuum_m4():
    for loader in (
        lambda: __import__(f"{__package__.rsplit('.', 1)[0]}.rcg.certainty", fromlist=["stepping_certainty_continuum"])
        if __package__ and "." in __package__
        else None,
        lambda: __import__("Research.pyramid_graph_model.rcg.certainty", fromlist=["stepping_certainty_continuum"]),
        lambda: __import__("rcg.certainty", fromlist=["stepping_certainty_continuum"]),
        lambda: __import__("Research.functional_v1.epistemic_rcg_adapter", fromlist=["stepping_certainty_continuum"]),
    ):
        try:
            mod = loader()
            if mod is not None:
                return mod.stepping_certainty_continuum
        except Exception:
            continue
    raise ImportError("No continuum module available")


try:  # noqa: E402
    stepping_certainty_continuum = _import_rcg_continuum_m4()
except ImportError:

    def stepping_certainty_continuum(u: float, alpha: float = 0.65, num_rungs: int = 4) -> float:  # type: ignore[no-redef]
        uc = max(0.0, min(1.0, float(u)))
        n = max(1, int(num_rungs))
        a = max(0.0, min(0.99, float(alpha)))
        val = uc - (a / (2.0 * math.pi * n)) * math.sin(2.0 * math.pi * n * uc)
        return max(0.0, min(1.0, val))


def _import_belief_atoms_m4():
    for loader in (
        lambda: __import__(f"{__package__.rsplit('.', 1)[0]}.rcg.belief_revision", fromlist=["BeliefAtom"])
        if __package__ and "." in __package__
        else None,
        lambda: __import__("Research.pyramid_graph_model.rcg.belief_revision", fromlist=["BeliefAtom"]),
        lambda: __import__("rcg.belief_revision", fromlist=["BeliefAtom"]),
        lambda: __import__("Research.proto_graph_model.stratified_maxsat", fromlist=["BeliefAtom"]),
    ):
        try:
            mod = loader()
            if mod is not None:
                return mod.BeliefAtom, mod.continuous_stiffness_weight
        except Exception:
            continue
    raise ImportError("No belief_revision module available")


try:  # noqa: E402
    BeliefAtom, continuous_stiffness_weight = _import_belief_atoms_m4()
except ImportError:

    @dataclass
    class BeliefAtom:  # type: ignore[no-redef]
        belief_id: str
        formula: Any
        certainty: float
        sacred: bool = False
        description: str = ""
        node_id: Optional[str] = None

    def continuous_stiffness_weight(  # type: ignore[no-redef]
        u: float, alpha: float = 0.65, num_rungs: int = 4, base_scale: float = 10.0
    ) -> int:
        f_u = stepping_certainty_continuum(u, alpha=alpha, num_rungs=num_rungs)
        return max(1, int(round(100.0 * (float(base_scale) ** (4.0 * f_u)))))


try:  # noqa: E402
    from Research.pyramid_graph_model.atomic_line_normalizer import (
        count_nested_calls_in_expressions,
        normalize_to_atomic_lines,
    )
except ImportError:

    def count_nested_calls_in_expressions(code_str: str) -> int:  # type: ignore[no-redef]
        del code_str
        return 0

    def normalize_to_atomic_lines(code_str: str) -> str:  # type: ignore[no-redef]
        return str(code_str or "")


def _import_code_runner_m4():
    for loader in (
        lambda: __import__(f"{__package__.rsplit('.', 1)[0]}.laboratory.code_runner", fromlist=["BehavioralVerificationResult"])
        if __package__ and "." in __package__
        else None,
        lambda: __import__("Research.pyramid_graph_model.laboratory.code_runner", fromlist=["BehavioralVerificationResult"]),
        lambda: __import__("laboratory.code_runner", fromlist=["BehavioralVerificationResult"]),
    ):
        try:
            mod = loader()
            if mod is not None:
                return mod, mod.IsolatedCodeRunner
        except Exception:
            continue
    return None, None


_P3_CR_MOD, _P3_ISOLATED_RUNNER = _import_code_runner_m4()
if _P3_CR_MOD is not None:
    BehavioralVerificationResult = _P3_CR_MOD.BehavioralVerificationResult
    GeneralLabVerifier = _P3_ISOLATED_RUNNER
    ModuleConflictReport = _P3_CR_MOD.ModuleConflictReport
    build_conflict_reports = _P3_CR_MOD.build_conflict_reports
    is_component_class_node = _P3_CR_MOD.is_component_class_node
    is_exception_node = _P3_CR_MOD.is_exception_node
    is_non_crashing_value_mismatch = _P3_CR_MOD.is_non_crashing_value_mismatch
    run_oop_safety_gate = _P3_CR_MOD.run_oop_safety_gate
else:
    try:  # noqa: E402
        from Research.pyramid_graph_model.general_lab_verifier import (
            BehavioralVerificationResult,
            GeneralLabVerifier,
            ModuleConflictReport,
            build_conflict_reports,
            is_component_class_node,
            is_exception_node,
            is_non_crashing_value_mismatch,
            run_oop_safety_gate,
        )
    except ImportError:
        from dataclasses import asdict as _unused_asdict  # noqa: F401

    @dataclass
    class _FallbackTestCaseFailure:
        test_name: str
        target_symbol: str
        error_type: str
        message: str
        traceback: str = ""
        args: List[Any] = field(default_factory=list)
        kwargs: Dict[str, Any] = field(default_factory=dict)
        expected: Any = None
        expected_exc: Optional[str] = None
        observed: Any = None
        observed_exc: Optional[str] = None

        def to_dict(self) -> Dict[str, Any]:
            return asdict(self)

    @dataclass
    class BehavioralVerificationResult:  # type: ignore[no-redef]
        passed: bool
        report: str
        passed_tests: int = 0
        total_tests: int = 0
        stage_reached: str = "behavioral"
        failures: List[Any] = field(default_factory=list)
        extracted_witnesses: List[Any] = field(default_factory=list)
        is_non_crashing_value_mismatch: bool = False
        conflict_reports: List[Any] = field(default_factory=list)

    @dataclass
    class ModuleConflictReport:  # type: ignore[no-redef]
        node_id: str
        node_name: str
        spec_summary: str
        m3b_actual: Any
        m3c_expected: Any
        m3c_test_excerpt: str
        m4_raw_trace: str
        error_type: str = "AssertionError"
        test_name: str = ""
        status: str = "CONFLICT_FLAGGED_M3B_VS_M3C"

        def to_dict(self) -> Dict[str, Any]:
            return asdict(self)

    def is_exception_node(node: Any) -> bool:  # type: ignore[no-redef]
        kind = str(_spec_attr(node, "kind", "") or "").strip().lower()
        name = str(_spec_attr(node, "name", "") or "").strip()
        return kind == "exception" or name.endswith(("Error", "Exception"))

    def is_component_class_node(node: Any) -> bool:  # type: ignore[no-redef]
        meta = _spec_attr(node, "metadata", {}) or {}
        return isinstance(meta, dict) and meta.get("oop_role") == "component_class"

    def is_non_crashing_value_mismatch(failures: Sequence[Any]) -> bool:  # type: ignore[no-redef]
        return bool(failures) and all(
            str(getattr(f, "error_type", "") or "") in ("AssertionError", "ExpectedExceptionMissing")
            for f in failures
        )

    def build_conflict_reports(  # type: ignore[no-redef]
        node: Any,
        failures: Sequence[Any],
        *,
        test_code: str = "",
        raw_trace: str = "",
    ) -> List[ModuleConflictReport]:
        if not is_non_crashing_value_mismatch(failures):
            return []
        nid = str(_spec_attr(node, "node_id", "") or "")
        fallback_nm = str(_spec_attr(node, "name", "") or "")
        spec_sum = str(
            _spec_attr(node, "summary", "") or _spec_attr(node, "definition", "") or ""
        )[:400]
        out: List[ModuleConflictReport] = []
        for f in failures:
            out.append(
                ModuleConflictReport(
                    node_id=nid,
                    node_name=str(getattr(f, "target_symbol", "") or fallback_nm),
                    spec_summary=spec_sum,
                    m3b_actual=getattr(f, "observed", None),
                    m3c_expected=getattr(f, "expected", None),
                    m3c_test_excerpt=str(test_code or "")[:400],
                    m4_raw_trace=str(raw_trace or "")[:800],
                    error_type=str(getattr(f, "error_type", "AssertionError")),
                    test_name=str(getattr(f, "test_name", "")),
                )
            )
        return out

    def run_oop_safety_gate(  # type: ignore[no-redef]
        code_str: str,
        *,
        forbidden_ancestors: Sequence[str] = (),
        check_duplicate_top_level: bool = True,
        allowed_self_methods: Sequence[str] = (),
        target_method_name: Optional[str] = None,
    ) -> Tuple[bool, List[str]]:
        del allowed_self_methods, target_method_name
        try:
            tree = ast.parse(str(code_str or ""))
        except SyntaxError as exc:
            return False, [f"SyntaxError: {exc}"]
        errs: List[str] = []
        if check_duplicate_top_level:
            seen: Set[str] = set()
            for st in tree.body:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if st.name in seen:
                        errs.append(f"Duplicate top-level definition: {st.name}")
                    seen.add(st.name)
        forb = set(forbidden_ancestors or ())
        if forb:
            for sub in ast.walk(tree):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in forb:
                    errs.append(f"Forbidden ancestor call: {sub.func.id}")
        return len(errs) == 0, errs

    class GeneralLabVerifier:  # type: ignore[no-redef]
        """Deterministic standalone fallback verifier executing IO_CASES & test_* functions."""

        def _exec_cases(
            self,
            eval_code: str,
            *,
            target_node: Any = None,
            target_name: str = "",
            worked_examples: Optional[Sequence[Dict[str, Any]]] = None,
            test_code_override: Optional[str] = None,
            test_source: str = "",
        ) -> BehavioralVerificationResult:
            try:
                ast.parse(eval_code)
            except SyntaxError as exc:
                return BehavioralVerificationResult(
                    passed=False, report=f"SyntaxError: {exc}", passed_tests=0, total_tests=1, stage_reached="syntax"
                )
            ns: Dict[str, Any] = {}
            try:
                exec(compile(eval_code, "<candidate>", "exec"), ns)
            except Exception as exc:
                return BehavioralVerificationResult(
                    passed=False,
                    report=f"{type(exc).__name__}: {exc}",
                    passed_tests=0,
                    total_tests=1,
                    stage_reached="import",
                )

            cases: List[Dict[str, Any]] = []
            test_fns: List[Tuple[str, Callable[..., Any]]] = []
            if test_code_override and str(test_code_override).strip():
                test_ns: Dict[str, Any] = dict(ns)
                try:
                    exec(compile(str(test_code_override), "<m3c_test>", "exec"), test_ns)
                    for c in test_ns.get("IO_CASES") or ():
                        if isinstance(c, dict):
                            cases.append(dict(c))
                    for k, v in test_ns.items():
                        if k.startswith("test_") and callable(v):
                            test_fns.append((k, v))
                except Exception as exc:
                    return BehavioralVerificationResult(
                        passed=False,
                        report=f"TestSuiteError: {type(exc).__name__}: {exc}",
                        passed_tests=0,
                        total_tests=1,
                        stage_reached="test_load",
                    )
            elif worked_examples:
                for ex in worked_examples:
                    if isinstance(ex, dict):
                        cases.append(dict(ex))

            if not cases and not test_fns:
                if target_name and target_name not in ns:
                    return BehavioralVerificationResult(
                        passed=False,
                        report=f"Missing symbol {target_name}",
                        passed_tests=0,
                        total_tests=1,
                        stage_reached="structural",
                    )
                return BehavioralVerificationResult(
                    passed=True,
                    report="STRUCTURAL_ONLY_PASS (1/1): AST compile passed without behavioral checks.",
                    passed_tests=1,
                    total_tests=1,
                    stage_reached="STRUCTURAL_ONLY_PASS",
                )

            passed_cnt = 0
            total_cnt = 0
            failures: List[Any] = []
            for idx, case in enumerate(cases):
                fn_name = str(case.get("fn") or target_name)
                fn_obj = ns.get(fn_name)
                if not callable(fn_obj):
                    total_cnt += 1
                    failures.append(
                        _FallbackTestCaseFailure(
                            test_name=f"IO_CASES[{idx}]:{fn_name}",
                            target_symbol=fn_name,
                            error_type="NameError",
                            message=f"{fn_name} is not defined",
                        )
                    )
                    continue
                total_cnt += 1
                args = list(case.get("args") or case.get("input_args") or ())
                kwargs = dict(case.get("kwargs") or case.get("input_kwargs") or {})
                exp_exc = case.get("expected_exc") or case.get("raises_type")
                if exp_exc:
                    try:
                        obs = fn_obj(*args, **kwargs)
                        failures.append(
                            _FallbackTestCaseFailure(
                                test_name=f"IO_CASES[{idx}]:{fn_name}",
                                target_symbol=fn_name,
                                error_type="ExpectedExceptionMissing",
                                message=f"Expected {exp_exc}, got {obs!r}",
                                args=args,
                                kwargs=kwargs,
                                expected_exc=str(exp_exc),
                                observed=obs,
                            )
                        )
                    except Exception as exc:
                        if type(exc).__name__ == str(exp_exc) or str(exp_exc) in {
                            c.__name__ for c in type(exc).__mro__
                        }:
                            passed_cnt += 1
                        else:
                            failures.append(
                                _FallbackTestCaseFailure(
                                    test_name=f"IO_CASES[{idx}]:{fn_name}",
                                    target_symbol=fn_name,
                                    error_type=type(exc).__name__,
                                    message=str(exc),
                                    args=args,
                                    kwargs=kwargs,
                                    expected_exc=str(exp_exc),
                                    observed_exc=type(exc).__name__,
                                )
                            )
                else:
                    exp = case.get("expected")
                    try:
                        obs = fn_obj(*args, **kwargs)
                        if obs == exp:
                            passed_cnt += 1
                        else:
                            failures.append(
                                _FallbackTestCaseFailure(
                                    test_name=f"IO_CASES[{idx}]:{fn_name}",
                                    target_symbol=fn_name,
                                    error_type="AssertionError",
                                    message=f"Expected {exp!r}, got {obs!r}",
                                    args=args,
                                    kwargs=kwargs,
                                    expected=exp,
                                    observed=obs,
                                )
                            )
                    except Exception as exc:
                        failures.append(
                            _FallbackTestCaseFailure(
                                test_name=f"IO_CASES[{idx}]:{fn_name}",
                                target_symbol=fn_name,
                                error_type=type(exc).__name__,
                                message=str(exc),
                                args=args,
                                kwargs=kwargs,
                                expected=exp,
                                observed_exc=type(exc).__name__,
                            )
                        )

            for t_name, t_fn in test_fns:
                total_cnt += 1
                try:
                    t_fn()
                    passed_cnt += 1
                except AssertionError as exc:
                    failures.append(
                        _FallbackTestCaseFailure(
                            test_name=t_name,
                            target_symbol=target_name,
                            error_type="AssertionError",
                            message=str(exc) or "AssertionError",
                        )
                    )
                except Exception as exc:
                    failures.append(
                        _FallbackTestCaseFailure(
                            test_name=t_name,
                            target_symbol=target_name,
                            error_type=type(exc).__name__,
                            message=str(exc),
                        )
                    )

            is_ncvm = is_non_crashing_value_mismatch(failures)
            rep = f"{passed_cnt}/{max(1, total_cnt)} {'PASS' if not failures else 'FAIL'}"
            if failures:
                rep += ": " + "; ".join(f"{f.test_name} -> {f.error_type}: {f.message}" for f in failures[:4])
            conflicts = (
                build_conflict_reports(
                    target_node or {"name": target_name},
                    failures,
                    test_code=str(test_code_override or ""),
                    raw_trace=rep,
                )
                if (is_ncvm and str(test_source or "").strip() == "m3c")
                else []
            )
            return BehavioralVerificationResult(
                passed=len(failures) == 0,
                report=rep,
                passed_tests=passed_cnt,
                total_tests=max(1, total_cnt),
                stage_reached="behavioral",
                failures=failures,
                is_non_crashing_value_mismatch=is_ncvm,
                conflict_reports=conflicts,
            )

        def build_node_check_fn(
            self,
            node: Any,
            *,
            task_spec: str = "",
            backend: Any = None,
            co_node_specs: Sequence[Any] = (),
            worked_examples: Optional[Sequence[Dict[str, Any]]] = None,
            run_probe_fn: Any = None,
            test_code_override: Optional[str] = None,
            test_source: str = "",
            forbidden_ancestors: Sequence[str] = (),
            allowed_self_methods: Sequence[str] = (),
            target_method_name: Optional[str] = None,
        ) -> Callable[..., Tuple[bool, str]]:
            del task_spec, backend, co_node_specs, run_probe_fn, forbidden_ancestors, allowed_self_methods, target_method_name
            target_name = str(_spec_attr(node, "name", "") or "")

            def _check(eval_code: str, isolated_code: str = "") -> Tuple[bool, str]:
                del isolated_code
                res = self._exec_cases(
                    eval_code,
                    target_node=node,
                    target_name=target_name,
                    worked_examples=worked_examples,
                    test_code_override=test_code_override,
                    test_source=test_source,
                )
                _check.last_result = res  # type: ignore[attr-defined]
                return res.passed, res.report

            _check.last_result = None  # type: ignore[attr-defined]
            return _check

        def verify_module(
            self,
            nodes: Sequence[Any],
            assembled_code: str,
            *,
            task_spec: str = "",
            backend: Any = None,
            worked_examples: Optional[Sequence[Dict[str, Any]]] = None,
            run_probe_fn: Any = None,
            test_code_override: Optional[str] = None,
            test_source: str = "",
        ) -> BehavioralVerificationResult:
            del task_spec, backend, run_probe_fn
            root_sym = next(
                (
                    str(_spec_attr(n, "name", "") or "")
                    for n in nodes
                    if str(_spec_attr(n, "kind", "") or "").lower() != "package"
                ),
                "",
            )
            return self._exec_cases(
                assembled_code,
                target_node=nodes[0] if nodes else {"name": root_sym},
                target_name=root_sym,
                worked_examples=worked_examples,
                test_code_override=test_code_override,
                test_source=test_source,
            )


def _import_mech_solvers_m4():
    for loader in (
        lambda: __import__(f"{__package__.rsplit('.', 1)[0]}.laboratory.mechanical_solvers", fromlist=["BranchHoleSpec"])
        if __package__ and "." in __package__
        else None,
        lambda: __import__("Research.pyramid_graph_model.laboratory.mechanical_solvers", fromlist=["BranchHoleSpec"]),
        lambda: __import__("laboratory.mechanical_solvers", fromlist=["BranchHoleSpec"]),
        lambda: __import__("Research.pyramid_graph_model.leaf_solver_witness_bridge", fromlist=["BranchHoleSpec"]),
    ):
        try:
            mod = loader()
            if mod is not None:
                return (
                    mod.BranchHoleSpec,
                    mod.build_hole_spec_from_witnesses,
                    mod.parse_structured_witness_report,
                    mod.solve_leaf_or_branch_with_mechanical_board,
                )
        except Exception:
            continue
    raise ImportError("No mechanical_solvers module available")


try:  # noqa: E402
    (
        BranchHoleSpec,
        build_hole_spec_from_witnesses,
        parse_structured_witness_report,
        solve_leaf_or_branch_with_mechanical_board,
    ) = _import_mech_solvers_m4()
except ImportError:

    @dataclass
    class BranchHoleSpec:  # type: ignore[no-redef]
        hole_id: str = ""
        super_node_id: str = ""
        fn_name: str = ""
        param_names: List[str] = field(default_factory=list)
        signature: str = ""
        witnesses: List[Any] = field(default_factory=list)

    def build_hole_spec_from_witnesses(**kwargs: Any) -> BranchHoleSpec:  # type: ignore[no-redef]
        return BranchHoleSpec(**{k: v for k, v in kwargs.items() if k in BranchHoleSpec.__dataclass_fields__})

    def parse_structured_witness_report(report: str) -> List[Any]:  # type: ignore[no-redef]
        del report
        return []

    def solve_leaf_or_branch_with_mechanical_board(*args: Any, **kwargs: Any) -> Any:  # type: ignore[no-redef]
        del args, kwargs
        return SimpleNamespace(solved=False, normalized_atomic_code="", winning_solver="", pool_passed=0, pool_total=0)


def _import_optional_mod(*names: str) -> Any:
    for mod_name in names:
        try:
            return __import__(mod_name, fromlist=["_"])
        except ImportError:
            continue
    return None


_pkg_pfx = f"{__package__.rsplit('.', 1)[0]}." if __package__ and "." in __package__ else ""
_pillar3_bav = _import_optional_mod(
    *(p for p in (f"{_pkg_pfx}laboratory.blame_and_verdict" if _pkg_pfx else "", "Research.pyramid_graph_model.laboratory.blame_and_verdict", "laboratory.blame_and_verdict") if p)
)
_pillar3_runner = _P3_CR_MOD or _import_optional_mod(
    *(p for p in (f"{_pkg_pfx}laboratory.code_runner" if _pkg_pfx else "", "Research.pyramid_graph_model.laboratory.code_runner", "laboratory.code_runner") if p)
)
_pillar3_solvers = _import_optional_mod(
    *(p for p in (f"{_pkg_pfx}laboratory.mechanical_solvers" if _pkg_pfx else "", "Research.pyramid_graph_model.laboratory.mechanical_solvers", "laboratory.mechanical_solvers") if p)
)
_pillar0_belief = _import_optional_mod(
    *(p for p in (f"{_pkg_pfx}rcg.belief_revision" if _pkg_pfx else "", "Research.pyramid_graph_model.rcg.belief_revision", "rcg.belief_revision") if p)
)

_compat_localize_failing_symbols = (
    getattr(_pillar3_bav, "localize_failing_symbols", None) if _pillar3_bav is not None else None
)
if _compat_localize_failing_symbols is None:
    try:  # pragma: no cover - compat localization helper
        from Research.proto_graph_model.m4_lab_toolset import localize_failing_symbols as _compat_localize_failing_symbols
    except ImportError:
        _compat_localize_failing_symbols = None


# ---------------------------------------------------------------------------
# Data Shapes
# ---------------------------------------------------------------------------


@dataclass
class NodeVerificationOutcome:
    """Outcome of per-node bottom-up verification and repair tracking."""

    node_id: str
    symbol_name: str
    passed: bool
    code: str
    repair_rounds_used: int = 0
    focal_3d_escalations: int = 0
    copy_inertia_strikes: int = 0
    resplit_requested: bool = False
    callable_profiles: List[Dict[str, Any]] = field(default_factory=list)
    negative_constraints: List[Dict[str, Any]] = field(default_factory=list)
    diagnoses: List[Dict[str, Any]] = field(default_factory=list)
    belief_revision: Dict[str, Any] = field(default_factory=dict)
    report: str = ""
    certainty_u: float = 0.65
    structural_only: bool = False
    certainty_tier: str = ""
    direct_weight: float = 1.0
    is_non_crashing_value_mismatch: bool = False
    conflict_reports: List[Dict[str, Any]] = field(default_factory=list)
    m4_llm_calls: int = 0
    propose_global_updates: List[Dict[str, Any]] = field(default_factory=list)
    outbound_messages: List[Dict[str, Any]] = field(default_factory=list)
    implicated_subnode_repairs: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    observation_ref: str = ""
    proposal_ref: str = ""
    blame_refs: List[str] = field(default_factory=list)
    conflict_refs: List[str] = field(default_factory=list)
    verdict_envelope: Optional[RCGReferenceEnvelope] = None


@dataclass
class ProposeGlobalUpdate:
    """Pure M4 proposal packet emitted for MindsEye adjudication (`rcg_global`)."""

    source_module: str = "laboratory"
    target_aor: str = "rcg_global"
    node_id: str = ""
    symbol_name: str = ""
    verified: bool = False
    certainty_u: float = 0.5
    structural_only: bool = False
    callable_profiles: List[Dict[str, Any]] = field(default_factory=list)
    negative_constraints: List[Dict[str, Any]] = field(default_factory=list)
    diagnoses: List[Dict[str, Any]] = field(default_factory=list)
    failure_witnesses: List[str] = field(default_factory=list)
    verdict_note: str = ""
    solver_proven: bool = False
    winning_solver: str = ""
    pool_passed: int = 0
    pool_total: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize proposal payload into a JSON-friendly dictionary."""
        return asdict(self)


@dataclass
class LabVerdict:
    """Pure M4 verification verdict with zero mutations to M3A/M3B or RCG globals."""

    node_id: str
    symbol_name: str
    passed: bool
    report: str
    counterexample_trace: str = ""
    concrete_evidence: str = ""
    certainty_u: float = 0.5
    structural_only: bool = False
    certainty_tier: str = ""
    direct_weight: float = 1.0
    callable_profiles: List[Dict[str, Any]] = field(default_factory=list)
    negative_constraints: List[Dict[str, Any]] = field(default_factory=list)
    belief_revision: Dict[str, Any] = field(default_factory=dict)
    mechanical_solution_code: str = ""
    mechanical_solver_name: str = ""
    is_non_crashing_value_mismatch: bool = False
    conflict_reports: List[Dict[str, Any]] = field(default_factory=list)
    m4_llm_calls: int = 0
    propose_global_updates: List[Dict[str, Any]] = field(default_factory=list)
    outbound_message: Optional[Dict[str, Any]] = None
    verdict_rcg_ref: str = ""
    proposal_ref: str = ""
    blame_refs: List[str] = field(default_factory=list)
    conflict_refs: List[str] = field(default_factory=list)
    implicated_subnode_ids: List[str] = field(default_factory=list)
    outbound_envelope: Optional[RCGReferenceEnvelope] = None


# ---------------------------------------------------------------------------
# Deterministic Helpers
# ---------------------------------------------------------------------------


def _slugify_uri_part(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(raw or "").strip()).strip("_.")
    return cleaned or "node"


def _spec_attr(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _code_sha(code: str) -> str:
    norm = "\n".join(ln.rstrip() for ln in str(code or "").strip().splitlines())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _hoist_future_imports(raw_src: str) -> str:
    """Hoist `from __future__ import ...` lines to line 1 so concatenated eval modules never SyntaxError."""
    future_lines: List[str] = []
    body_lines: List[str] = []
    for ln in str(raw_src or "").splitlines():
        if ln.strip().startswith("from __future__ import "):
            if ln.strip() not in future_lines:
                future_lines.append(ln.strip())
        else:
            body_lines.append(ln)
    return ("\n".join(future_lines + body_lines).strip() + "\n") if (future_lines or body_lines) else ""


def _collect_unbound_names(
    code_str: str,
    extra_known_globals: Sequence[str] | Set[str] = (),
) -> List[str]:
    """Return sorted unbound identifier names referenced inside function bodies of `code_str`."""
    import builtins

    try:
        tree = ast.parse(str(code_str or ""))
    except SyntaxError:
        return []
    known_top: Set[str] = set(dir(builtins)) | {"True", "False", "None"} | set(extra_known_globals or ())
    known_top |= _extract_defined_names(code_str)
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                known_top.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    known_top.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                for sub in ast.walk(tgt):
                    if isinstance(sub, ast.Name):
                        known_top.add(sub.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            known_top.add(node.target.id)

    unbound: Set[str] = set()

    def _visit_fn(fn_node: ast.FunctionDef | ast.AsyncFunctionDef, outer_bound: Set[str]) -> None:
        local_bound = set(outer_bound)
        for arg_list in (fn_node.args.posonlyargs, fn_node.args.args, fn_node.args.kwonlyargs):
            for a in arg_list:
                local_bound.add(a.arg)
        if fn_node.args.vararg:
            local_bound.add(fn_node.args.vararg.arg)
        if fn_node.args.kwarg:
            local_bound.add(fn_node.args.kwarg.arg)
        nested_fns: List[ast.FunctionDef | ast.AsyncFunctionDef] = []

        def _collect_scope_bindings(node_obj: ast.AST) -> None:
            if isinstance(node_obj, (ast.FunctionDef, ast.AsyncFunctionDef)):
                local_bound.add(node_obj.name)
                nested_fns.append(node_obj)
                return
            if isinstance(node_obj, ast.Lambda):
                return
            if isinstance(node_obj, ast.ClassDef):
                local_bound.add(node_obj.name)
            elif isinstance(node_obj, ast.Name) and isinstance(node_obj.ctx, (ast.Store, ast.Del)):
                local_bound.add(node_obj.id)
            elif isinstance(node_obj, ast.Import):
                for alias in node_obj.names:
                    local_bound.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(node_obj, ast.ImportFrom):
                for alias in node_obj.names:
                    if alias.name != "*":
                        local_bound.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(node_obj, ast.ExceptHandler) and node_obj.name:
                local_bound.add(node_obj.name)
            elif isinstance(node_obj, (ast.Global, ast.Nonlocal)):
                local_bound.update(node_obj.names)
            for sub_ast in ast.iter_child_nodes(node_obj):
                _collect_scope_bindings(sub_ast)

        for st in fn_node.body:
            _collect_scope_bindings(st)

        def _scan_loads(node_obj: ast.AST, scope_bound: Set[str]) -> None:
            if isinstance(node_obj, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return
            if isinstance(node_obj, ast.Lambda):
                lam_bound = set(scope_bound)
                for arg_list in (node_obj.args.posonlyargs, node_obj.args.args, node_obj.args.kwonlyargs):
                    for a in arg_list:
                        lam_bound.add(a.arg)
                if node_obj.args.vararg:
                    lam_bound.add(node_obj.args.vararg.arg)
                if node_obj.args.kwarg:
                    lam_bound.add(node_obj.args.kwarg.arg)
                for d in node_obj.args.defaults + [x for x in node_obj.args.kw_defaults if x is not None]:
                    _scan_loads(d, scope_bound)
                _scan_loads(node_obj.body, lam_bound)
                return
            if isinstance(node_obj, ast.AnnAssign):
                if node_obj.value is not None:
                    _scan_loads(node_obj.value, scope_bound)
                return
            if isinstance(node_obj, ast.Name) and isinstance(node_obj.ctx, ast.Load):
                if node_obj.id not in scope_bound:
                    unbound.add(node_obj.id)
                return
            for sub_ast in ast.iter_child_nodes(node_obj):
                _scan_loads(sub_ast, scope_bound)

        for st in fn_node.body:
            _scan_loads(st, local_bound)
        for nf in nested_fns:
            _visit_fn(nf, local_bound)

    for top_stmt in tree.body:
        if isinstance(top_stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _visit_fn(top_stmt, known_top)
    return sorted(unbound)


def _invoke_node_checks(
    node_checks_fn: Optional[Callable[..., Tuple[bool, str]]],
    eval_code: str,
    isolated_code: str,
) -> Tuple[bool, str]:
    if node_checks_fn is None:
        return True, "STRUCTURAL_ONLY_PASS (1/1): AST compile passed without behavioral checks."
    sig = inspect.signature(node_checks_fn)
    pos_params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(pos_params) >= 2:
        return node_checks_fn(eval_code, isolated_code)
    return node_checks_fn(eval_code)


def _resolve_oop_self_scope(
    node: Any,
    *,
    co_node_specs: Sequence[Any] = (),
    allowed_self_methods: Sequence[str] = (),
    target_method_name: Optional[str] = None,
) -> Tuple[List[str], Optional[str]]:
    """Derive allowed `self.<method>` names and scoped target method name without mutating M3A."""
    meta = _spec_attr(node, "metadata", None)
    if not isinstance(meta, dict):
        meta = {}
    ratified_sym = str(meta.get("ratified_symbol") or "").strip()
    r_cls, r_meth = ("", "")
    if "." in ratified_sym:
        r_cls, r_meth = (p.strip() for p in ratified_sym.split(".", 1))
    owner_cls = str(meta.get("oop_owner_class") or _spec_attr(node, "owner_class", "") or r_cls).strip()
    eff_target: Optional[str] = (
        str(target_method_name).strip()
        if target_method_name is not None and str(target_method_name).strip()
        else None
    )
    if eff_target and owner_cls and "." in eff_target:
        eff_target = eff_target.split(".", 1)[1].strip() or eff_target
    is_cls_method = (
        bool(owner_cls)
        or str(_spec_attr(node, "kind", "") or "").strip().lower() == "method"
        or str(meta.get("calling_form") or "").strip() == "class_method"
    )
    if eff_target is None and is_cls_method:
        eff_target = str(meta.get("oop_method_name") or r_meth or _spec_attr(node, "name", "") or "").strip() or None

    allowed: List[str] = []
    seen: Set[str] = set()

    def _add(nm: str) -> None:
        s = str(nm or "").strip()
        if s and s not in seen:
            seen.add(s)
            allowed.append(s)

    for m in allowed_self_methods or ():
        _add(m)
    if owner_cls:
        if eff_target:
            _add(eff_target)
        for spec in co_node_specs or ():
            s_meta = _spec_attr(spec, "metadata", None)
            if not isinstance(s_meta, dict):
                s_meta = {}
            s_rat = str(s_meta.get("ratified_symbol") or "").strip()
            sr_cls, sr_meth = (p.strip() for p in s_rat.split(".", 1)) if "." in s_rat else ("", "")
            s_owner = str(s_meta.get("oop_owner_class") or _spec_attr(spec, "owner_class", "") or sr_cls).strip()
            if s_owner == owner_cls:
                _add(str(s_meta.get("oop_method_name") or sr_meth or _spec_attr(spec, "name", "") or ""))
    return allowed, eff_target


def _compute_forbidden_upstream(
    node: Any,
    extra_known_globals: Set[str],
    forbidden_upstream: Sequence[str] = (),
) -> Tuple[str, ...]:
    """Collect valid unbuilt identifier symbols that `node` must not call circularly."""
    node_name = str(_spec_attr(node, "name", "") or "").strip()
    seen: Set[str] = set()
    out: List[str] = []
    candidates: List[str] = list(forbidden_upstream or ())
    raw_sup = str(_spec_attr(node, "super_node", "") or _spec_attr(node, "super_node_id", "") or "").strip()
    if raw_sup:
        if raw_sup.startswith("@rcg/"):
            raw_sup = raw_sup.rsplit("/", 1)[-1].strip()
        candidates.append(raw_sup)
    for raw in candidates:
        sym = str(raw or "").strip()
        if not sym or sym == "root" or sym == node_name or sym in extra_known_globals:
            continue
        if not sym.isidentifier():
            continue
        if sym not in seen:
            seen.add(sym)
            out.append(sym)
    return tuple(out)


def _check_composer_ast_delegation(
    isolated_code: str,
    node: Any,
    direct_sub_nodes: Sequence[Any],
    assembled_deps_code: str = "",
) -> Optional[str]:
    """Enforce that non-leaf composers call verified worker sub_nodes instead of inlining or returning constants."""
    if _spec_attr(node, "in_file", True) or not direct_sub_nodes:
        return None
    fn_name = str(_spec_attr(node, "name", "") or "").strip()
    if not fn_name or fn_name.endswith(("Error", "Exception")):
        return None
    try:
        tree = ast.parse(str(isolated_code or ""))
    except SyntaxError:
        return None
    fn_node = next(
        (n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == fn_name),
        None,
    )
    if fn_node is None:
        return None

    called_names: List[str] = []
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name):
                called_names.append(sub.func.id)
            elif isinstance(sub.func, ast.Attribute):
                called_names.append(sub.func.attr)

    sub_infos: List[Tuple[str, str]] = []
    for sn in direct_sub_nodes:
        sn_name = str(_spec_attr(sn, "name", "") or (sn if isinstance(sn, str) else "")).strip()
        sn_sig = str(_spec_attr(sn, "signature", "") or _spec_attr(sn, "contract_signature", "") or "").strip()
        if sn_name:
            sub_infos.append((sn_name, sn_sig))
    if not sub_infos:
        return None

    transitively_called: Set[str] = set()
    sub_name_set = {nm for nm, _ in sub_infos}
    if str(assembled_deps_code or "").strip():
        try:
            deps_tree = ast.parse(assembled_deps_code)
            for dep_fn in deps_tree.body:
                if isinstance(dep_fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and dep_fn.name in sub_name_set:
                    for sub_call in ast.walk(dep_fn):
                        if isinstance(sub_call, ast.Call):
                            callee = (
                                sub_call.func.id
                                if isinstance(sub_call.func, ast.Name)
                                else (sub_call.func.attr if isinstance(sub_call.func, ast.Attribute) else "")
                            )
                            if callee and callee != dep_fn.name and callee in sub_name_set:
                                transitively_called.add(callee)
        except SyntaxError:
            pass

    stage_word_tokens = {
        "eval", "evaluate", "evaluator", "parse", "parser",
        "process", "processor", "run", "runner", "compute",
        "execute", "executor", "solve", "dispatch",
    }
    stage_workers = [
        (nm, sig)
        for nm, sig in sub_infos
        if nm not in transitively_called
        and bool(set(re.findall(r"[a-z0-9]+", nm.lower())) & stage_word_tokens)
    ]
    non_transitive_subs = [(nm, sig) for nm, sig in sub_infos if nm not in transitively_called]
    required_workers = stage_workers if stage_workers else (non_transitive_subs[:1] or sub_infos[:1])
    called_set = set(called_names)

    body_stmts = [
        st
        for st in fn_node.body
        if not (isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str))
    ]
    returns_only_const = (
        len(body_stmts) == 1
        and isinstance(body_stmts[0], ast.Return)
        and isinstance(body_stmts[0].value, ast.Constant)
    )

    missing_workers = [nm for nm, _ in required_workers if nm not in called_set]
    if returns_only_const or missing_workers:
        primary_nm = missing_workers[0] if missing_workers else required_workers[0][0]
        return (
            f"ConcreteLabAssertionFailure ({fn_name}): Composer {fn_name} MUST call verified sub_node "
            f"{primary_nm}(...) instead of inlining or returning a constant!"
        )
    return None


def classify_structural_vs_behavioral_tier(
    *,
    passed: bool,
    behavioral_cases_executed: int,
    u_cont: float,
    solver_proven: bool = False,
    is_exception_class: bool = False,
    verified_shield_active: bool = False,
    stage_reached: str = "",
) -> Dict[str, Any]:
    """Anti-rubber-stamp tier classifier separating empirical behavioral proof from structural-only checks."""
    u_clamped = max(0.0, min(1.0, float(u_cont)))
    eff_cases = max(0, int(behavioral_cases_executed))

    if not passed:
        return {
            "certainty_tier": "behavioral_failed",
            "structural_only": False,
            "certainty_u": min(0.45, u_clamped),
            "direct_weight": 1.00,
            "behavioral_verification_pending_at_super_node": False,
            "needs_blame_and_revision": True,
            "exclude_from_repair_queue": False,
            "m4_llm_calls": 0,
            "stage_reached": stage_reached,
        }

    if is_exception_class:
        return {
            "certainty_tier": "exception_structural_pass",
            "structural_only": True,
            "certainty_u": 0.80,
            "direct_weight": 0.50,
            "behavioral_verification_pending_at_super_node": False,
            "needs_blame_and_revision": False,
            "exclude_from_repair_queue": True,
            "m4_llm_calls": 0,
            "stage_reached": stage_reached,
        }

    if eff_cases > 0 or solver_proven or verified_shield_active:
        cert = 1.0 if (solver_proven or verified_shield_active) else max(0.92, u_clamped)
        return {
            "certainty_tier": "behavioral_proven",
            "structural_only": False,
            "certainty_u": cert,
            "direct_weight": 1.00,
            "behavioral_verification_pending_at_super_node": False,
            "needs_blame_and_revision": False,
            "exclude_from_repair_queue": False,
            "m4_llm_calls": 0,
            "stage_reached": stage_reached,
        }

    return {
        "certainty_tier": "structural_only",
        "structural_only": True,
        "certainty_u": min(0.65, max(0.45, u_clamped)),
        "direct_weight": 0.50,
        "behavioral_verification_pending_at_super_node": True,
        "needs_blame_and_revision": False,
        "exclude_from_repair_queue": False,
        "m4_llm_calls": 0,
        "stage_reached": stage_reached,
    }


def _make_belief_atoms(
    node_id: str,
    symbol_name: str,
    passed: bool,
    certainty_u: float,
    round_idx: int,
    report_snippet: str,
) -> List[BeliefAtom]:
    """Build `BeliefAtom` constraints for `StratifiedMaxSAT` belief revision."""
    sym_ok = z3.Bool(f"ok_{symbol_name}") if z3 is not None else f"ok_{symbol_name}"
    sym_not_ok = z3.Not(sym_ok) if z3 is not None else f"not(ok_{symbol_name})"
    if passed:
        return [
            BeliefAtom(
                belief_id=f"{node_id}::contract",
                formula=sym_ok,
                certainty=max(0.95, float(certainty_u)),
                sacred=True,
                description=f"{symbol_name} satisfies isolated contract",
                node_id=node_id,
            )
        ]
    return [
        BeliefAtom(
            belief_id=f"{node_id}::contract",
            formula=sym_ok,
            certainty=min(0.60, float(certainty_u)),
            sacred=False,
            description=f"{symbol_name} prior contract hypothesis",
            node_id=node_id,
        ),
        BeliefAtom(
            belief_id=f"{node_id}::fault_r{round_idx}",
            formula=sym_not_ok,
            certainty=max(0.85, 1.0 - float(certainty_u)),
            sacred=False,
            description=sanitize_planplan_text(report_snippet[:160]),
            node_id=node_id,
        ),
    ]


def select_repair_target_respecting_shield(
    ordered_ids: Sequence[str],
    nodes_by_id: Dict[str, Any],
    node_outcomes: Dict[str, NodeVerificationOutcome],
    implicated_symbols: Sequence[str],
    failure_report: str,
    repaired_nids_seen: Sequence[str] = (),
    clean_composer_ids: Sequence[str] = (),
) -> Optional[str]:
    """Select the next repair target while strictly shielding already-passing nodes."""
    rep_text = str(failure_report or "")
    implicated_set = {str(s) for s in (implicated_symbols or ()) if str(s)}
    seen_set = {str(nid) for nid in (repaired_nids_seen or ())}
    clean_set = {str(nid) for nid in (clean_composer_ids or ())}

    def _node_sym(nid: str) -> str:
        node = nodes_by_id.get(nid)
        if node is not None:
            return str(_spec_attr(node, "name", "") or "")
        out = node_outcomes.get(nid)
        return str(getattr(out, "symbol_name", "") or "")

    def _is_verified_shielded(nid: str, sym: str) -> bool:
        prior = node_outcomes.get(nid)
        if prior is not None and prior.passed is True:
            if float(getattr(prior, "certainty_u", 0.0)) >= 0.99:
                return True
            if f"in {sym}" not in rep_text and f"{sym}(" not in rep_text:
                return True
        return False

    def _is_non_exc(nid: str) -> bool:
        node = nodes_by_id.get(nid)
        if node is None:
            return True
        kind = str(_spec_attr(node, "kind", "") or "")
        name = str(_spec_attr(node, "name", "") or "")
        return kind != "exception" and not name.endswith(("Error", "Exception"))

    for nid in ordered_ids:
        sym = _node_sym(nid)
        if nid in seen_set or nid in clean_set:
            continue
        if _is_verified_shielded(nid, sym):
            continue
        if sym in implicated_set or nid in implicated_set:
            return nid

    for nid in ordered_ids:
        sym = _node_sym(nid)
        if nid in seen_set or nid in clean_set or not _is_non_exc(nid):
            continue
        if _is_verified_shielded(nid, sym):
            continue
        out = node_outcomes.get(nid)
        if out is None or out.passed is False:
            return nid

    for prefer_non_clean in (True, False):
        for nid in ordered_ids:
            if prefer_non_clean and nid in clean_set:
                continue
            sym = _node_sym(nid)
            if _is_verified_shielded(nid, sym):
                continue
            if sym in implicated_set or nid in implicated_set:
                return nid

    for nid in reversed(list(ordered_ids)):
        sym = _node_sym(nid)
        if _is_verified_shielded(nid, sym):
            continue
        out = node_outcomes.get(nid)
        if out is not None and out.passed is False:
            return nid

    return None


def _register_hub_record(bridge: Any, uri: str, record: Dict[str, Any]) -> None:
    """Write-Before-Send registration supporting both StubRCGBridge and TwoRCGBridge."""
    if bridge is None:
        return
    if hasattr(bridge, "register_node") and callable(bridge.register_node):
        bridge.register_node(uri, record)
    else:
        store = getattr(bridge, "_rcg_ref_store", None)
        if not isinstance(store, dict):
            store = {}
            setattr(bridge, "_rcg_ref_store", store)
        store[uri] = dict(record)
    circuit = getattr(bridge, "circuit", None)
    if circuit is not None and hasattr(circuit, "register_node") and callable(circuit.register_node):
        cert = float(record.get("certainty_u", 0.65))
        status = str(record.get("status", "pending") or "pending")
        if status not in ("pending", "solved", "falsified"):
            status = "solved" if record.get("passed") else ("falsified" if record.get("passed") is False else "pending")
        desig = str(record.get("circuit_designation", "co_node") or "co_node")
        if desig not in ("super_node", "node", "sub_node", "co_node"):
            desig = "co_node"
        circuit.register_node(
            uri,
            designation=desig,
            certainty=cert,
            status=status,
            metadata=dict(record),
        )


def _bind_hub_connector(
    bridge: Any,
    relation: str,
    source_ref: str,
    target_ref: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Bind a typed RCGConnector edge into connector_registry and ActiveRCGCircuit."""
    if bridge is None:
        return
    registry = getattr(bridge, "connector_registry", None)
    if registry is not None:
        if hasattr(registry, "bind") and callable(registry.bind):
            try:
                registry.bind(
                    relation,
                    source_ref,
                    target_ref,
                    commit_epoch=str(getattr(bridge, "current_commit_sha", "") or ""),
                    instance_payload_ref=json.dumps(metadata or {}, sort_keys=True)[:160],
                )
            except Exception:
                pass
        elif isinstance(registry, dict):
            registry.setdefault(source_ref, []).append(
                {
                    "relation": relation,
                    "source": source_ref,
                    "target": target_ref,
                    **(metadata or {}),
                }
            )
    circuit = getattr(bridge, "circuit", None)
    if circuit is not None and hasattr(circuit, "add_edge") and callable(circuit.add_edge):
        try:
            circuit.add_edge(source_ref, target_ref, relation)
        except Exception:
            pass


def _infer_behavioral_cases_count(
    report: str,
    *,
    last_res: Any = None,
    has_behavioral_suite: bool = False,
) -> int:
    """Extract positive behavioral test execution count; structural-only passes return 0."""
    if last_res is not None:
        tot = int(getattr(last_res, "total_tests", 0) or 0)
        stage = str(getattr(last_res, "stage_reached", "") or "")
        if tot > 0 and "STRUCTURAL" not in stage.upper():
            return tot
    rep = str(report or "")
    if "STRUCTURAL_ONLY_PASS" in rep or "STRUCTURAL_OOP_PASS" in rep:
        return 0
    if has_behavioral_suite:
        m = re.search(r"(\d+)\s*/\s*(\d+)\s*(?:PASS|FAIL)", rep, re.IGNORECASE)
        if m:
            return max(1, int(m.group(2)))
        return 1
    return 0


def _fallback_localize_symbols(
    code: str,
    raw_report: str,
    candidate_symbols: Sequence[str],
) -> List[str]:
    if _compat_localize_failing_symbols is not None:
        return list(_compat_localize_failing_symbols(code, raw_report, candidate_symbols))
    rep = str(raw_report or "")
    hits: List[str] = []
    for sym in candidate_symbols:
        s = str(sym or "").strip()
        if not s or s.endswith(("Error", "Exception")):
            continue
        if f"in {s}" in rep or f"{s}(" in rep or re.search(rf"\b{re.escape(s)}\b", rep):
            hits.append(s)
    return hits


# ---------------------------------------------------------------------------
# M4LaboratoryVerificationModule
# ---------------------------------------------------------------------------


class M4LaboratoryVerificationModule:
    """Strictly zero-LLM M4 Laboratory verification module (`m4_llm_calls == 0`)."""

    def __init__(
        self,
        max_isolated_lines: int = MAX_ISOLATED_NODE_LINES,
        *,
        enable_mechanical_leaf_solver: bool = True,
        general_verifier: Optional[Any] = None,
        code_runner: Optional[Any] = None,
        mechanical_solvers: Optional[Any] = None,
        blame_and_verdict: Optional[Any] = None,
        belief_revision: Optional[Any] = None,
    ) -> None:
        self.max_isolated_lines = min(MAX_ISOLATED_NODE_LINES, max(40, int(max_isolated_lines)))
        self.enable_mechanical_leaf_solver = bool(enable_mechanical_leaf_solver)
        self.code_runner = code_runner or _pillar3_runner
        if general_verifier is not None:
            self.general_verifier = general_verifier
        elif hasattr(code_runner, "verify_module"):
            self.general_verifier = code_runner
        elif _pillar3_runner is not None and hasattr(_pillar3_runner, "IsolatedCodeRunner"):
            self.general_verifier = _pillar3_runner.IsolatedCodeRunner()
        else:
            self.general_verifier = GeneralLabVerifier()
        self.mechanical_solvers = mechanical_solvers or _pillar3_solvers
        self.blame_and_verdict = blame_and_verdict or _pillar3_bav
        self.belief_revision = belief_revision or _pillar0_belief
        self.m4_llm_calls: int = 0
        self.last_verdict: Optional[LabVerdict] = None
        self._tried_witness_shas: Set[str] = set()

    def _run_belief_revision(
        self,
        *,
        atoms: Sequence[BeliefAtom],
        m4_lab_toolset: Any,
        bridge: Any,
        passed: bool,
        alpha: float,
        num_rungs: int,
    ) -> Dict[str, Any]:
        circuit = getattr(bridge, "circuit", None) if bridge is not None else None
        if self.belief_revision is not None and hasattr(self.belief_revision, "revise_stratified_beliefs"):
            try:
                rev_res, circuit_rev = self.belief_revision.revise_stratified_beliefs(
                    atoms,
                    circuit=circuit,
                    alpha=alpha,
                    num_rungs=num_rungs,
                )
                return {
                    "revision_result": rev_res.to_dict() if hasattr(rev_res, "to_dict") else dict(rev_res),
                    "circuit_revision": dict(circuit_rev or {}),
                }
            except ImportError:
                pass
        if z3 is not None and m4_lab_toolset is not None and hasattr(m4_lab_toolset, "revise_beliefs"):
            return dict(m4_lab_toolset.revise_beliefs(atoms))
        stiffness = {
            a.belief_id: continuous_stiffness_weight(a.certainty, alpha=alpha, num_rungs=num_rungs)
            for a in atoms
        }
        sorted_atoms = sorted(atoms, key=lambda a: stiffness[a.belief_id], reverse=True)
        surviving = [sorted_atoms[0].belief_id] if sorted_atoms else []
        retracted = [a.belief_id for a in sorted_atoms[1:]] if not passed else []
        return {
            "revision_result": {
                "hard_consistent": True,
                "surviving_belief_ids": surviving,
                "retracted_belief_ids": retracted,
                "stiffness_weights": stiffness,
            },
            "circuit_revision": {"mode": "host_continuum_fallback"},
        }

    def _run_mechanical_hole_via_probe(
        self,
        hole_spec: BranchHoleSpec,
        *,
        node_id: str,
        timeout_s: float,
        leaf_probe_runner: Optional[Callable[[str, str], Tuple[int, str, str]]],
    ) -> Any:
        if self.mechanical_solvers is not None and hasattr(
            self.mechanical_solvers, "dispatch_shared_solver_board"
        ):
            return self.mechanical_solvers.dispatch_shared_solver_board(
                hole_spec,
                node_id=node_id,
                timeout_s=timeout_s,
            )
        if self.mechanical_solvers is not None and hasattr(
            self.mechanical_solvers, "solve_leaf_or_branch_with_mechanical_board"
        ):
            return self.mechanical_solvers.solve_leaf_or_branch_with_mechanical_board(
                hole_spec,
                circuit=None,
                node_id=node_id,
                timeout_s=timeout_s,
            )
        if leaf_probe_runner is None:
            return solve_leaf_or_branch_with_mechanical_board(
                hole_spec,
                circuit=None,
                node_id=node_id,
                timeout_s=timeout_s,
            )
        return solve_leaf_or_branch_with_mechanical_board(
            hole_spec,
            circuit=None,
            node_id=node_id,
            timeout_s=timeout_s,
        )

    def _try_mechanical_5solver_leaf_or_hole(
        self,
        node: Any,
        current_node_code: str,
        assembled_deps_code: str,
        node_checks_fn: Optional[Callable[..., Tuple[bool, str]]],
        failure_report: str,
        *,
        leaf_probe_runner: Optional[Callable[[str, str], Tuple[int, str, str]]] = None,
    ) -> Dict[str, Any]:
        """Try zero-LLM 5-solver mechanical synthesis strictly from structured I/O witnesses."""
        rep_str = str(failure_report or "")
        if "WITNESS_TABLE_JSON:" not in rep_str:
            return {"solved": False}
        parsed_w = parse_structured_witness_report(rep_str)
        if len(parsed_w) < 2:
            return {"solved": False}

        node_id = str(_spec_attr(node, "node_id", "") or "leaf")
        node_name = str(_spec_attr(node, "name", "") or "") or str(parsed_w[0].fn_name or "")
        sig_str = str(_spec_attr(node, "signature", "") or _spec_attr(node, "contract_signature", "") or "")
        defined_globals = _extract_defined_names(assembled_deps_code)

        sig_params: List[str] = []
        try:
            parsed_cur = ast.parse(current_node_code)
            for stmt in parsed_cur.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == node_name:
                    sig_params = [a.arg for a in stmt.args.args]
                    break
        except SyntaxError:
            pass
        if not sig_params:
            sig_params = list(parsed_w[0].param_names)

        hole_spec = build_hole_spec_from_witnesses(
            hole_id=f"{node_id}::leaf",
            super_node_id=node_id,
            fn_name=node_name,
            param_names=sig_params,
            signature=sig_str or f"def {node_name}({', '.join(sig_params)}):",
            witnesses=parsed_w,
        )
        res = self._run_mechanical_hole_via_probe(
            hole_spec,
            node_id=node_id,
            timeout_s=75.0,
            leaf_probe_runner=leaf_probe_runner,
        )
        if getattr(res, "solved", False) and str(getattr(res, "normalized_atomic_code", "") or "").strip():
            try:
                mod = ast.parse(res.normalized_atomic_code)
                kept_chunks: List[str] = []
                for stmt in mod.body:
                    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        if stmt.name in defined_globals and stmt.name != node_name:
                            continue
                        kept_chunks.append(ast.unparse(stmt))
                cand_code = normalize_to_atomic_lines("\n\n".join(kept_chunks).strip() + "\n")
                if len(cand_code.splitlines()) <= self.max_isolated_lines and count_nested_calls_in_expressions(cand_code) == 0:
                    raw_eval = _hoist_future_imports(
                        f"{assembled_deps_code.rstrip()}\n\n{cand_code}"
                        if str(assembled_deps_code or "").strip()
                        else cand_code
                    )
                    if node_checks_fn is None:
                        return {"solved": True, "code": cand_code, "res": res}
                    chk_ok, chk_rep = _invoke_node_checks(node_checks_fn, raw_eval, cand_code)
                    if chk_ok:
                        return {"solved": True, "code": cand_code, "res": res, "report": chk_rep}
            except Exception:
                pass
        return {"solved": False}

    def _classify_tier(
        self,
        *,
        passed: bool,
        behavioral_cases_executed: int,
        u_cont: float,
        solver_proven: bool = False,
        is_exception_class: bool = False,
        verified_shield_active: bool = False,
        stage_reached: str = "",
    ) -> Dict[str, Any]:
        if self.blame_and_verdict is not None and hasattr(
            self.blame_and_verdict, "classify_structural_vs_behavioral_tier"
        ):
            return dict(
                self.blame_and_verdict.classify_structural_vs_behavioral_tier(
                    passed=passed,
                    behavioral_cases_executed=behavioral_cases_executed,
                    u_cont=u_cont,
                    solver_proven=solver_proven,
                    is_exception_class=is_exception_class,
                    verified_shield_active=verified_shield_active,
                    stage_reached=stage_reached,
                )
            )
        return classify_structural_vs_behavioral_tier(
            passed=passed,
            behavioral_cases_executed=behavioral_cases_executed,
            u_cont=u_cont,
            solver_proven=solver_proven,
            is_exception_class=is_exception_class,
            verified_shield_active=verified_shield_active,
            stage_reached=stage_reached,
        )

    def _extract_bundle_inputs(
        self,
        bundle: DereferencedEnvelopeBundle,
    ) -> Dict[str, Any]:
        """Extract structured verification inputs from a dereferenced envelope bundle."""
        target_rec = dict(bundle.target_record or {})
        refs_map = dict(bundle.referenced_records or {})
        raw_node_obj = target_rec.get("node_spec") or target_rec
        node_id = str(_spec_attr(raw_node_obj, "node_id", "") or target_rec.get("node_id") or bundle.envelope.target_ref)
        node_name = str(
            _spec_attr(raw_node_obj, "name", "")
            or target_rec.get("symbol_name")
            or bundle.envelope.target_ref.rsplit("/", 1)[-1]
        )
        if isinstance(raw_node_obj, dict):
            node_obj: Any = dict(raw_node_obj)
            node_obj.setdefault("name", node_name)
            node_obj.setdefault("node_id", node_id)
            if "in_file" not in node_obj:
                node_obj["in_file"] = not bool(node_obj.get("sub_node_ids"))
        else:
            node_obj = raw_node_obj

        # Prefer ratified metadata/node_spec from any matching @rcg/plan/<nid> record in bundle
        target_plan_uri = ""
        plan_candidates = [
            (uri, rec)
            for uri, rec in refs_map.items()
            if uri != bundle.envelope.target_ref and str(uri).startswith("@rcg/plan/") and isinstance(rec, dict)
        ]
        matched_plan: Optional[Tuple[str, Dict[str, Any]]] = None
        for p_uri, p_rec in plan_candidates:
            p_spec = p_rec.get("node_spec") or p_rec
            p_nid = str(_spec_attr(p_spec, "node_id", "") or p_rec.get("node_id") or "").strip()
            p_name = str(_spec_attr(p_spec, "name", "") or p_rec.get("name") or "").strip()
            if (p_nid and p_nid == node_id) or (p_name and p_name == node_name):
                matched_plan = (p_uri, p_rec)
                break
        if matched_plan is None and len(plan_candidates) == 1:
            matched_plan = plan_candidates[0]
        if matched_plan is not None:
            target_plan_uri, plan_rec = matched_plan
            plan_spec = plan_rec.get("node_spec") or plan_rec
            plan_meta: Dict[str, Any] = {}
            if isinstance(plan_rec.get("metadata"), dict):
                plan_meta.update(plan_rec["metadata"])
            spec_meta = _spec_attr(plan_spec, "metadata", None)
            if isinstance(spec_meta, dict):
                plan_meta.update(spec_meta)
            if isinstance(node_obj, dict):
                merged_meta = dict(node_obj.get("metadata") or {})
                merged_meta.update(plan_meta)
                node_obj["metadata"] = merged_meta
                for fld in ("signature", "kind", "owner_class"):
                    if not node_obj.get(fld) and _spec_attr(plan_spec, fld, None):
                        node_obj[fld] = _spec_attr(plan_spec, fld)
            elif plan_meta:
                cur_meta = _spec_attr(node_obj, "metadata", None)
                if isinstance(cur_meta, dict):
                    cur_meta.update(plan_meta)

        node_code = str(
            target_rec.get("code")
            or target_rec.get("source")
            or target_rec.get("rcg1_spec")
            or ""
        )
        explicit_deps_chunks: List[str] = []
        sibling_deps_chunks: List[str] = []

        test_code_override: Optional[str] = target_rec.get("test_code")
        test_source: str = str(target_rec.get("test_source") or "")
        worked_examples: List[Dict[str, Any]] = list(target_rec.get("worked_examples") or [])
        direct_sub_nodes: List[Any] = list(target_rec.get("direct_sub_nodes") or [])
        co_node_specs: List[Any] = list(target_rec.get("co_node_specs") or [])
        sub_nodes_map: Dict[str, Any] = {}

        for uri, rec in refs_map.items():
            if uri == bundle.envelope.target_ref or uri == target_plan_uri or not isinstance(rec, dict):
                continue
            kind = str(rec.get("kind") or "").lower()
            if uri.startswith("@rcg/tests/") or uri.startswith("@rcg/test/") or kind == "test":
                if rec.get("test_code") and test_code_override is None:
                    test_code_override = str(rec["test_code"])
                    test_source = str(rec.get("test_source") or "m3c")
            elif uri.startswith("@rcg/input_analysis/data/") or kind == "data":
                ex_by_sym = rec.get("worked_examples_by_symbol")
                if isinstance(ex_by_sym, dict) and node_name in ex_by_sym:
                    worked_examples.extend(list(ex_by_sym[node_name] or ()))
                elif isinstance(rec.get("worked_examples"), list):
                    worked_examples.extend(rec["worked_examples"])
            elif uri.startswith("@rcg/code/deps/") or kind in ("dependency_code", "deps"):
                if rec.get("code"):
                    explicit_deps_chunks.append(str(rec["code"]))
            elif rec.get("node_spec") is not None or rec.get("kind") in ("sub_node", "co_node", "node", "method", "function"):
                spec_entry = rec.get("node_spec") or rec
                sid = str(_spec_attr(spec_entry, "node_id", "") or uri)
                sub_nodes_map[sid] = spec_entry
                if rec.get("code") and uri != bundle.envelope.target_ref:
                    sibling_deps_chunks.append(str(rec["code"]))

        raw_deps_chunks: List[str] = list(explicit_deps_chunks)
        if not raw_deps_chunks and target_rec.get("assembled_deps_code"):
            raw_deps_chunks.append(str(target_rec["assembled_deps_code"]))
        raw_deps_chunks.extend(sibling_deps_chunks)

        # Deduplicate dependency chunks by exact trimmed source AND AST top-level symbol names
        # so multi-wave preambles never trigger synthetic duplicate-definition failures.
        dedup_chunks: List[str] = []
        seen_chunk_texts: Set[str] = set()
        seen_top_symbols: Set[str] = set()
        seen_import_lines: Set[str] = set()
        for raw_chunk in raw_deps_chunks:
            chunk = str(raw_chunk or "").strip()
            if not chunk or chunk in seen_chunk_texts:
                continue
            seen_chunk_texts.add(chunk)
            try:
                c_tree = ast.parse(chunk)
            except SyntaxError:
                dedup_chunks.append(chunk)
                continue
            lines = chunk.splitlines()
            kept_stmts: List[str] = []
            for stmt in c_tree.body:
                s_ln = int(stmt.lineno)
                decs = getattr(stmt, "decorator_list", None) or []
                if decs:
                    s_ln = min(s_ln, *(int(d.lineno) for d in decs))
                e_ln = int(getattr(stmt, "end_lineno", stmt.lineno))
                seg = "\n".join(lines[s_ln - 1 : e_ln]).strip()
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if stmt.name in seen_top_symbols:
                        continue
                    seen_top_symbols.add(stmt.name)
                    kept_stmts.append(seg)
                elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
                    if seg in seen_import_lines:
                        continue
                    seen_import_lines.add(seg)
                    kept_stmts.append(seg)
                else:
                    kept_stmts.append(seg)
            merged_chunk = "\n\n".join(s for s in kept_stmts if s).strip()
            if merged_chunk:
                dedup_chunks.append(merged_chunk)
        deps_chunks = dedup_chunks

        for sid in _spec_attr(node_obj, "sub_node_ids", ()) or ():
            if sid in sub_nodes_map and sub_nodes_map[sid] not in direct_sub_nodes:
                direct_sub_nodes.append(sub_nodes_map[sid])

        normalized_examples: List[Dict[str, Any]] = []
        for ex in worked_examples:
            if not isinstance(ex, dict):
                continue
            item = dict(ex)
            if "args" not in item and "input_args" in item:
                item["args"] = list(item.get("input_args") or ())
            if "kwargs" not in item and "input_kwargs" in item:
                item["kwargs"] = dict(item.get("input_kwargs") or {})
            if "expected_exc" not in item and item.get("raises_type"):
                item["expected_exc"] = str(item["raises_type"])
            normalized_examples.append(item)

        return {
            "node": node_obj,
            "node_id": node_id,
            "node_name": node_name,
            "node_code": node_code,
            "assembled_deps_code": "\n\n".join(c.strip() for c in deps_chunks if str(c).strip()),
            "test_code_override": test_code_override,
            "test_source": test_source,
            "worked_examples": normalized_examples or None,
            "direct_sub_nodes": direct_sub_nodes,
            "co_node_specs": co_node_specs,
            "node_checks_fn": target_rec.get("node_checks_fn"),
            "forbidden_upstream": tuple(target_rec.get("forbidden_upstream") or target_rec.get("forbidden_ancestors") or ()),
            "allowed_self_methods": tuple(target_rec.get("allowed_self_methods") or ()),
            "target_method_name": target_rec.get("target_method_name"),
            "node_outcomes": dict(target_rec.get("node_outcomes") or {}),
            "repair_report": str(target_rec.get("repair_report") or ""),
            "prior_certainty_u": float(target_rec.get("certainty_u", 0.0) or 0.0),
            "prior_passed": bool(target_rec.get("prior_passed", False)),
        }

    def verify_node_bottom_up(
        self,
        envelope: RCGReferenceEnvelope,
        *,
        bridge: Any,
        m4_lab_toolset: Any = None,
        round_idx: int = 0,
        leaf_probe_runner: Optional[Callable[[str, str], Tuple[int, str, str]]] = None,
        verified_shield: bool = False,
    ) -> RCGReferenceEnvelope:
        """Verify one isolated node strictly from an inbound RCGReferenceEnvelope with m4_llm_calls == 0."""
        assert self.m4_llm_calls == 0
        assert_reference_only_envelope(envelope, bridge=bridge, verify_registered=True)
        bundle = dereference_envelope_bundle(envelope, bridge, verify_registered=True)
        ctx = self._extract_bundle_inputs(bundle)

        node = ctx["node"]
        node_id = ctx["node_id"]
        node_name = ctx["node_name"]
        node_slug = _slugify_uri_part(node_id)
        obs_ref = f"@rcg/lab/observation/{node_slug}/r{int(round_idx)}"
        prop_ref = f"@rcg/lab/proposal/{node_slug}/r{int(round_idx)}"

        if verified_shield:
            tier = self._classify_tier(
                passed=True,
                behavioral_cases_executed=1,
                u_cont=1.0,
                verified_shield_active=True,
                stage_reached="verified_shield",
            )
            note = f"Verified-node shield active; preserved prior passing code for {node_name}."
            proposal = ProposeGlobalUpdate(
                node_id=node_id,
                symbol_name=node_name,
                verified=True,
                certainty_u=float(tier["certainty_u"]),
                structural_only=False,
                verdict_note=note,
            ).to_dict()
            _register_hub_record(
                bridge,
                obs_ref,
                {
                    "kind": "lab_observation",
                    "node_id": node_id,
                    "symbol_name": node_name,
                    "passed": True,
                    "certainty_u": float(tier["certainty_u"]),
                    "certainty_tier": tier["certainty_tier"],
                    "structural_only": False,
                    "direct_weight": float(tier["direct_weight"]),
                    "rung": 0,
                    "advisory_source": False,
                    "report": note,
                    "code": ctx["node_code"],
                    "status": "solved",
                    "m4_llm_calls": 0,
                },
            )
            _register_hub_record(bridge, prop_ref, {"kind": "lab_proposal", **proposal, "status": "solved"})
            _bind_hub_connector(bridge, "observation_of", obs_ref, bundle.envelope.target_ref)
            verdict = LabVerdict(
                node_id=node_id,
                symbol_name=node_name,
                passed=True,
                report=note,
                certainty_u=float(tier["certainty_u"]),
                structural_only=False,
                certainty_tier=tier["certainty_tier"],
                direct_weight=float(tier["direct_weight"]),
                m4_llm_calls=0,
                propose_global_updates=[proposal],
                verdict_rcg_ref=obs_ref,
                proposal_ref=prop_ref,
            )
            out_env = build_reference_envelope(
                sender_module="laboratory",
                receiver_module="operations_coordinating",
                target_ref=obs_ref,
                ref_ids=(prop_ref,),
                relation="reports_verdict",
                intent="verify_node",
                tick=int(envelope.tick) + 1,
                bridge=bridge,
                verify_registered=True,
            )
            verdict.outbound_envelope = out_env
            self.last_verdict = verdict
            return out_env

        isolated_code = str(ctx["node_code"] or "").strip() + "\n"
        is_exc = is_exception_node(node)
        if not is_exc:
            if len(isolated_code.splitlines()) > self.max_isolated_lines:
                try:
                    compact = ast.unparse(ast.parse(isolated_code)).strip() + "\n"
                    if len(compact.splitlines()) <= self.max_isolated_lines:
                        isolated_code = compact
                except Exception:
                    pass
            if len(isolated_code.splitlines()) > self.max_isolated_lines + 15:
                raise ValueError(
                    f"Refusing monolithic verification for {node_name}: "
                    f"{len(isolated_code.splitlines())} > {self.max_isolated_lines + 15} lines"
                )

        deps_src = str(ctx["assembled_deps_code"] or "").strip()
        if is_component_class_node(node) and deps_src and node_name in _extract_defined_names(deps_src):
            eval_code = _hoist_future_imports(deps_src + "\n")
        else:
            if deps_src:
                cand_defs = _extract_defined_names(isolated_code)
                if cand_defs:
                    try:
                        d_tree = ast.parse(deps_src)
                        d_lines = deps_src.splitlines()
                        kept_d: List[str] = []
                        for stmt in d_tree.body:
                            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and stmt.name in cand_defs:
                                continue
                            s_ln = int(stmt.lineno)
                            decs = getattr(stmt, "decorator_list", None) or []
                            if decs:
                                s_ln = min(s_ln, *(int(d.lineno) for d in decs))
                            e_ln = int(getattr(stmt, "end_lineno", stmt.lineno))
                            kept_d.append("\n".join(d_lines[s_ln - 1 : e_ln]).strip())
                        deps_src = "\n\n".join(s for s in kept_d if s).strip()
                    except SyntaxError:
                        pass
            eval_code = _hoist_future_imports(
                f"{deps_src}\n\n{isolated_code}" if deps_src else isolated_code
            )

        extra_known_globals = _extract_defined_names(deps_src)
        eff_forbidden_upstream = _compute_forbidden_upstream(
            node,
            extra_known_globals,
            forbidden_upstream=ctx["forbidden_upstream"],
        )
        eff_allowed_self, eff_target_method = _resolve_oop_self_scope(
            node,
            co_node_specs=ctx["co_node_specs"] or ctx["direct_sub_nodes"],
            allowed_self_methods=ctx["allowed_self_methods"],
            target_method_name=ctx["target_method_name"],
        )

        effective_checks_fn = ctx["node_checks_fn"]
        has_behavioral_suite = bool(
            effective_checks_fn is not None
            or ctx["test_code_override"] is not None
            or ctx["worked_examples"]
        )
        if effective_checks_fn is None and (
            ctx["test_code_override"] is not None
            or ctx["worked_examples"]
            or is_exc
            or is_component_class_node(node)
        ):
            effective_checks_fn = self.general_verifier.build_node_check_fn(
                node,
                task_spec="",
                backend=None,
                co_node_specs=ctx["co_node_specs"] or ctx["direct_sub_nodes"],
                worked_examples=ctx["worked_examples"],
                run_probe_fn=leaf_probe_runner,
                test_code_override=ctx["test_code_override"],
                test_source=ctx["test_source"],
                forbidden_ancestors=eff_forbidden_upstream,
                allowed_self_methods=eff_allowed_self,
                target_method_name=eff_target_method,
            )

        def _base_hook(_wrapped_code: str, _msgs: List[Any]) -> Tuple[bool, str]:
            try:
                ast.parse(isolated_code)
            except SyntaxError as exc:
                return False, f"SyntaxError: {exc} in {node_name}"
            unbound_errs = _collect_unbound_names(isolated_code, extra_known_globals)
            if unbound_errs:
                return False, f"NameError: unbound identifier(s) {', '.join(unbound_errs)} in {node_name}"
            oop_ok, oop_errs = run_oop_safety_gate(
                isolated_code,
                forbidden_ancestors=eff_forbidden_upstream,
                check_duplicate_top_level=True,
                allowed_self_methods=eff_allowed_self,
                target_method_name=eff_target_method,
            )
            if not oop_ok:
                return False, f"OOPSafetyGateError in {node_name}: {'; '.join(oop_errs)}"
            deleg_err = _check_composer_ast_delegation(
                isolated_code,
                node,
                ctx["direct_sub_nodes"],
                deps_src,
            )
            if deleg_err is not None:
                return False, deleg_err
            if (
                not is_exc
                and not is_component_class_node(node)
                and str(_spec_attr(node, "kind", "") or "").strip().lower() != "class"
                and is_unimplemented_stub_function(isolated_code, eff_target_method or node_name)
            ):
                return False, f"0/1 PASS: {eff_target_method or node_name} is an unimplemented stub"
            return _invoke_node_checks(effective_checks_fn, eval_code, isolated_code)

        if m4_lab_toolset is not None and hasattr(m4_lab_toolset, "evaluate_and_enrich"):
            ok, enriched_report, details = m4_lab_toolset.evaluate_and_enrich(
                eval_code,
                base_tool_hook=_base_hook,
                required_symbols=[node_name],
                cycle_idx=int(round_idx) + 1,
                target_symbols=[node_name],
                worked_examples_by_symbol=(
                    {node_name: list(ctx["worked_examples"])} if ctx["worked_examples"] else None
                ),
            )
        else:
            ok, enriched_report = _base_hook(eval_code, [])
            details = {"mechanical_runs": []}

        last_res = getattr(effective_checks_fn, "last_result", None) if effective_checks_fn is not None else None
        is_ncvm = (not ok) and bool(getattr(last_res, "is_non_crashing_value_mismatch", False))
        raw_conflicts = list(getattr(last_res, "conflict_reports", ()) or ()) if not ok else []
        conflict_dicts: List[Dict[str, Any]] = [
            c.to_dict() if hasattr(c, "to_dict") else dict(c) for c in raw_conflicts
        ]
        if (
            is_ncvm
            and str(ctx["test_source"] or "").strip() == "m3c"
            and not conflict_dicts
            and last_res is not None
        ):
            conflict_dicts = [
                c.to_dict()
                for c in build_conflict_reports(
                    node,
                    getattr(last_res, "failures", ()),
                    test_code=str(ctx["test_code_override"] or ""),
                    raw_trace=enriched_report,
                )
            ]

        callable_profiles: List[Dict[str, Any]] = []
        negative_constraints: List[Dict[str, Any]] = []
        for mrun in details.get("mechanical_runs") or []:
            for cp in mrun.get("callable_profiles") or []:
                if cp not in callable_profiles:
                    callable_profiles.append(cp)
            for nc in mrun.get("negative_constraints") or []:
                if nc not in negative_constraints:
                    negative_constraints.append(nc)

        parsed_report_witnesses: List[Any] = []
        if "WITNESS_TABLE_JSON:" in str(enriched_report or "") and not ctx["worked_examples"]:
            try:
                parsed_report_witnesses = parse_structured_witness_report(enriched_report)
            except Exception:
                parsed_report_witnesses = []
            if parsed_report_witnesses:
                w_profile = {
                    "symbol": node_name,
                    "origin": "witness_table",
                    "witness_count": len(parsed_report_witnesses),
                    "passed_count": sum(1 for w in parsed_report_witnesses if w.passed is True),
                    "witnesses": [w.to_witness_dict() for w in parsed_report_witnesses[:8]],
                }
                if w_profile not in callable_profiles:
                    callable_profiles.append(w_profile)

        eff_alpha = float(getattr(bridge, "alpha", 0.65))
        eff_rungs = int(getattr(bridge, "num_rungs", 4))
        u_raw = float(
            ctx["prior_certainty_u"]
            if ctx["prior_certainty_u"] > 0.0
            else (0.92 if ok else 0.35)
        )
        u_cont = float(stepping_certainty_continuum(u_raw, alpha=eff_alpha, num_rungs=eff_rungs))
        atoms = _make_belief_atoms(
            node_id,
            node_name,
            ok,
            u_cont,
            round_idx,
            enriched_report,
        )
        belief_rev = self._run_belief_revision(
            atoms=atoms,
            m4_lab_toolset=m4_lab_toolset,
            bridge=bridge,
            passed=ok,
            alpha=eff_alpha,
            num_rungs=eff_rungs,
        )

        # Witness-backed mechanical 5-solver attempt when failing.
        mechanical_code = ""
        winning_solver = ""
        pool_passed = 0
        pool_total = 0
        solver_proven = False
        if not ok and self.enable_mechanical_leaf_solver and "WITNESS_TABLE_JSON:" in str(enriched_report or ""):
            parsed_w = parse_structured_witness_report(enriched_report)
            w_lines = [ln for ln in str(enriched_report).splitlines() if "WITNESS_TABLE_JSON:" in ln]
            w_sha = hashlib.sha256("\n".join(w_lines).encode("utf-8")).hexdigest()
            if len(parsed_w) >= 2 and w_sha not in self._tried_witness_shas:
                self._tried_witness_shas.add(w_sha)
                mech_res = self._try_mechanical_5solver_leaf_or_hole(
                    node,
                    isolated_code,
                    deps_src,
                    effective_checks_fn,
                    enriched_report,
                    leaf_probe_runner=leaf_probe_runner,
                )
                if mech_res.get("solved") and str(mech_res.get("code") or "").strip():
                    ok = True
                    solver_proven = True
                    mechanical_code = str(mech_res["code"])
                    res_obj = mech_res.get("res")
                    winning_solver = str(getattr(res_obj, "winning_solver", "") or "5solver_board")
                    pool_passed = int(getattr(res_obj, "pool_passed", 0) or 0)
                    pool_total = int(getattr(res_obj, "pool_total", 0) or 0)
                    enriched_report = str(mech_res.get("report") or enriched_report)
                    callable_profiles.append(
                        {
                            "symbol": node_name,
                            "origin": "mechanical_5solver_board",
                            "winning_solver": winning_solver,
                            "pool_passed": pool_passed,
                            "pool_total": pool_total,
                        }
                    )

        behavioral_cases = _infer_behavioral_cases_count(
            enriched_report,
            last_res=last_res,
            has_behavioral_suite=has_behavioral_suite,
        )
        stage_reached = str(getattr(last_res, "stage_reached", "") or "")
        tier = self._classify_tier(
            passed=ok,
            behavioral_cases_executed=behavioral_cases,
            u_cont=u_cont,
            solver_proven=solver_proven,
            is_exception_class=is_exc,
            verified_shield_active=False,
            stage_reached=stage_reached,
        )

        # Preserve conflicts and route blames on failure.
        blame_refs: List[str] = []
        conflict_refs: List[str] = []
        implicated_subnode_ids: List[str] = []
        ce_trace = ""
        concrete_ev = ""
        fail_witnesses: List[str] = []

        if not ok:
            bounded_report = "\n".join(str(enriched_report or "").splitlines()[:60])
            ce_lines = [
                ln
                for ln in str(enriched_report or "").splitlines()
                if any(
                    tok in ln
                    for tok in ("expected_io(", "AssertionError", "Error", "PASS:", "FAIL", "Missing ", "Expected ")
                )
            ][:8]
            ce_trace = "\n".join(ce_lines) or bounded_report[:300]
            concrete_ev = f"ConcreteLabAssertionFailure ({node_name}): {ce_trace}"
            fail_witnesses = [ce_trace]
            for pw in parsed_report_witnesses[:4]:
                if getattr(pw, "passed", None) is False:
                    fail_witnesses.append(
                        f"expected_io({pw.fn_name}): inputs={pw.bound_inputs()} -> expected={pw.expected_exc or pw.expected!r}"
                    )

            sub_by_name = {
                str(_spec_attr(sn, "name", "") or ""): str(_spec_attr(sn, "node_id", "") or "")
                for sn in ctx["direct_sub_nodes"]
                if str(_spec_attr(sn, "name", "") or "")
            }
            if sub_by_name:
                localized = _fallback_localize_symbols(
                    eval_code,
                    f"{enriched_report}\n{ctx['repair_report']}",
                    list(sub_by_name.keys()),
                )
                for sub_sym in localized:
                    sub_id = sub_by_name.get(sub_sym)
                    if not sub_id:
                        continue
                    prior_out = ctx["node_outcomes"].get(sub_id)
                    if prior_out is not None and getattr(prior_out, "passed", False):
                        if float(getattr(prior_out, "certainty_u", 0.0)) >= 0.99:
                            continue
                        if f"in {sub_sym}" not in enriched_report and f"{sub_sym}(" not in enriched_report:
                            continue
                    implicated_subnode_ids.append(sub_id)
                    b_ref = f"@rcg/lab/blame/{node_slug}/{_slugify_uri_part(sub_id)}"
                    _register_hub_record(
                        bridge,
                        b_ref,
                        {
                            "kind": "lab_blame",
                            "super_node_id": node_id,
                            "sub_node_id": sub_id,
                            "sub_symbol_name": sub_sym,
                            "counterexample_trace": ce_trace[:400],
                            "status": "falsified",
                            "certainty_u": float(tier["certainty_u"]),
                        },
                    )
                    _bind_hub_connector(
                        bridge,
                        "blames_sub_node",
                        b_ref,
                        sub_id,
                        {"super_node_id": node_id, "round_idx": round_idx},
                    )
                    _bind_hub_connector(bridge, "depends_on", node_id, sub_id)
                    blame_refs.append(b_ref)

            if is_ncvm and str(ctx["test_source"] or "").strip() == "m3c":
                if not conflict_dicts:
                    conflict_dicts = [
                        ModuleConflictReport(
                            node_id=node_id,
                            node_name=node_name,
                            spec_summary=str(_spec_attr(node, "summary", "") or _spec_attr(node, "definition", "") or "")[:400],
                            m3b_actual=None,
                            m3c_expected=None,
                            m3c_test_excerpt=str(ctx["test_code_override"] or "")[:400],
                            m4_raw_trace=str(enriched_report or "")[:800],
                        ).to_dict()
                    ]
                for idx, c_dict in enumerate(conflict_dicts):
                    c_ref = f"@rcg/lab/conflict/{node_slug}/{idx}"
                    _register_hub_record(
                        bridge,
                        c_ref,
                        {
                            "kind": "lab_conflict",
                            "tag": "CONFLICT_FLAGGED_M3B_VS_M3C",
                            "node_id": node_id,
                            "conflict": c_dict,
                            "status": "falsified",
                            "certainty_u": float(tier["certainty_u"]),
                        },
                    )
                    _bind_hub_connector(
                        bridge,
                        "m3b_vs_m3c_conflict",
                        bundle.envelope.target_ref,
                        c_ref,
                        {"tag": "CONFLICT_FLAGGED_M3B_VS_M3C"},
                    )
                    conflict_refs.append(c_ref)

        verdict_note = (
            f"Solved mechanically via 5-solver board ({winning_solver}, {pool_passed}/{pool_total}, 0 M3 calls)."
            if solver_proven
            else (
                f"Passed isolated verification ({tier['certainty_tier']}) at round {round_idx}."
                if ok
                else (
                    f"CONFLICT_FLAGGED_M3B_VS_M3C: {enriched_report[:180]}"
                    if conflict_dicts
                    else enriched_report[:200]
                )
            )
        )
        proposal = ProposeGlobalUpdate(
            source_module="laboratory",
            target_aor="rcg_global",
            node_id=node_id,
            symbol_name=node_name,
            verified=ok,
            certainty_u=float(tier["certainty_u"]),
            structural_only=bool(tier["structural_only"]),
            callable_profiles=callable_profiles,
            negative_constraints=negative_constraints,
            failure_witnesses=fail_witnesses,
            verdict_note=sanitize_planplan_text(verdict_note[:240]),
            solver_proven=solver_proven,
            winning_solver=winning_solver,
            pool_passed=pool_passed,
            pool_total=pool_total,
        ).to_dict()

        _register_hub_record(
            bridge,
            obs_ref,
            {
                "kind": "lab_observation",
                "node_id": node_id,
                "symbol_name": node_name,
                "passed": bool(ok),
                "certainty_u": float(tier["certainty_u"]),
                "certainty_tier": str(tier["certainty_tier"]),
                "structural_only": bool(tier["structural_only"]),
                "direct_weight": float(tier["direct_weight"]),
                "behavioral_verification_pending_at_super_node": bool(
                    tier["behavioral_verification_pending_at_super_node"]
                ),
                "rung": 0 if float(tier["direct_weight"]) >= 1.0 else 1,
                "advisory_source": False,
                "report": enriched_report,
                "counterexample_trace": ce_trace,
                "concrete_evidence": concrete_ev,
                "callable_profiles": callable_profiles,
                "negative_constraints": negative_constraints,
                "belief_revision": belief_rev,
                "mechanical_solution_code": mechanical_code,
                "mechanical_solver_name": winning_solver,
                "is_non_crashing_value_mismatch": is_ncvm,
                "conflict_reports": conflict_dicts,
                "implicated_subnode_ids": implicated_subnode_ids,
                "status": "solved" if ok else "falsified",
                "m4_llm_calls": 0,
            },
        )
        _register_hub_record(
            bridge,
            prop_ref,
            {
                "kind": "lab_proposal",
                **proposal,
                "status": "solved" if ok else "pending",
            },
        )
        _bind_hub_connector(bridge, "observation_of", obs_ref, bundle.envelope.target_ref)
        _bind_hub_connector(bridge, "proposal_for", prop_ref, bundle.envelope.target_ref)

        relation = "routes_blame" if blame_refs else ("flags_conflict" if conflict_refs else "reports_verdict")
        out_env = build_reference_envelope(
            sender_module="laboratory",
            receiver_module="operations_coordinating",
            target_ref=obs_ref,
            ref_ids=(prop_ref, *blame_refs, *conflict_refs),
            relation=relation,
            intent="verify_node",
            tick=int(envelope.tick) + 1,
            bridge=bridge,
            verify_registered=True,
        )

        self.last_verdict = LabVerdict(
            node_id=node_id,
            symbol_name=node_name,
            passed=bool(ok),
            report=enriched_report,
            counterexample_trace=ce_trace,
            concrete_evidence=concrete_ev,
            certainty_u=float(tier["certainty_u"]),
            structural_only=bool(tier["structural_only"]),
            certainty_tier=str(tier["certainty_tier"]),
            direct_weight=float(tier["direct_weight"]),
            callable_profiles=callable_profiles,
            negative_constraints=negative_constraints,
            belief_revision=belief_rev,
            mechanical_solution_code=mechanical_code,
            mechanical_solver_name=winning_solver,
            is_non_crashing_value_mismatch=is_ncvm,
            conflict_reports=conflict_dicts,
            m4_llm_calls=0,
            propose_global_updates=[proposal],
            verdict_rcg_ref=obs_ref,
            proposal_ref=prop_ref,
            blame_refs=blame_refs,
            conflict_refs=conflict_refs,
            implicated_subnode_ids=implicated_subnode_ids,
            outbound_envelope=out_env,
        )
        return out_env

    def verify_assembled_module(
        self,
        envelope: RCGReferenceEnvelope,
        *,
        bridge: Any,
        m4_lab_toolset: Optional[Any] = None,
        leaf_probe_runner: Optional[Callable[[str, str], Tuple[int, str, str]]] = None,
    ) -> RCGReferenceEnvelope:
        """Zero-LLM integration verification across assembled bottom-up verified nodes."""
        assert self.m4_llm_calls == 0
        assert_reference_only_envelope(envelope, bridge=bridge, verify_registered=True)
        bundle = dereference_envelope_bundle(envelope, bridge, verify_registered=True)
        target_rec = dict(bundle.target_record or {})
        refs_map = dict(bundle.referenced_records or {})

        assembled_code = str(target_rec.get("assembled_code") or target_rec.get("code") or "")
        root_name = str(
            target_rec.get("root_name")
            or target_rec.get("name")
            or bundle.envelope.target_ref.rsplit("/", 1)[-1]
        )
        root_slug = _slugify_uri_part(root_name)

        nodes: List[Any] = list(target_rec.get("nodes") or ())
        test_code_override: Optional[str] = target_rec.get("test_code")
        test_source: str = str(target_rec.get("test_source") or "")
        worked_examples: List[Dict[str, Any]] = list(target_rec.get("worked_examples") or ())

        for uri, rec in refs_map.items():
            if uri == bundle.envelope.target_ref or not isinstance(rec, dict):
                continue
            kind = str(rec.get("kind") or "").lower()
            if uri.startswith("@rcg/tests/") or uri.startswith("@rcg/test/") or kind == "test":
                if rec.get("test_code") and test_code_override is None:
                    test_code_override = str(rec["test_code"])
                    test_source = str(rec.get("test_source") or "m3c")
            elif uri.startswith("@rcg/input_analysis/data/") or kind == "data":
                if isinstance(rec.get("worked_examples"), list):
                    worked_examples.extend(rec["worked_examples"])
                elif isinstance(rec.get("worked_examples_by_symbol"), dict):
                    for ex_list in rec["worked_examples_by_symbol"].values():
                        if isinstance(ex_list, list):
                            worked_examples.extend(ex_list)
            elif rec.get("node_spec") is not None:
                nodes.append(rec["node_spec"])
            elif rec.get("node_id") and rec.get("name"):
                nodes.append(rec)

        beh: BehavioralVerificationResult = self.general_verifier.verify_module(
            nodes,
            assembled_code,
            task_spec="",
            backend=None,
            worked_examples=worked_examples or None,
            run_probe_fn=leaf_probe_runner,
            test_code_override=test_code_override,
            test_source=test_source,
        )

        root_node = next(
            (
                n
                for n in nodes
                if str(_spec_attr(n, "kind", "") or "").lower() == "package"
                or int(_spec_attr(n, "level", 1) or 0) == 0
            ),
            None,
        )
        root_id = str(_spec_attr(root_node, "node_id", "") or "module::root")
        eff_root_name = str(_spec_attr(root_node, "name", "") or root_name)
        target_syms = [
            str(_spec_attr(n, "name", "") or "").strip()
            for n in nodes
            if str(_spec_attr(n, "name", "") or "").strip()
            and str(_spec_attr(n, "kind", "") or "").lower() != "package"
        ]

        callable_profiles: List[Dict[str, Any]] = []
        negative_constraints: List[Dict[str, Any]] = []
        enriched_report = beh.report
        if beh.extracted_witnesses:
            callable_profiles.append(
                {
                    "symbol": eff_root_name,
                    "origin": "general_lab_module",
                    "witness_count": len(beh.extracted_witnesses),
                    "passed_count": sum(1 for w in beh.extracted_witnesses if w.passed is True),
                }
            )
        if m4_lab_toolset is not None and hasattr(m4_lab_toolset, "evaluate_and_enrich"):
            _, enriched_report, details = m4_lab_toolset.evaluate_and_enrich(
                assembled_code,
                base_tool_hook=lambda _c, _m: (beh.passed, beh.report),
                required_symbols=target_syms or [eff_root_name],
                cycle_idx=1,
                target_symbols=target_syms or [eff_root_name],
            )
            for mrun in details.get("mechanical_runs") or []:
                for cp in mrun.get("callable_profiles") or []:
                    if cp not in callable_profiles:
                        callable_profiles.append(cp)
                for nc in mrun.get("negative_constraints") or []:
                    if nc not in negative_constraints:
                        negative_constraints.append(nc)

        conflict_dicts: List[Dict[str, Any]] = [
            c.to_dict() if hasattr(c, "to_dict") else dict(c)
            for c in (getattr(beh, "conflict_reports", ()) or ())
        ]
        is_ncvm = bool(getattr(beh, "is_non_crashing_value_mismatch", False))
        passed_final = bool(beh.passed) and not conflict_dicts
        cert = 0.96 if passed_final else 0.30
        failure_witnesses = [
            f"FAIL {f.test_name} ({f.target_symbol}): {f.error_type}: {f.message}"
            for f in beh.failures[:6]
        ]
        ce_trace = "\n".join(failure_witnesses) or ("" if passed_final else str(beh.report)[:300])
        concrete_ev = (
            enriched_report
            if passed_final
            else f"ConcreteLabAssertionFailure ({eff_root_name}): {ce_trace}"
        )
        verdict_note = (
            f"Assembled module passed behavioral suite ({beh.passed_tests}/{beh.total_tests})."
            if passed_final
            else f"Assembled module failed at {beh.stage_reached} ({beh.passed_tests}/{beh.total_tests})."
        )
        if not passed_final and is_ncvm and str(test_source or "").strip() == "m3c":
            conflict_line = (
                f"CONFLICT_FLAGGED_M3B_VS_M3C: {len(conflict_dicts)} non-crashing "
                f"M3B-vs-M3C mismatch(es) flagged for `{eff_root_name}`."
            )
            enriched_report = f"{enriched_report}\n{conflict_line}" if enriched_report else conflict_line
            verdict_note = f"CONFLICT_FLAGGED_M3B_VS_M3C: {verdict_note}"[:240]

        verdict_ref = f"@rcg/lab/module_verdict/{root_slug}"
        prop_ref = f"@rcg/lab/proposal/{root_slug}/assembled"
        blame_refs: List[str] = []
        conflict_refs: List[str] = []
        implicated_ids: List[str] = []

        if not passed_final:
            sym_to_nid = {
                str(_spec_attr(n, "name", "") or ""): str(_spec_attr(n, "node_id", "") or "")
                for n in nodes
                if str(_spec_attr(n, "name", "") or "")
            }
            for sym in _fallback_localize_symbols(assembled_code, enriched_report, target_syms):
                sub_id = sym_to_nid.get(sym) or f"node::{sym}"
                implicated_ids.append(sub_id)
                b_ref = f"@rcg/lab/blame/{root_slug}/{_slugify_uri_part(sub_id)}"
                _register_hub_record(
                    bridge,
                    b_ref,
                    {
                        "kind": "lab_blame",
                        "super_node_id": root_id,
                        "sub_node_id": sub_id,
                        "sub_symbol_name": sym,
                        "counterexample_trace": ce_trace[:400],
                        "status": "falsified",
                        "certainty_u": cert,
                    },
                )
                _bind_hub_connector(bridge, "blames_sub_node", b_ref, sub_id)
                blame_refs.append(b_ref)

            for idx, c_dict in enumerate(conflict_dicts):
                c_ref = f"@rcg/lab/conflict/{root_slug}/{idx}"
                _register_hub_record(
                    bridge,
                    c_ref,
                    {
                        "kind": "lab_conflict",
                        "tag": "CONFLICT_FLAGGED_M3B_VS_M3C",
                        "node_id": root_id,
                        "conflict": c_dict,
                        "status": "falsified",
                        "certainty_u": cert,
                    },
                )
                _bind_hub_connector(bridge, "conflicts_with", bundle.envelope.target_ref, c_ref)
                conflict_refs.append(c_ref)

        proposal = ProposeGlobalUpdate(
            source_module="laboratory",
            target_aor="rcg_global",
            node_id=root_id,
            symbol_name=eff_root_name,
            verified=passed_final,
            certainty_u=cert,
            structural_only=False,
            callable_profiles=callable_profiles,
            negative_constraints=negative_constraints,
            failure_witnesses=failure_witnesses,
            verdict_note=sanitize_planplan_text(verdict_note[:240]),
            pool_passed=beh.passed_tests,
            pool_total=beh.total_tests,
        ).to_dict()

        _register_hub_record(
            bridge,
            verdict_ref,
            {
                "kind": "lab_module_verdict",
                "node_id": root_id,
                "symbol_name": eff_root_name,
                "passed": passed_final,
                "certainty_u": cert,
                "rung": 0,
                "advisory_source": False,
                "report": enriched_report,
                "counterexample_trace": ce_trace,
                "concrete_evidence": "" if passed_final else concrete_ev,
                "pool_passed": beh.passed_tests,
                "pool_total": beh.total_tests,
                "callable_profiles": callable_profiles,
                "negative_constraints": negative_constraints,
                "is_non_crashing_value_mismatch": is_ncvm,
                "conflict_reports": conflict_dicts,
                "implicated_subnode_ids": implicated_ids,
                "status": "solved" if passed_final else "falsified",
                "m4_llm_calls": 0,
            },
        )
        _register_hub_record(
            bridge,
            prop_ref,
            {"kind": "lab_proposal", **proposal, "status": "solved" if passed_final else "pending"},
        )
        _bind_hub_connector(bridge, "observation_of", verdict_ref, bundle.envelope.target_ref)
        _bind_hub_connector(bridge, "proposal_for", prop_ref, bundle.envelope.target_ref)

        relation = "routes_blame" if blame_refs else ("flags_conflict" if conflict_refs else "reports_verdict")
        out_env = build_reference_envelope(
            sender_module="laboratory",
            receiver_module="operations_coordinating",
            target_ref=verdict_ref,
            ref_ids=(prop_ref, *blame_refs, *conflict_refs),
            relation=relation,
            intent="verify_node",
            tick=int(envelope.tick) + 1,
            bridge=bridge,
            verify_registered=True,
        )

        self.last_verdict = LabVerdict(
            node_id=root_id,
            symbol_name=eff_root_name,
            passed=passed_final,
            report=enriched_report,
            counterexample_trace=ce_trace,
            concrete_evidence="" if passed_final else concrete_ev,
            certainty_u=cert,
            structural_only=False,
            certainty_tier="behavioral_proven" if passed_final else "behavioral_failed",
            direct_weight=1.00,
            callable_profiles=callable_profiles,
            negative_constraints=negative_constraints,
            is_non_crashing_value_mismatch=is_ncvm,
            conflict_reports=conflict_dicts,
            m4_llm_calls=0,
            propose_global_updates=[proposal],
            verdict_rcg_ref=verdict_ref,
            proposal_ref=prop_ref,
            blame_refs=blame_refs,
            conflict_refs=conflict_refs,
            implicated_subnode_ids=implicated_ids,
            outbound_envelope=out_env,
        )
        return out_env


__all__ = [
    "LabVerdict",
    "M4LaboratoryVerificationModule",
    "NodeVerificationOutcome",
    "ProposeGlobalUpdate",
    "classify_structural_vs_behavioral_tier",
    "select_repair_target_respecting_shield",
]
