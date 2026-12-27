"""Dual-Mode M4 Lab & Automated Input Quality Gate for Proto-GraphModel v0.1.

Supports two explicit verification regimes with zero conflation between benchmark oracles
and oracle-free real-world synthesis:
  1. `oracle_differential`: verifies against an oracle/differential working pool while
     enforcing an Automated Input Quality Gate (type-domain fidelity, empty/None cap,
     output diversity, and 100% canonical held-out disjointness).
  2. `oracle_free`: verifies candidates with ZERO reference implementation using small
     Rung 0 anchor examples, executable Property-Based Testing invariants stress-tested
     across domain-faithful generated inputs, and optional integration test snippets.
"""

from __future__ import annotations

import ast
import copy
import importlib.util
import inspect
import json
import sys
import traceback
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# Resolve Research/functional_v1/abundant_verifier.py cleanly both in-repo and inside Colab staging
_THIS_DIR = Path(__file__).resolve().parent
_RESEARCH_DIR = _THIS_DIR.parent
if str(_RESEARCH_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_RESEARCH_DIR.parent))
if str(_RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(_RESEARCH_DIR))


def _import_abundant_verifier() -> Any:
    """Import abundant_verifier cleanly even if functional_v1.__init__ optional deps are absent."""
    try:
        from Research.functional_v1 import abundant_verifier as av_mod

        return av_mod
    except ImportError:
        pass
    try:
        from functional_v1 import abundant_verifier as av_mod  # type: ignore[no-redef]

        return av_mod
    except ImportError:
        pass

    fv1_dir = _RESEARCH_DIR / "functional_v1"
    av_file = fv1_dir / "abundant_verifier.py"
    sb_file = fv1_dir / "solver_bridge.py"
    if not av_file.exists():
        raise ImportError(f"Could not locate abundant_verifier.py at {av_file}")

    pkg_name = "_proto_fv1_shim"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(fv1_dir)]  # type: ignore[attr-defined]
        sys.modules[pkg_name] = pkg

    sb_mod_name = f"{pkg_name}.solver_bridge"
    if sb_mod_name not in sys.modules:
        try:
            sb_spec = importlib.util.spec_from_file_location(sb_mod_name, str(sb_file))
            assert sb_spec is not None and sb_spec.loader is not None
            sb_mod = importlib.util.module_from_spec(sb_spec)
            sys.modules[sb_mod_name] = sb_mod
            sb_spec.loader.exec_module(sb_mod)
        except Exception:
            import base64
            import re

            sb_stub = types.ModuleType(sb_mod_name)

            def _extract_framed_json(
                text: str,
                begin_tag: str,
                end_tag: str,
                b64_begin_tag: str = "",
                b64_end_tag: str = "",
            ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
                if b64_begin_tag and b64_end_tag:
                    b64_matches = re.findall(
                        re.escape(b64_begin_tag) + r"(.*?)" + re.escape(b64_end_tag),
                        text,
                        flags=re.DOTALL,
                    )
                    for raw_b64 in reversed(b64_matches):
                        cleaned = re.sub(r"\s+", "", raw_b64)
                        try:
                            obj = json.loads(base64.b64decode(cleaned).decode("utf-8"))
                            if isinstance(obj, dict):
                                return obj, None
                        except Exception:
                            continue
                matches = re.findall(
                    re.escape(begin_tag) + r"(.*?)" + re.escape(end_tag),
                    text,
                    flags=re.DOTALL,
                )
                for m in reversed(matches):
                    try:
                        obj = json.loads(m.strip())
                        if isinstance(obj, dict):
                            return obj, None
                    except Exception:
                        continue
                return None, "no_json_frame"

            sb_stub.extract_framed_json = _extract_framed_json  # type: ignore[attr-defined]
            sys.modules[sb_mod_name] = sb_stub

    av_mod_name = f"{pkg_name}.abundant_verifier"
    if av_mod_name not in sys.modules:
        av_spec = importlib.util.spec_from_file_location(av_mod_name, str(av_file))
        assert av_spec is not None and av_spec.loader is not None
        av_mod = importlib.util.module_from_spec(av_spec)
        sys.modules[av_mod_name] = av_mod
        av_spec.loader.exec_module(av_mod)
    return sys.modules[av_mod_name]


_AV = _import_abundant_verifier()
OnDemandRNGGenerator = _AV.OnDemandRNGGenerator
RecursiveValueMutator = _AV.RecursiveValueMutator
_call_local_with_timeout = _AV._call_local_with_timeout
_exact_type_tag = _AV._exact_type_tag
_is_empty_or_none_output = _AV._is_empty_or_none_output
canon_input_key = _AV.canon_input_key
check_candidate_termination_and_safety = _AV.check_candidate_termination_and_safety
decode_value = _AV.decode_value
encode_value = _AV.encode_value
values_equal = _AV.values_equal
verify_against_abundant_pool = _AV.verify_against_abundant_pool
verify_io_v14_on_tower = _AV.verify_io_v14_on_tower


def safe_call_with_timeout(
    fn_obj: Callable[..., Any],
    inp_map: Dict[str, Any],
    *,
    timeout_s: float = 0.35,
) -> Tuple[bool, Any, str]:
    """Execute `fn_obj` with timeout guard, returning `(ok, result, error_string)`."""
    try:
        res = _call_local_with_timeout(fn_obj, inp_map, timeout_s=float(timeout_s))
        return True, res, ""
    except Exception as exc:
        return False, None, f"{type(exc).__name__}: {exc}"


@dataclass
class PropertySpec:
    """Executable property-based invariant checked across generated inputs in oracle-free mode."""

    name: str
    check_fn_code: str = ""
    check_fn: Optional[Callable[[Dict[str, Any], Any], bool]] = None
    certainty_rung: int = 1
    description: str = ""

    def compile_check(self) -> Callable[[Dict[str, Any], Any], bool]:
        if self.check_fn is not None:
            return self.check_fn
        src = (self.check_fn_code or "").strip()
        if not src:
            raise ValueError(f"PropertySpec '{self.name}' has neither check_fn nor check_fn_code")
        ns: Dict[str, Any] = {"__builtins__": __builtins__}
        if "def " in src:
            exec(compile(src, f"<property:{self.name}>", "exec"), ns, ns)
            if "check" in ns and callable(ns["check"]):
                return ns["check"]
            fns = [v for k, v in ns.items() if not k.startswith("_") and callable(v)]
            if fns:
                return fns[-1]
            raise ValueError(f"PropertySpec '{self.name}' code defined no callable")
        # Treat as expression over (inputs, output)
        fn_src = f"def _prop_check(inputs, output):\n    return bool({src})\n"
        exec(compile(fn_src, f"<property:{self.name}>", "exec"), ns, ns)
        return ns["_prop_check"]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "check_fn_code": self.check_fn_code,
            "certainty_rung": int(self.certainty_rung),
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "PropertySpec":
        return cls(
            name=str(raw.get("name", "unnamed_property")),
            check_fn_code=str(raw.get("check_fn_code", "")),
            certainty_rung=int(raw.get("certainty_rung", 1)),
            description=str(raw.get("description", "")),
        )


@dataclass
class QualityGateReport:
    """Automated Input Quality Gate audit summary for a generated pool."""

    pool_size: int
    generated_audited: int
    type_mismatch_pct: float
    empty_out_pct: float
    unique_outputs: int
    disjoint_from_heldout: bool
    heldout_overlap_count: int
    passed: bool
    alerts: List[str] = field(default_factory=list)
    sample_rows: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pool_size": self.pool_size,
            "generated_audited": self.generated_audited,
            "type_mismatch_pct": round(self.type_mismatch_pct, 2),
            "empty_out_pct": round(self.empty_out_pct, 2),
            "unique_outputs": self.unique_outputs,
            "disjoint_from_heldout": self.disjoint_from_heldout,
            "heldout_overlap_count": self.heldout_overlap_count,
            "passed": self.passed,
            "alerts": list(self.alerts),
            "sample_rows": list(self.sample_rows),
        }


@dataclass
class LabVerificationResult:
    """Structured result emitted by DualModeLab in both oracle and oracle-free modes."""

    mode: str
    passed: int
    total: int
    pass_rate: float
    full_pass: bool
    property_failures: List[Dict[str, Any]] = field(default_factory=list)
    anchor_failures: List[Dict[str, Any]] = field(default_factory=list)
    integration_failures: List[Dict[str, Any]] = field(default_factory=list)
    quality_gate_report: Optional[Dict[str, Any]] = None
    crash_rate: float = 0.0
    sample_failures: List[Dict[str, Any]] = field(default_factory=list)
    compile_ok: bool = True
    top_level_error: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "passed": self.passed,
            "total": self.total,
            "pass_rate": round(self.pass_rate, 6),
            "full_pass": self.full_pass,
            "property_failures": list(self.property_failures),
            "anchor_failures": list(self.anchor_failures),
            "integration_failures": list(self.integration_failures),
            "quality_gate_report": self.quality_gate_report,
            "crash_rate": round(self.crash_rate, 6),
            "sample_failures": list(self.sample_failures),
            "compile_ok": self.compile_ok,
            "top_level_error": self.top_level_error,
            "metadata": dict(self.metadata),
        }


def _canonical_output_key(out: Any) -> str:
    return json.dumps(encode_value(out) if not isinstance(out, (dict, list, str, int, float, bool, type(None))) else out, sort_keys=True, default=str)


def audit_generated_pool(
    pool: Sequence[Dict[str, Any]],
    train_seeds: Sequence[Dict[str, Any]],
    heldout_io: Sequence[Dict[str, Any]] = (),
    *,
    signature: str = "",
    max_type_mismatch_pct: float = 5.0,
    max_empty_out_pct: float = 25.0,
    min_unique_outputs: int = 2,
    audit_limit: int = 50,
) -> QualityGateReport:
    """Automated Input Quality Gate catching off-domain type-junk, empty floods, and held-out leaks."""
    alerts: List[str] = []
    pool_list = list(pool)
    if not pool_list:
        return QualityGateReport(
            pool_size=0,
            generated_audited=0,
            type_mismatch_pct=0.0,
            empty_out_pct=0.0,
            unique_outputs=0,
            disjoint_from_heldout=True,
            heldout_overlap_count=0,
            passed=False,
            alerts=["empty_pool"],
            sample_rows=[],
        )

    # 1. Held-out canonical key disjointness check across the entire pool
    heldout_keys = {
        canon_input_key(dict(r.get("inputs") or {}))
        for r in heldout_io
        if isinstance(r, dict) and isinstance(r.get("inputs"), dict)
    }
    overlap_count = 0
    for row in pool_list:
        inp = row.get("inputs")
        if isinstance(inp, dict) and canon_input_key(inp) in heldout_keys:
            overlap_count += 1
    disjoint = overlap_count == 0
    if not disjoint:
        alerts.append(f"heldout_leakage: {overlap_count} pool inputs collide with locked held-out set")

    # 2. Infer allowed parameter type tags strictly from public train seeds + signature
    seeds_list = [r for r in train_seeds if isinstance(r, dict) and isinstance(r.get("inputs"), dict)]
    if not seeds_list:
        seeds_list = [r for r in pool_list if r.get("origin") == "train_seed" and isinstance(r.get("inputs"), dict)]

    mut = RecursiveValueMutator(seed=1)
    param_anns = mut._parse_param_annotations(signature) if signature else {}
    param_defaults = mut._parse_param_defaults(signature) if signature else {}

    seed_decoded_samples: Dict[str, List[Any]] = {}
    seed_type_tags: Dict[str, set[str]] = {}
    for s in seeds_list:
        for k, raw_v in (s.get("inputs") or {}).items():
            dv = decode_value(raw_v)
            seed_decoded_samples.setdefault(k, []).append(dv)
            seed_type_tags.setdefault(k, set()).add(_exact_type_tag(dv))

    pnames = list(seed_type_tags.keys())
    allow_cross: Dict[str, bool] = {
        p: mut._param_allows_cross_type(
            p,
            param_anns.get(p),
            param_defaults.get(p, (False, None)),
            seed_decoded_samples.get(p, []),
            len(pnames),
        )
        for p in pnames
    }
    # Allow numeric int/float interchange only when float is observed or annotated
    for p, tags in seed_type_tags.items():
        if "float" in tags:
            tags.add("int")

    # 3. Audit generated rows (skipping train_seed rows if tagged)
    gen_rows = [r for r in pool_list if r.get("origin") != "train_seed"]
    if not gen_rows:
        gen_rows = pool_list
    audited_slice = gen_rows[: max(1, int(audit_limit))]

    type_mismatches = 0
    empty_outs = 0
    has_outputs = any("output" in r for r in audited_slice)
    for row in audited_slice:
        inp = row.get("inputs") or {}
        row_mismatch = False
        for k, raw_v in inp.items():
            if k not in seed_type_tags or allow_cross.get(k, False):
                continue
            tag = _exact_type_tag(decode_value(raw_v))
            if tag not in seed_type_tags[k]:
                row_mismatch = True
                break
        if row_mismatch:
            type_mismatches += 1
        if has_outputs and _is_empty_or_none_output(row.get("output")):
            empty_outs += 1

    n_aud = len(audited_slice)
    type_mismatch_pct = 100.0 * type_mismatches / max(1, n_aud)
    empty_out_pct = (100.0 * empty_outs / max(1, n_aud)) if has_outputs else 0.0

    # 4. Output diversity across full pool (when outputs exist)
    unique_out_keys = {_canonical_output_key(r.get("output")) for r in pool_list if "output" in r}
    seed_out_keys = {_canonical_output_key(r.get("output")) for r in seeds_list if "output" in r}
    seed_non_empty = any(not _is_empty_or_none_output(r.get("output")) for r in seeds_list if "output" in r)

    if seed_type_tags and type_mismatch_pct > max_type_mismatch_pct:
        alerts.append(
            f"type_mismatch_exceeded: {type_mismatch_pct:.1f}% > {max_type_mismatch_pct:.1f}% "
            f"({type_mismatches}/{n_aud} generated rows off-domain)"
        )
    if has_outputs and seed_non_empty and empty_out_pct > max_empty_out_pct:
        alerts.append(
            f"empty_output_flooding: {empty_out_pct:.1f}% > {max_empty_out_pct:.1f}% "
            f"({empty_outs}/{n_aud} generated rows returned empty/None)"
        )
    if has_outputs and len(seed_out_keys) >= 2 and len(unique_out_keys) < min_unique_outputs:
        alerts.append(
            f"low_output_diversity: only {len(unique_out_keys)} unique output(s) across pool"
        )

    sample_rows = [
        {
            "inputs": row.get("inputs"),
            **({"output": row.get("output")} if "output" in row else {}),
            "origin": row.get("origin", "generated"),
        }
        for row in audited_slice[:3]
    ]

    return QualityGateReport(
        pool_size=len(pool_list),
        generated_audited=n_aud,
        type_mismatch_pct=type_mismatch_pct,
        empty_out_pct=empty_out_pct,
        unique_outputs=len(unique_out_keys),
        disjoint_from_heldout=disjoint,
        heldout_overlap_count=overlap_count,
        passed=(len(alerts) == 0),
        alerts=alerts,
        sample_rows=sample_rows,
    )


def _compile_candidate_namespace(
    code: str,
    fn_name: str,
    one_hop_context: str = "",
) -> Tuple[Optional[Callable[..., Any]], Dict[str, Any], str]:
    """Compile candidate source safely (with termination/safety AST checks) and return (fn, ns, err)."""
    safety = check_candidate_termination_and_safety(code, fn_name)
    if not safety.get("ok", True):
        return None, {}, f"SafetyBlocked: {safety.get('reason', 'unsafe_candidate')}"

    ns: Dict[str, Any] = {"__builtins__": __builtins__}
    if one_hop_context.strip():
        try:
            exec(compile(one_hop_context, "<one_hop_context>", "exec"), ns, ns)
        except Exception as exc:
            return None, ns, f"OneHopContextError: {type(exc).__name__}: {exc}"
    try:
        exec(compile(code, "<candidate>", "exec"), ns, ns)
    except Exception as exc:
        return None, ns, f"{type(exc).__name__}: {exc}"

    fn = ns.get(fn_name)
    if not callable(fn):
        return None, ns, f"MissingFunction: '{fn_name}' not defined or not callable"
    return fn, ns, ""


def _run_integration_snippet(snippet: str, ns: Dict[str, Any], timeout_s: float = 1.0) -> Tuple[bool, str]:
    """Execute an integration test snippet in a copy of candidate namespace with alarm timeout."""
    test_ns = dict(ns)

    def _runner() -> bool:
        exec(compile(snippet, "<integration_test>", "exec"), test_ns, test_ns)
        return True

    ok, _res, err = safe_call_with_timeout(_runner, {}, timeout_s=timeout_s)
    return ok, err


class DualModeLab:
    """Proto-GraphModel v0.1 M4 Lab supporting both oracle/differential and oracle-free modes."""

    def __init__(self, *, default_timeout_s: float = 0.35) -> None:
        self.default_timeout_s = float(default_timeout_s)

    def verify_oracle_differential(
        self,
        code: str,
        fn_name: str,
        pool_cases: Sequence[Dict[str, Any]],
        *,
        train_seeds: Sequence[Dict[str, Any]] = (),
        heldout_io: Sequence[Dict[str, Any]] = (),
        signature: str = "",
        one_hop_context: str = "",
        rel_file: str = "",
        package: str = "",
        use_tower: bool = False,
        enforce_quality_gate: bool = True,
        max_type_mismatch_pct: float = 5.0,
        max_empty_out_pct: float = 25.0,
        job_tag: str = "proto-lab-diff",
    ) -> LabVerificationResult:
        """Mode 1: Verify against an oracle/differential pool guarded by the Input Quality Gate."""
        q_report = audit_generated_pool(
            pool_cases,
            train_seeds=train_seeds,
            heldout_io=heldout_io,
            signature=signature,
            max_type_mismatch_pct=max_type_mismatch_pct,
            max_empty_out_pct=max_empty_out_pct,
        )
        if enforce_quality_gate and not q_report.disjoint_from_heldout:
            raise ValueError(
                f"Input Quality Gate hard-rejected pool for '{fn_name}': {q_report.alerts}"
            )

        if use_tower:
            raw = verify_io_v14_on_tower(
                code=code,
                fn_name=fn_name,
                one_hop_context=one_hop_context,
                io_cases=list(pool_cases),
                job_tag=job_tag,
                rel_file=rel_file,
                package=package,
                case_timeout_s=self.default_timeout_s,
            )
            passed = int(raw.get("passed", 0))
            total = int(raw.get("total", len(pool_cases)))
            failures = list(raw.get("failures", []))
            compile_ok = bool(raw.get("compile_ok", True))
            top_err = str(raw.get("error", "") or raw.get("top_level_error", "") or "")
            crashes = sum(1 for f in failures if f.get("error"))
            crash_rate = 1.0 if not compile_ok else (crashes / max(1, total))
            return LabVerificationResult(
                mode="oracle_differential",
                passed=passed,
                total=total,
                pass_rate=(passed / max(1, total)),
                full_pass=(compile_ok and total > 0 and passed == total),
                quality_gate_report=q_report.to_dict(),
                crash_rate=crash_rate,
                sample_failures=failures[:10],
                compile_ok=compile_ok,
                top_level_error=top_err,
                metadata={"use_tower": True, "quality_gate_passed": q_report.passed},
            )

        raw = verify_against_abundant_pool(
            code=code,
            fn_name=fn_name,
            pool_cases=list(pool_cases),
            one_hop_context=one_hop_context,
            rel_file=rel_file,
            package=package,
            max_counterexamples=12,
        )
        passed = int(raw.get("passed", 0))
        total = int(raw.get("total", len(pool_cases)))
        compile_ok = bool(raw.get("compile_ok", True))
        top_err = str(raw.get("top_level_error", "") or raw.get("error", "") or "")
        failures = list(raw.get("counterexamples", []) or raw.get("failures", []))
        crashes = int(raw.get("crash_count", sum(1 for f in failures if f.get("error"))))
        crash_rate = 1.0 if not compile_ok else (crashes / max(1, total))
        return LabVerificationResult(
            mode="oracle_differential",
            passed=passed,
            total=total,
            pass_rate=(passed / max(1, total)),
            full_pass=(compile_ok and total > 0 and passed == total),
            quality_gate_report=q_report.to_dict(),
            crash_rate=crash_rate,
            sample_failures=failures[:10],
            compile_ok=compile_ok,
            top_level_error=top_err,
            metadata={
                "use_tower": False,
                "quality_gate_passed": q_report.passed,
                "balanced_score": raw.get("balanced_score"),
            },
        )

    def verify_oracle_free(
        self,
        code: str,
        fn_name: str,
        rung0_anchors: Sequence[Dict[str, Any]],
        properties: Sequence[PropertySpec] = (),
        *,
        signature: str = "",
        generated_inputs: Optional[Sequence[Dict[str, Any]]] = None,
        num_generated_inputs: int = 100,
        rng_seed: int = 20261,
        one_hop_context: str = "",
        integration_snippets: Sequence[str] = (),
        exclude_inputs: Sequence[Dict[str, Any]] = (),
        case_timeout_s: Optional[float] = None,
    ) -> LabVerificationResult:
        """Mode 2: Oracle-free verification via Rung 0 anchors, Property-Based Testing, and integration tests."""
        timeout = float(case_timeout_s if case_timeout_s is not None else self.default_timeout_s)
        fn, ns, comp_err = _compile_candidate_namespace(code, fn_name, one_hop_context=one_hop_context)
        if fn is None:
            return LabVerificationResult(
                mode="oracle_free",
                passed=0,
                total=max(1, len(rung0_anchors)),
                pass_rate=0.0,
                full_pass=False,
                anchor_failures=[{"error": comp_err}],
                crash_rate=1.0,
                sample_failures=[{"kind": "compile_error", "error": comp_err}],
                compile_ok=False,
                top_level_error=comp_err,
            )

        compiled_props: List[Tuple[PropertySpec, Callable[[Dict[str, Any], Any], bool]]] = []
        for prop in properties:
            compiled_props.append((prop, prop.compile_check()))

        anchor_failures: List[Dict[str, Any]] = []
        property_failures: List[Dict[str, Any]] = []
        integration_failures: List[Dict[str, Any]] = []

        total_checks = 0
        passed_checks = 0
        crashes = 0
        executions = 0

        # 1. Sacred Rung 0 anchor examples
        for idx, ex in enumerate(rung0_anchors):
            raw_inp = dict(ex.get("inputs") or {})
            dec_inp = {k: decode_value(v) for k, v in raw_inp.items()}
            expected = decode_value(ex.get("output"))
            total_checks += 1
            executions += 1
            ok, got, err = safe_call_with_timeout(fn, copy.deepcopy(dec_inp), timeout_s=timeout)
            if not ok:
                crashes += 1
                anchor_failures.append(
                    {"anchor_index": idx, "inputs": raw_inp, "expected": ex.get("output"), "error": err}
                )
            elif not values_equal(got, expected):
                anchor_failures.append(
                    {
                        "anchor_index": idx,
                        "inputs": raw_inp,
                        "expected": ex.get("output"),
                        "got": encode_value(got),
                        "error": "",
                    }
                )
            else:
                passed_checks += 1

        # 2. Generate domain-faithful inputs for property-based stress testing
        if generated_inputs is not None:
            gen_list = [dict(x.get("inputs") if isinstance(x, dict) and "inputs" in x else x) for x in generated_inputs]
        elif rung0_anchors and num_generated_inputs > 0:
            rng_gen = OnDemandRNGGenerator(seed=rng_seed)
            gen_list = rng_gen.generate_on_demand_inputs(
                seed_io=list(rung0_anchors),
                exclude_inputs=list(exclude_inputs),
                target_count=int(num_generated_inputs),
                signature=signature,
            )
        else:
            gen_list = []

        q_report = audit_generated_pool(
            [{"inputs": g, "origin": "generated"} for g in gen_list],
            train_seeds=rung0_anchors,
            heldout_io=[{"inputs": x} for x in exclude_inputs],
            signature=signature,
        )

        # 3. Stress-test candidate + all executable PropertySpecs over generated inputs
        for idx, raw_inp in enumerate(gen_list):
            dec_inp = {k: decode_value(v) for k, v in raw_inp.items()}
            executions += 1
            ok, got, err = safe_call_with_timeout(fn, copy.deepcopy(dec_inp), timeout_s=timeout)
            if not ok:
                crashes += 1
                total_checks += 1
                property_failures.append(
                    {
                        "kind": "runtime_crash",
                        "property_name": "no_unexpected_crash",
                        "certainty_rung": 0,
                        "input_index": idx,
                        "inputs": raw_inp,
                        "error": err,
                    }
                )
                continue

            if not compiled_props:
                total_checks += 1
                passed_checks += 1
                continue

            for prop, check_fn in compiled_props:
                total_checks += 1
                try:
                    prop_ok = bool(check_fn(copy.deepcopy(dec_inp), got))
                    prop_err = ""
                except Exception as exc:
                    prop_ok = False
                    prop_err = f"{type(exc).__name__}: {exc}"
                if prop_ok:
                    passed_checks += 1
                else:
                    property_failures.append(
                        {
                            "kind": "property_violation",
                            "property_name": prop.name,
                            "certainty_rung": prop.certainty_rung,
                            "input_index": idx,
                            "inputs": raw_inp,
                            "got": encode_value(got),
                            "error": prop_err,
                        }
                    )

        # 4. Optional repo/module integration snippets
        for idx, snippet in enumerate(integration_snippets):
            total_checks += 1
            ok_int, err_int = _run_integration_snippet(snippet, ns, timeout_s=max(timeout * 3.0, 1.0))
            if ok_int:
                passed_checks += 1
            else:
                integration_failures.append({"snippet_index": idx, "error": err_int})

        sample_failures = (anchor_failures[:4] + property_failures[:4] + integration_failures[:2])[:10]
        full_pass = (
            total_checks > 0
            and len(anchor_failures) == 0
            and len(property_failures) == 0
            and len(integration_failures) == 0
        )
        return LabVerificationResult(
            mode="oracle_free",
            passed=passed_checks,
            total=total_checks,
            pass_rate=(passed_checks / max(1, total_checks)),
            full_pass=full_pass,
            property_failures=property_failures[:25],
            anchor_failures=anchor_failures[:25],
            integration_failures=integration_failures[:10],
            quality_gate_report=q_report.to_dict(),
            crash_rate=(crashes / max(1, executions)),
            sample_failures=sample_failures,
            compile_ok=True,
            top_level_error="",
            metadata={
                "anchors_tested": len(rung0_anchors),
                "generated_inputs_tested": len(gen_list),
                "properties_checked": len(compiled_props),
                "integration_snippets_checked": len(integration_snippets),
                "total_property_failures": len(property_failures),
            },
        )
