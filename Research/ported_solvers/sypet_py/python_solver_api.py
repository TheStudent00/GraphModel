"""Uniform standalone Python task entrypoint for the 1-to-1 SyPet Python port (`sypet_py`).

Exposes `solve_python_task(task_spec, timeout_s=20.0)` so arbitrary Python synthesis tasks
(from open-source benchmarks or upstream orchestrators) run directly through literal SyPet
(`PythonReflectionHarvester` + `PseudoCoupCoverageRecorder` -> `SootUtil.process_python_scope` ->
`Experiment.synthesize_benchmark` -> `PetrinetEncoding` / `Z3PBSolver` -> `Sketcher` /
`SketchSolver` -> AST-verified `SypetTestUtil`) with zero LLM involvement and zero held-out leakage.
"""

from __future__ import annotations

import ast
import datetime
import importlib
import re
import sys
import time
import traceback
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .experiment import Experiment
from .hunter_model import CustomMethod
from .python_reflection import infer_value_type_name
from .synthesis.model.benchmark import Benchmark
from .synthesis.sat4j.petrinet_encoding import Option
from .synthesis.sypet_test_util import SypetTestUtil, _call_fn_safe, _values_match


def decode_task_value(raw: Any) -> Any:
    """Decode JSON-transported Python values (bytes, tuple, set, dict, special floats, timedelta)."""
    if raw is None or isinstance(raw, (bool, int, float, str)):
        return raw
    if isinstance(raw, list):
        return [decode_task_value(x) for x in raw]
    if isinstance(raw, dict):
        t = raw.get("__type__")
        if t == "float_special":
            return float(str(raw.get("val", "nan")))
        if t == "bytes":
            return str(raw["latin1"]).encode("latin1")
        if t == "bytearray":
            return bytearray(str(raw["latin1"]).encode("latin1"))
        if t == "complex":
            return complex(float(raw["real"]), float(raw["imag"]))
        if t == "tuple":
            return tuple(decode_task_value(x) for x in raw["items"])
        if t == "set":
            return set(decode_task_value(x) for x in raw["items"])
        if t == "frozenset":
            return frozenset(decode_task_value(x) for x in raw["items"])
        if t == "dict":
            return {decode_task_value(k): decode_task_value(v) for k, v in raw["entries"]}
        if t == "object_repr":
            if raw.get("cls") == "timedelta":
                m = re.match(r"^datetime\.timedelta\((.*)\)$", str(raw.get("repr", "")))
                if m:
                    try:
                        return eval(
                            f"datetime.timedelta({m.group(1)})",
                            {"__builtins__": {}, "datetime": datetime},
                        )
                    except Exception:
                        pass
            return raw
        return {k: decode_task_value(v) for k, v in raw.items()}
    return raw


def load_task_enclosing_module(
    package: str,
    rel_file: str,
    oss_root: str | Path = "/oss",
) -> Optional[types.ModuleType]:
    """Best-effort import of the task's enclosing stdlib/OSS module (for 1-hop sibling symbols).
    Callers MUST strictly exclude the target function itself before exposing symbols."""
    mod_name = ""
    if package.startswith("stdlib_"):
        mod_name = package[len("stdlib_"):].replace("_", ".")
        try:
            return importlib.import_module(mod_name)
        except Exception:
            mod_name = package[len("stdlib_"):]
            try:
                return importlib.import_module(mod_name)
            except Exception:
                pass
        if rel_file:
            cand = rel_file.replace("/", ".").removesuffix(".py")
            if cand.endswith(".__init__"):
                cand = cand[: -len(".__init__")]
            try:
                return importlib.import_module(cand)
            except Exception:
                return None

    oss_dir = Path(oss_root)
    cands: List[Path] = []
    if package and (oss_dir / package).is_dir():
        for ver in sorted((oss_dir / package).iterdir()):
            if ver.is_dir():
                cands.extend([ver / "src", ver])
    if oss_dir.is_dir():
        cands.append(oss_dir)

    pkg_root: Optional[Path] = None
    if rel_file:
        for cand in cands:
            if (cand / rel_file).is_file():
                pkg_root = cand
                break
        if pkg_root is not None and str(pkg_root) not in sys.path:
            sys.path.insert(0, str(pkg_root))
        mod_cand = rel_file.replace("/", ".").removesuffix(".py")
        if mod_cand.endswith(".__init__"):
            mod_cand = mod_cand[: -len(".__init__")]
        if mod_cand:
            try:
                return importlib.import_module(mod_cand)
            except Exception:
                pass
    if package:
        try:
            return importlib.import_module(package.replace("-", "_"))
        except Exception:
            pass
    return None


def _extract_param_names(task_spec: Dict[str, Any], decoded_cases: List[Dict[str, Any]]) -> List[str]:
    if task_spec.get("param_names"):
        return [str(p) for p in task_spec["param_names"]]
    sig = str(task_spec.get("signature") or "").strip()
    if sig:
        try:
            tree = ast.parse(f"{sig}\n    pass")
            fn_def = tree.body[0]
            if isinstance(fn_def, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return [a.arg for a in fn_def.args.posonlyargs] + [a.arg for a in fn_def.args.args]
        except SyntaxError:
            pass
    if decoded_cases and isinstance(decoded_cases[0].get("inputs"), dict):
        return list(decoded_cases[0]["inputs"].keys())
    return []


def _extract_train_literals(decoded_cases: List[Dict[str, Any]], max_lits: int = 8) -> List[CustomMethod]:
    """Harvest small concrete literals strictly from `train_io` (zero held-out leakage!) as 0-arg
    `void -> T` transitions so SyPet can supply required constant arguments."""
    lits: List[Tuple[str, Any]] = []
    seen: Set[Tuple[str, str]] = set()

    def _add(val: Any) -> None:
        if len(lits) >= max_lits:
            return
        if isinstance(val, bool):
            key = ("bool", repr(val))
        elif isinstance(val, int) and -16 <= val <= 64:
            key = ("int", repr(val))
        elif isinstance(val, str) and len(val) <= 8:
            key = ("str", repr(val))
        elif val is None:
            key = ("NoneType", "None")
        else:
            return
        if key not in seen:
            seen.add(key)
            lits.append((key[0], val))

    # Common structural constants observed in inputs/outputs
    for c in decoded_cases:
        out = c["expected"]
        _add(out)
        if isinstance(out, str):
            for sep in ("/", ".", ",", ":", "-", "_", " ", "\n", ""):
                if sep and sep in out:
                    _add(sep)
        if isinstance(c["inputs"], dict):
            for v in c["inputs"].values():
                _add(v)
    if any(isinstance(c["expected"], str) for c in decoded_cases):
        _add("")
    if any(isinstance(c["expected"], int) and not isinstance(c["expected"], bool) for c in decoded_cases):
        _add(0)
        _add(1)

    methods: List[CustomMethod] = []
    for idx, (t_nm, val) in enumerate(lits[:max_lits]):
        lit_expr = repr(val)
        methods.append(
            CustomMethod(
                name=f"lit_{idx}",
                declared_class="literal",
                ret_type=t_nm,
                params=[],
                signature=f"<literal: {t_nm} lit_{idx}({lit_expr})>",
                is_static_method=True,
                is_operator=True,
                operator_template=lit_expr,
                py_callable=lambda _v=val: _v,
            )
        )
    return methods


def _collect_safe_context_preamble(one_hop_context: str, exclude_fn_name: str) -> str:
    """Extract safe top-level imports/defs/constants from `one_hop_context` for self-contained emission."""
    if not one_hop_context or not one_hop_context.strip():
        return ""
    try:
        tree = ast.parse(one_hop_context)
    except SyntaxError:
        return ""
    kept: List[str] = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and (node.level and node.level > 0):
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == exclude_fn_name:
            continue
        kept.append(ast.unparse(node))
    return "\n".join(kept)


def solve_python_task(
    task_spec: Dict[str, Any],
    timeout_s: float = 20.0,
    *,
    max_timeline: int = 5,
    round_robin: bool = True,
    round_robin_range: int = 3,
    round_robin_iterations_limit: int = 25,
    max_completions_per_sketch: int = 32,
    include_module_siblings: bool = True,
    extra_modules: Sequence[types.ModuleType | str] = (),
    extra_classes: Sequence[type] = (),
    extra_methods: Sequence[CustomMethod] = (),
    excluded_callables: Sequence[str] = (),
) -> Dict[str, Any]:
    """Uniform standalone SyPet entrypoint for arbitrary Python synthesis tasks.

    Args:
        task_spec: Dict with keys:
            - `fn_name`: str (target function name)
            - `train_io` or `verified_train_io`: list of `{"inputs": {...}, "output"|"expected": ...}`
            - Optional: `signature`, `param_names`, `one_hop_context`, `package`, `rel_file`,
              `module_obj`, `exec_namespace`
        timeout_s: Strict per-task wall-clock budget in seconds.

    Returns:
        Dict with keys `status` ("SOLVED"|"UNSAT"|"TIMEOUT"|"ERROR"), `code` (str),
        `elapsed_s` (float), `diagnostics` (dict), and `coverage_summary` (dict).
    """
    t0 = time.perf_counter()
    fn_name = str(task_spec.get("fn_name") or "target_fn")
    raw_train = task_spec.get("train_io")
    if raw_train is None:
        raw_train = task_spec.get("verified_train_io") or []

    try:
        decoded_cases: List[Dict[str, Any]] = []
        for row in raw_train:
            raw_ins = row.get("inputs", {})
            if isinstance(raw_ins, dict):
                dec_ins = {k: decode_task_value(v) for k, v in raw_ins.items()}
            else:
                dec_ins = [decode_task_value(v) for v in raw_ins]
            exp_raw = row["expected"] if "expected" in row else row.get("output")
            dec_exp = decode_task_value(exp_raw)
            decoded_cases.append({"inputs": dec_ins, "expected": dec_exp})

        if not decoded_cases:
            return {
                "status": "ERROR",
                "code": "",
                "elapsed_s": time.perf_counter() - t0,
                "diagnostics": {"error": "empty_train_io"},
                "coverage_summary": {},
            }

        param_names = _extract_param_names(task_spec, decoded_cases)
        # Build sample_values_by_type STRICTLY from train_io inputs (zero held-out leakage!)
        sample_values_by_type: Dict[str, List[Any]] = {}
        param_observed_types: Dict[str, List[str]] = {p: [] for p in param_names}
        ret_observed_types: List[str] = []

        def _record_sample(val: Any) -> str:
            t_nm = infer_value_type_name(val)
            lst = sample_values_by_type.setdefault(t_nm, [])
            if len(lst) < 6 and all(not _values_match(val, x) for x in lst):
                lst.append(val)
            return t_nm

        for c in decoded_cases:
            rt = _record_sample(c["expected"])
            if rt not in ret_observed_types:
                ret_observed_types.append(rt)
            ins = c["inputs"]
            if isinstance(ins, dict):
                for p in param_names:
                    if p in ins:
                        pt = _record_sample(ins[p])
                        if pt not in param_observed_types[p]:
                            param_observed_types[p].append(pt)
            else:
                for p, val in zip(param_names, ins):
                    pt = _record_sample(val)
                    if pt not in param_observed_types[p]:
                        param_observed_types[p].append(pt)

        # Infer PetriNet srcTypes / tgtType with polymorphic Any fallback when train_io mixes types
        src_types: List[str] = []
        poly_edges: List[Tuple[str, str]] = [
            ("bool", "int"),
            ("int", "float"),
            ("bytearray", "bytes"),
            ("frozenset", "set"),
        ]
        all_concrete_types: Set[str] = set(sample_values_by_type.keys())

        for p in param_names:
            obs = param_observed_types.get(p) or []
            if not obs:
                src_types.append("Any")
            elif len(obs) == 1:
                src_types.append(obs[0])
            else:
                # Polymorphic parameter: keep dominant non-None type if all others are NoneType, else Any
                non_none = [t for t in obs if t != "NoneType"]
                if len(non_none) == 1:
                    src_types.append(non_none[0])
                else:
                    src_types.append("Any")
                    for t in obs:
                        poly_edges.append(("Any", t))
                        poly_edges.append((t, "Any"))

        if len(ret_observed_types) == 1:
            tgt_type = ret_observed_types[0]
        else:
            non_none_ret = [t for t in ret_observed_types if t != "NoneType"]
            tgt_type = non_none_ret[0] if len(non_none_ret) == 1 else "Any"
            for t in ret_observed_types:
                if t != tgt_type:
                    poly_edges.append((t, tgt_type))

        active_types: Set[str] = set(all_concrete_types) | set(src_types) | {tgt_type}
        if "str" in active_types or "bytes" in active_types:
            active_types.update({"str", "bytes", "int", "list", "tuple", "bool"})
        if "list" in active_types or "tuple" in active_types or "set" in active_types:
            active_types.update({"list", "tuple", "set", "int", "bool"})
        if "dict" in active_types:
            active_types.update({"dict", "list", "str", "int", "bool"})

        one_hop_context = str(task_spec.get("one_hop_context") or "")
        module_obj = task_spec.get("module_obj")
        if module_obj is None and include_module_siblings:
            pkg = str(task_spec.get("package") or "")
            rel = str(task_spec.get("rel_file") or "")
            if pkg or rel:
                module_obj = load_task_enclosing_module(pkg, rel)

        sig_header = str(task_spec.get("signature") or "").strip()
        if not sig_header:
            sig_header = f"def {fn_name}({', '.join(param_names)}):"
        elif not sig_header.endswith(":"):
            sig_header = f"{sig_header}:"

        train_lits = _extract_train_literals(decoded_cases, max_lits=8)
        combined_extra_methods = list(extra_methods) + train_lits

        base_ns: Dict[str, Any] = dict(task_spec.get("exec_namespace") or {})
        base_ns.setdefault("datetime", datetime)

        qb = Benchmark(
            id=int(task_spec.get("id", 0)),
            methodName=fn_name,
            methodHeader=sig_header,
            srcTypes=src_types,
            paramNames=param_names,
            tgtType=tgt_type,
            test_cases=decoded_cases,
            exec_namespace=base_ns,
        )

        rep = Experiment.synthesize_benchmark(
            qb,
            modules=extra_modules,
            classes=extra_classes,
            extra_methods=combined_extra_methods,
            sample_values_by_type=sample_values_by_type,
            include_builtins=True,
            builtin_active_types=active_types,
            include_operators=True,
            context_source=one_hop_context,
            exclude_fn_name=fn_name,
            module_obj=module_obj,
            extra_polymorphism_edges=poly_edges,
            allow_unused_inputs=True,
            deduplicate_observational=True,
            max_completions_per_sketch=max_completions_per_sketch,
            low=2,
            max_timeline=max_timeline,
            round_robin=round_robin,
            round_robin_range=round_robin_range,
            round_robin_iterations_limit=round_robin_iterations_limit,
            timeout_ms=float(timeout_s) * 1000.0,
            objective_option=Option.AT_LEAST_ONE,
            solver_limit=5,
            target_lang="python",
            reset_soot_state=True,
            excluded_callables=excluded_callables,
        )

        elapsed = time.perf_counter() - t0
        full_code = ""
        train_passed = 0
        if rep.solved and rep.full_python_source.strip():
            # Verify emitted Python source parses cleanly with ast.parse and passes train_io
            ast.parse(rep.full_python_source)
            full_code = rep.full_python_source.strip()
            # Re-verify cleanly inside qb.exec_namespace
            verify_ns = dict(qb.exec_namespace)
            exec(compile(ast.parse(full_code), "<sypet_verified>", "exec"), verify_ns)
            fn_obj = verify_ns[fn_name]
            for c in decoded_cases:
                try:
                    got = _call_fn_safe(fn_obj, c["inputs"])
                    if _values_match(got, c["expected"]):
                        train_passed += 1
                except Exception:
                    pass

        status = "SOLVED" if (rep.solved and train_passed == len(decoded_cases)) else (
            "TIMEOUT" if rep.timed_out else "UNSAT"
        )
        return {
            "status": status,
            "code": full_code if status == "SOLVED" else "",
            "elapsed_s": round(elapsed, 4),
            "diagnostics": {
                "num_sketches": rep.num_sketches,
                "num_completed_programs": rep.num_completed_programs,
                "dedup_skipped": rep.dedup_skipped,
                "distinct_obs_sigs": rep.distinct_obs_sigs,
                "petri_places": rep.petri_places,
                "petri_transitions": rep.petri_transitions,
                "num_components": rep.num_components,
                "num_holes": rep.num_holes,
                "time_get_path_ms": round(rep.time_get_path_ms, 2),
                "time_fill_holes_ms": round(rep.time_fill_holes_ms, 2),
                "train_passed": train_passed,
                "train_total": len(decoded_cases),
                "src_types": src_types,
                "tgt_type": tgt_type,
                "context_preamble": _collect_safe_context_preamble(one_hop_context, fn_name),
            },
            "coverage_summary": rep.coverage_summary,
        }
    except Exception as exc:
        return {
            "status": "ERROR",
            "code": "",
            "elapsed_s": round(time.perf_counter() - t0, 4),
            "diagnostics": {
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            },
            "coverage_summary": {},
        }
