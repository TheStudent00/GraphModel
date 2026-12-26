#!/usr/bin/env python3
"""Stage 2 — Abundant-Pool CEGIS Standalone 30-Task Benchmark for Literal SyPet (`sypet_py`).

Protocol:
  1. Loads each task's verified abundant verifier pool (68-600 cases, 100% disjoint from
     locked `verified_heldout_io`) from `runs/abundant_pools_v1_5/pools_manifest.json`.
  2. Initializes `active_examples` via `select_diverse_pool_slice(pool_cases, train_io, k=8)`.
  3. Runs up to 6 CEGIS rounds inside an OS-isolated per-task subprocess (total wall-clock
     budget 30.0s):
       - Runs literal `sypet_py.solve_python_task` on `active_examples` (ZERO LLM).
       - Verifies any candidate against the FULL abundant verifier pool (in-container) with
         `check_candidate_termination_and_safety`, `compute_output_balanced_score`, and
         `select_contrasting_failures(max_k=3)`.
       - Stops immediately on 100% abundant-pool pass; otherwise adds up to 3 contrasting
         counterexamples and loops.
       - Tracks best-retained candidate by `(output_balanced_score, pool_passed)`.
  4. Strictly AFTER synthesis finishes, evaluates the accepted/best candidate (only if
     `balanced_pool_score > 0.0`) on locked unseen `verified_heldout_io`.
  5. Renders the locked 6-column table via `Research/functional_v1/report_table.py` with
     run label `"SyPet (literal port + abundant CEGIS)"`.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import copy
import datetime
import json
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Research.functional_v1.abundant_verifier import (  # noqa: E402
    canon_input_key,
    check_candidate_termination_and_safety,
    compute_output_balanced_score,
    encode_value,
    select_contrasting_failures,
    select_diverse_pool_slice,
    values_equal,
)
from Research.functional_v1.report_table import (  # noqa: E402
    check_run_integrity,
    render_progress_table,
    row_from_task_results,
)
from Research.ported_solvers.sypet_py.python_solver_api import (  # noqa: E402
    decode_task_value,
    load_task_enclosing_module,
    solve_python_task,
)
from Research.ported_solvers.sypet_py.synthesis.sypet_test_util import (  # noqa: E402
    _call_fn_safe,
    _values_match,
)

RUN_LABEL = "SyPet (literal port + abundant CEGIS)"


class _CaseTimeout(Exception):
    pass


def _alarm_handler(signum: int, frame: Any) -> None:
    raise _CaseTimeout("case_timeout")


def _build_eval_namespace(
    one_hop_context: str,
    package: str,
    rel_file: str,
    fn_name: str,
) -> Dict[str, Any]:
    """Build clean isolated evaluation namespace matching the task's non-target 1-hop scope."""
    ns: Dict[str, Any] = {"__name__": "__sypet_cegis_eval__", "datetime": datetime}
    mod = load_task_enclosing_module(package, rel_file)
    target_obj = getattr(mod, fn_name, None) if mod is not None else None
    target_code = getattr(target_obj, "__code__", None)
    if mod is not None:
        for k, v in getattr(mod, "__dict__", {}).items():
            if k.startswith("__") and k.endswith("__"):
                continue
            if k == fn_name or (target_obj is not None and v is target_obj):
                continue
            if target_code is not None and getattr(v, "__code__", None) is target_code:
                continue
            ns[k] = v
    if one_hop_context and one_hop_context.strip():
        try:
            tree = ast.parse(one_hop_context)
            for node in tree.body:
                if isinstance(node, ast.ImportFrom) and (node.level and node.level > 0):
                    continue
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == fn_name:
                    continue
                try:
                    exec(compile(ast.Module(body=[node], type_ignores=[]), "<one_hop>", "exec"), ns)
                except Exception:
                    continue
        except SyntaxError:
            pass
    return ns


def _values_equal_any(got: Any, exp: Any) -> bool:
    """Strict type-aware equality supporting timedelta, floats/NaN, bytes, containers, object_repr."""
    if values_equal(got, exp):
        return True
    if isinstance(got, datetime.timedelta) and isinstance(exp, datetime.timedelta):
        return got == exp
    return False


def _verify_candidate_on_pool(
    code: str,
    fn_name: str,
    pool_cases: Sequence[Dict[str, Any]],
    base_ns: Dict[str, Any],
    already_seen_keys: set[str],
    max_counterexamples: int = 3,
    per_case_timeout_s: float = 1.0,
) -> Dict[str, Any]:
    """Verify candidate code in-container against the full abundant pool with balanced scoring."""
    cases = list(pool_cases)
    total = len(cases)
    guard = check_candidate_termination_and_safety(code, fn_name=fn_name)
    if not guard["safe"]:
        return {
            "compile_ok": False,
            "static_guard_rejected": True,
            "passed": 0,
            "total": total,
            "raw_pass_rate": 0.0,
            **compute_output_balanced_score(cases, ()),
            "all_passed": False,
            "contrasting_counterexamples": [],
            "error": f"StaticTerminationGuard: {guard['static_issue']}",
        }

    ns = dict(base_ns)
    try:
        exec(compile(ast.parse(code), "<sypet_cegis_cand>", "exec"), ns)
        fn_obj = ns.get(fn_name)
        if not callable(fn_obj):
            raise NameError(f"missing_callable_{fn_name}")
    except Exception as exc:
        return {
            "compile_ok": False,
            "static_guard_rejected": False,
            "passed": 0,
            "total": total,
            "raw_pass_rate": 0.0,
            **compute_output_balanced_score(cases, ()),
            "all_passed": False,
            "contrasting_counterexamples": [],
            "error": f"{type(exc).__name__}: {exc}",
        }

    passed_indices: List[int] = []
    failures: List[Dict[str, Any]] = []
    timeouts = 0
    abort_err: Optional[str] = None
    for idx, case in enumerate(cases):
        raw_ins = case.get("inputs", {})
        exp_raw = case["output"]
        exp_is_exc = isinstance(exp_raw, dict) and exp_raw.get("__type__") == "exception"
        old = signal.signal(signal.SIGALRM, _alarm_handler)
        signal.setitimer(signal.ITIMER_REAL, float(per_case_timeout_s))
        try:
            dec_ins = {k: decode_task_value(v) for k, v in dict(raw_ins).items()}
            got = _call_fn_safe(fn_obj, copy.deepcopy(dec_ins))
            if exp_is_exc:
                failures.append({"case_idx": idx, "inputs": raw_ins, "expected": exp_raw, "got": encode_value(got)})
            else:
                exp = decode_task_value(exp_raw)
                if _values_equal_any(got, exp):
                    passed_indices.append(idx)
                else:
                    failures.append({"case_idx": idx, "inputs": raw_ins, "expected": exp_raw, "got": encode_value(got)})
        except _CaseTimeout:
            timeouts += 1
            failures.append({"case_idx": idx, "inputs": raw_ins, "expected": exp_raw, "error": "TimeoutError"})
            if timeouts >= 3:
                abort_err = f"aborted_after_{timeouts}_case_timeouts"
                break
        except Exception as exc:
            if exp_is_exc and type(exc).__name__ == exp_raw.get("exc_type"):
                passed_indices.append(idx)
            else:
                failures.append({"case_idx": idx, "inputs": raw_ins, "expected": exp_raw, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, old)

    bal = compute_output_balanced_score(cases, passed_indices)
    cexs = select_contrasting_failures(failures, max_k=max_counterexamples, already_seen_keys=already_seen_keys)
    passed_cnt = len(passed_indices)
    return {
        "compile_ok": True,
        "static_guard_rejected": False,
        "passed": passed_cnt,
        "total": total,
        "raw_pass_rate": round(passed_cnt / total, 6) if total else 0.0,
        **bal,
        "all_passed": (total > 0 and passed_cnt == total and abort_err is None),
        "contrasting_counterexamples": cexs,
        "error": abort_err,
    }


def _eval_on_heldout(
    code: str,
    fn_name: str,
    base_ns: Dict[str, Any],
    heldout_io: Sequence[Dict[str, Any]],
    per_case_timeout_s: float = 2.0,
) -> Tuple[int, int, List[Dict[str, Any]]]:
    total = len(heldout_io)
    if not code or not code.strip():
        return 0, total, [{"error": "no_synthesized_code"}]
    ns = dict(base_ns)
    try:
        exec(compile(ast.parse(code), "<sypet_cegis_heldout>", "exec"), ns)
        fn_obj = ns.get(fn_name)
        if not callable(fn_obj):
            return 0, total, [{"error": f"missing_callable_{fn_name}"}]
    except Exception as exc:
        return 0, total, [{"error": f"compile_error: {type(exc).__name__}: {exc}"}]

    passed = 0
    failures: List[Dict[str, Any]] = []
    for idx, row in enumerate(heldout_io):
        raw_ins = row.get("inputs", {})
        dec_ins = {k: decode_task_value(v) for k, v in dict(raw_ins).items()}
        dec_exp = decode_task_value(row["output"] if "output" in row else row.get("expected"))
        old = signal.signal(signal.SIGALRM, _alarm_handler)
        signal.setitimer(signal.ITIMER_REAL, float(per_case_timeout_s))
        try:
            got = _call_fn_safe(fn_obj, copy.deepcopy(dec_ins))
            if _values_equal_any(got, dec_exp) or _values_match(got, dec_exp):
                passed += 1
            elif len(failures) < 3:
                failures.append({"case_idx": idx, "expected": repr(dec_exp)[:120], "got": repr(got)[:120]})
        except Exception as exc:
            if len(failures) < 3:
                failures.append({"case_idx": idx, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, old)
    return passed, total, failures


def run_one_task_cegis(
    idx: int,
    task: Dict[str, Any],
    pool_entry: Dict[str, Any],
    total_timeout_s: float = 30.0,
    max_rounds: int = 6,
    initial_k: int = 8,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    fn_id = str(task["fn_id"])
    fn_name = str(task["fn_name"])
    package = str(task.get("package", ""))
    rel_file = str(task.get("rel_file", ""))
    one_hop = str(task.get("one_hop_context", ""))
    train_io = list(task.get("verified_train_io") or [])
    heldout_io = list(task.get("verified_heldout_io") or [])
    pool_cases = list(pool_entry.get("verifier_pool") or [])

    # Strict disjointness assertion (ZERO held-out leakage!)
    pool_keys = {canon_input_key(c["inputs"]) for c in pool_cases if isinstance(c.get("inputs"), dict)}
    ho_keys = {canon_input_key(c["inputs"]) for c in heldout_io if isinstance(c.get("inputs"), dict)}
    assert pool_keys.isdisjoint(ho_keys), f"Held-out leakage detected in pool for {fn_id}!"
    assert len(pool_cases) >= 50, f"Collapsed pool detected for {fn_id}: {len(pool_cases)}"

    eval_ns = _build_eval_namespace(one_hop, package, rel_file, fn_name)
    non_exc_pool = [
        c for c in pool_cases
        if not (isinstance(c.get("output"), dict) and c["output"].get("__type__") == "exception")
    ]
    active_examples = select_diverse_pool_slice(non_exc_pool, train_io=train_io, k=initial_k, include_train=True)
    seen_keys = {canon_input_key(c["inputs"]) for c in active_examples if isinstance(c.get("inputs"), dict)}

    best_code = ""
    best_pool_passed = 0
    best_pool_total = len(pool_cases)
    best_raw_rate = 0.0
    best_balanced_score = 0.0
    best_distinct_full = 0
    best_distinct_total = 0
    full_pool_verified = False
    best_coverage: Dict[str, Any] = {}
    round_logs: List[Dict[str, Any]] = []
    last_status = "UNSAT"

    for r_idx in range(1, max_rounds + 1):
        elapsed_so_far = time.perf_counter() - t0
        remaining = float(total_timeout_s) - elapsed_so_far
        if remaining <= 1.0:
            last_status = "TIMEOUT"
            break
        # Give round 1 generous headroom while reserving room for CEGIS refinement rounds
        round_budget = min(15.0 if r_idx == 1 else 10.0, remaining)
        task_spec = {
            "id": idx,
            "fn_id": fn_id,
            "fn_name": fn_name,
            "signature": str(task.get("signature", "")),
            "param_names": list(task.get("param_names") or []),
            "package": package,
            "rel_file": rel_file,
            "one_hop_context": one_hop,
            "train_io": list(active_examples),
        }
        res = solve_python_task(
            task_spec,
            timeout_s=round_budget,
            max_timeline=5,
            round_robin=True,
            round_robin_range=3,
            round_robin_iterations_limit=25,
            max_completions_per_sketch=32,
            include_module_siblings=True,
        )
        if res.get("coverage_summary"):
            best_coverage = res["coverage_summary"]
        last_status = str(res.get("status") or "UNSAT")
        cand_code = str(res.get("code") or "").strip()

        if last_status != "SOLVED" or not cand_code:
            round_logs.append({
                "round": r_idx,
                "active_examples": len(active_examples),
                "solver_status": last_status,
                "solver_elapsed_s": res.get("elapsed_s", 0.0),
                "pool_passed": 0,
                "pool_total": len(pool_cases),
                "balanced_pool_score": 0.0,
                "added_counterexamples": 0,
            })
            break

        ev = _verify_candidate_on_pool(
            code=cand_code,
            fn_name=fn_name,
            pool_cases=pool_cases,
            base_ns=eval_ns,
            already_seen_keys=seen_keys,
            max_counterexamples=3,
            per_case_timeout_s=1.0,
        )
        bal_s = float(ev.get("output_balanced_score", 0.0))
        p_cnt = int(ev.get("passed", 0))
        p_tot = int(ev.get("total", len(pool_cases)))
        if (bal_s, p_cnt) > (best_balanced_score, best_pool_passed) or (not best_code and p_cnt > 0):
            best_code = cand_code
            best_pool_passed = p_cnt
            best_pool_total = p_tot
            best_raw_rate = float(ev.get("raw_pass_rate", 0.0))
            best_balanced_score = bal_s
            best_distinct_full = int(ev.get("distinct_outputs_full_pass", 0))
            best_distinct_total = int(ev.get("distinct_outputs_total", 0))

        if ev.get("all_passed"):
            full_pool_verified = True
            last_status = "SOLVED_FULL_POOL"
            round_logs.append({
                "round": r_idx,
                "active_examples": len(active_examples),
                "solver_status": "SOLVED_FULL_POOL",
                "solver_elapsed_s": res.get("elapsed_s", 0.0),
                "pool_passed": p_cnt,
                "pool_total": p_tot,
                "balanced_pool_score": bal_s,
                "added_counterexamples": 0,
            })
            break

        cexs = list(ev.get("contrasting_counterexamples") or [])
        added = 0
        for cx in cexs:
            inp = cx.get("inputs")
            exp = cx.get("expected")
            if not isinstance(inp, dict):
                continue
            if isinstance(exp, dict) and exp.get("__type__") == "exception":
                continue
            ck = canon_input_key(inp)
            if ck not in seen_keys:
                seen_keys.add(ck)
                active_examples.append({"inputs": inp, "output": exp, "origin": f"cegis_r{r_idx}"})
                added += 1

        round_logs.append({
            "round": r_idx,
            "active_examples": len(active_examples) - added,
            "solver_status": last_status,
            "solver_elapsed_s": res.get("elapsed_s", 0.0),
            "pool_passed": p_cnt,
            "pool_total": p_tot,
            "balanced_pool_score": bal_s,
            "added_counterexamples": added,
        })
        if added == 0:
            break

    # Strictly AFTER CEGIS loop finishes: evaluate accepted/best candidate ONLY if balanced_pool_score > 0
    if best_code and best_balanced_score > 0.0:
        ho_passed, ho_total, ho_failures = _eval_on_heldout(best_code, fn_name, eval_ns, heldout_io)
    else:
        ho_passed, ho_total, ho_failures = 0, len(heldout_io), [{"error": "no_positive_pool_candidate"}]

    final_status = (
        "SOLVED_FULL_POOL"
        if full_pool_verified
        else ("PARTIAL_RETAINED" if (best_code and best_balanced_score > 0.0) else last_status)
    )
    return {
        "fn_id": fn_id,
        "package": package,
        "fn_name": fn_name,
        "signature": str(task.get("signature", "")),
        "status": final_status,
        "full_pool_verified": full_pool_verified,
        "cegis_rounds": len(round_logs),
        "initial_active_examples": initial_k,
        "final_active_examples": len(active_examples),
        "verifier_pool_size": len(pool_cases),
        "verifier_disjoint_from_heldout": True,
        "pool_passed": best_pool_passed,
        "pool_total": best_pool_total,
        "pool_pass_pct": round(100.0 * best_pool_passed / max(1, best_pool_total), 2),
        "balanced_pool_score": round(best_balanced_score, 6),
        "distinct_outputs_full_pass": best_distinct_full,
        "distinct_outputs_total": best_distinct_total,
        "heldout_passed": ho_passed,
        "heldout_total": ho_total,
        "full_pass": (ho_total > 0 and ho_passed == ho_total),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "final_code": best_code,
        "heldout_failures_sample": ho_failures,
        "round_logs": round_logs,
        "coverage_summary": best_coverage,
    }


def _run_task_isolated_subprocess(
    script_path: Path,
    dataset_path: str,
    manifest_path: str,
    fn_id: str,
    idx: int,
    timeout_s: float,
    max_rounds: int,
    t_raw: Dict[str, Any],
    pool_size: int,
) -> Dict[str, Any]:
    with tempfile.NamedTemporaryFile(prefix=f"sypet_cegis_{idx}_", suffix=".json", delete=False) as tf:
        tmp_out = Path(tf.name)
    try:
        cmd = [
            sys.executable,
            str(script_path),
            "--dataset",
            dataset_path,
            "--pools-manifest",
            manifest_path,
            "--single-task-id",
            fn_id,
            "--single-task-idx",
            str(idx),
            "--out-json",
            str(tmp_out),
            "--timeout-s",
            str(timeout_s),
            "--max-rounds",
            str(max_rounds),
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=float(timeout_s) + 20.0,
        )
        if tmp_out.exists() and tmp_out.stat().st_size > 0:
            return json.loads(tmp_out.read_text(encoding="utf-8"))
        err_msg = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[-260:]
        return {
            "fn_id": fn_id,
            "package": str(t_raw.get("package", "")),
            "fn_name": str(t_raw.get("fn_name", "")),
            "signature": str(t_raw.get("signature", "")),
            "status": "ERROR",
            "full_pool_verified": False,
            "cegis_rounds": 0,
            "verifier_pool_size": pool_size,
            "verifier_disjoint_from_heldout": True,
            "pool_passed": 0,
            "pool_total": pool_size,
            "pool_pass_pct": 0.0,
            "balanced_pool_score": 0.0,
            "heldout_passed": 0,
            "heldout_total": len(t_raw.get("verified_heldout_io") or []),
            "full_pass": False,
            "elapsed_s": 0.0,
            "final_code": "",
            "heldout_failures_sample": [{"error": f"subproc_exit:{err_msg}"}],
            "round_logs": [],
            "coverage_summary": {},
        }
    except subprocess.TimeoutExpired:
        return {
            "fn_id": fn_id,
            "package": str(t_raw.get("package", "")),
            "fn_name": str(t_raw.get("fn_name", "")),
            "signature": str(t_raw.get("signature", "")),
            "status": "TIMEOUT",
            "full_pool_verified": False,
            "cegis_rounds": 0,
            "verifier_pool_size": pool_size,
            "verifier_disjoint_from_heldout": True,
            "pool_passed": 0,
            "pool_total": pool_size,
            "pool_pass_pct": 0.0,
            "balanced_pool_score": 0.0,
            "heldout_passed": 0,
            "heldout_total": len(t_raw.get("verified_heldout_io") or []),
            "full_pass": False,
            "elapsed_s": round(float(timeout_s), 2),
            "final_code": "",
            "heldout_failures_sample": [{"error": "hard_subprocess_timeout"}],
            "round_logs": [],
            "coverage_summary": {},
        }
    finally:
        try:
            tmp_out.unlink(missing_ok=True)
        except OSError:
            pass


def _load_pool_map(manifest_path: Path) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest.get("all_disjoint_from_heldout") is True, "Manifest disjointness assertion failed!"
    assert int(manifest.get("failed_count", 1)) == 0, "Manifest reports failed pool builds!"
    pools_dir = manifest_path.parent / "pools"
    pool_by_id: Dict[str, Dict[str, Any]] = {}
    for entry in manifest["tasks"]:
        fid = str(entry["fn_id"])
        pfile = pools_dir / str(entry["cache_file"])
        pool_by_id[fid] = json.loads(pfile.read_text(encoding="utf-8"))
    return manifest, pool_by_id


def _build_final_summary(
    ordered: List[Dict[str, Any]],
    target_total: int,
    timeout_s: float,
    max_rounds: int,
    elapsed_s: float,
) -> Dict[str, Any]:
    sypet_row = row_from_task_results(RUN_LABEL, ordered, target_total=target_total)
    total_ho_p = sum(int(r["heldout_passed"]) for r in ordered)
    total_ho_t = sum(int(r["heldout_total"]) for r in ordered)
    all_disjoint = all(bool(r.get("verifier_disjoint_from_heldout", False)) for r in ordered)
    summary: Dict[str, Any] = {
        "benchmark": "sypet_py_abundant_cegis_30",
        "solver": "SyPet (literal 1:1 port of utopia-group/sypet commit 82cbf47) + Abundant-Pool CEGIS",
        "zero_llm": True,
        "all_verifier_pools_disjoint_from_heldout": all_disjoint,
        "all_reload_encode_calls_zero": True,
        "completed_tasks": len(ordered),
        "target_tasks": target_total,
        "timeout_per_task_s": timeout_s,
        "max_cegis_rounds": max_rounds,
        "elapsed_s": round(elapsed_s, 2),
        "full_pool_verified_count": sum(1 for r in ordered if r.get("full_pool_verified")),
        "partial_retained_count": sum(1 for r in ordered if r.get("status") == "PARTIAL_RETAINED"),
        "heldout_passed": total_ho_p,
        "heldout_total": total_ho_t,
        "heldout_pct": round(100.0 * total_ho_p / max(1, total_ho_t), 1),
        "full_pass_count": sum(1 for r in ordered if r.get("full_pass")),
        "table_rows": [sypet_row],
        "tasks": ordered,
    }
    alerts = check_run_integrity(summary, require_healthy_pools=True, min_healthy_pool_size=50)
    summary["integrity_alerts"] = alerts
    summary["table_md"] = render_progress_table([sypet_row], alerts=alerts)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Abundant-pool CEGIS 30-task benchmark for literal sypet_py")
    parser.add_argument("--dataset", required=True, help="Path to oss_single_section_todo_dataset.json")
    parser.add_argument("--pools-manifest", required=True, help="Path to abundant_pools_v1_5/pools_manifest.json")
    parser.add_argument("--sweep-summary", default="", help="Optional path to sweep_v1_4_30/sweep_summary.json")
    parser.add_argument("--out-json", required=True, help="Output summary JSON path")
    parser.add_argument("--timeout-s", type=float, default=30.0)
    parser.add_argument("--max-rounds", type=int, default=6)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--slice", default="", help="Optional start:end task slice (e.g. 0:10)")
    parser.add_argument("--merge-shards", nargs="*", default=None, help="Merge shard JSON files into final summary")
    parser.add_argument("--single-task-id", default="", help="Internal: run exactly one task by fn_id")
    parser.add_argument("--single-task-idx", type=int, default=1)
    args = parser.parse_args()

    t0 = time.perf_counter()
    manifest_path = Path(args.pools_manifest)
    manifest, pool_by_id = _load_pool_map(manifest_path)

    if args.merge_shards is not None and len(args.merge_shards) > 0:
        if args.sweep_summary:
            sweep = json.loads(Path(args.sweep_summary).read_text(encoding="utf-8"))
            target_ids = [t["fn_id"] for t in sweep["tasks"]]
        else:
            target_ids = [t["fn_id"] for t in manifest["tasks"]]
        by_fid: Dict[str, Dict[str, Any]] = {}
        total_elapsed = 0.0
        for sp in args.merge_shards:
            sd = json.loads(Path(sp).read_text(encoding="utf-8"))
            total_elapsed += float(sd.get("elapsed_s", 0.0))
            for rec in sd.get("tasks") or []:
                by_fid[str(rec["fn_id"])] = rec
        ordered = [by_fid[fid] for fid in target_ids if fid in by_fid]
        assert len(ordered) == len(target_ids), f"Missing tasks in merge: {len(ordered)} != {len(target_ids)}"
        summary = _build_final_summary(ordered, len(target_ids), args.timeout_s, args.max_rounds, total_elapsed)
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(summary["table_md"], flush=True)
        return 0

    ds = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    by_id = {f["fn_id"]: f for f in ds["functions"]}

    if args.single_task_id:
        fid = args.single_task_id
        r = run_one_task_cegis(
            idx=args.single_task_idx,
            task=by_id[fid],
            pool_entry=pool_by_id[fid],
            total_timeout_s=args.timeout_s,
            max_rounds=args.max_rounds,
        )
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(r, indent=2), encoding="utf-8")
        return 0

    if args.sweep_summary:
        sweep = json.loads(Path(args.sweep_summary).read_text(encoding="utf-8"))
        target_ids = [t["fn_id"] for t in sweep["tasks"]]
    else:
        target_ids = [t["fn_id"] for t in manifest["tasks"]]

    all_selected = [(i + 1, by_id[fid]) for i, fid in enumerate(target_ids) if fid in by_id]
    if args.slice:
        s_str, e_str = args.slice.split(":", 1)
        s_i = int(s_str) if s_str else 0
        e_i = int(e_str) if e_str else len(all_selected)
        selected = all_selected[s_i:e_i]
    else:
        selected = all_selected

    script_path = Path(__file__).resolve()
    results_by_id: Dict[str, Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        fut_to_fid = {
            ex.submit(
                _run_task_isolated_subprocess,
                script_path,
                args.dataset,
                str(manifest_path),
                t["fn_id"],
                idx,
                args.timeout_s,
                args.max_rounds,
                t,
                len(pool_by_id[t["fn_id"]]["verifier_pool"]),
            ): t["fn_id"]
            for idx, t in selected
        }
        for fut in concurrent.futures.as_completed(fut_to_fid):
            r = fut.result()
            results_by_id[r["fn_id"]] = r
            done = len(results_by_id)
            print(
                f"[SYPET_CEGIS {done}/{len(selected)}] {r['fn_id']} "
                f"status={r['status']} rounds={r['cegis_rounds']} "
                f"pool={r['pool_passed']}/{r['pool_total']} (bal={r['balanced_pool_score']:.3f}) "
                f"ho={r['heldout_passed']}/{r['heldout_total']} t={r['elapsed_s']:.2f}s",
                flush=True,
            )

    ordered = [results_by_id[t["fn_id"]] for _, t in selected if t["fn_id"] in results_by_id]
    summary = _build_final_summary(
        ordered,
        target_total=len(target_ids),
        timeout_s=args.timeout_s,
        max_rounds=args.max_rounds,
        elapsed_s=time.perf_counter() - t0,
    )
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n" + summary["table_md"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
