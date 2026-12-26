#!/usr/bin/env python3
"""Standalone ZERO-LLM 30-Task Open-Source Benchmark for the Literal SyPet Python Port (`sypet_py`).

Strictly separates `verified_train_io` (given to `solve_python_task`) from `verified_heldout_io`
(evaluated ONLY AFTER synthesis finishes in a clean isolated namespace!).
Saves JSON summary and renders the locked 6-column Markdown progress table via `report_table.py`.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import datetime
import json
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Research.functional_v1.report_table import (  # noqa: E402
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


class _EvalTimeout(Exception):
    pass


def _alarm_handler(signum: int, frame: Any) -> None:
    raise _EvalTimeout("case_timeout")


def _build_eval_namespace(
    one_hop_context: str,
    package: str,
    rel_file: str,
    fn_name: str,
) -> Dict[str, Any]:
    """Build clean isolated evaluation namespace matching the task's non-target 1-hop environment."""
    ns: Dict[str, Any] = {"__name__": "__sypet_eval__", "datetime": datetime}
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


def _eval_on_cases(
    code: str,
    fn_name: str,
    one_hop_context: str,
    package: str,
    rel_file: str,
    raw_cases: List[Dict[str, Any]],
    per_case_timeout_s: float = 2.0,
) -> Tuple[int, int, List[Dict[str, Any]]]:
    total = len(raw_cases)
    if not code or not code.strip():
        return 0, total, [{"error": "no_synthesized_code"}]
    ns = _build_eval_namespace(one_hop_context, package, rel_file, fn_name)
    try:
        exec(compile(ast.parse(code), "<sypet_candidate>", "exec"), ns)
    except Exception as exc:
        return 0, total, [{"error": f"compile_or_exec_error: {type(exc).__name__}: {exc}"}]
    fn_obj = ns.get(fn_name)
    if not callable(fn_obj):
        return 0, total, [{"error": f"missing_callable_{fn_name}"}]

    passed = 0
    failures: List[Dict[str, Any]] = []
    for idx, row in enumerate(raw_cases):
        raw_ins = row.get("inputs", {})
        dec_ins = (
            {k: decode_task_value(v) for k, v in raw_ins.items()}
            if isinstance(raw_ins, dict)
            else [decode_task_value(v) for v in raw_ins]
        )
        dec_exp = decode_task_value(row["output"] if "output" in row else row.get("expected"))
        old = signal.signal(signal.SIGALRM, _alarm_handler)
        signal.setitimer(signal.ITIMER_REAL, float(per_case_timeout_s))
        try:
            got = _call_fn_safe(fn_obj, dec_ins)
            if _values_match(got, dec_exp):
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


def run_one_task(payload: Tuple[int, Dict[str, Any], float]) -> Dict[str, Any]:
    idx, task, timeout_s = payload
    fn_id = str(task["fn_id"])
    fn_name = str(task["fn_name"])
    package = str(task.get("package", ""))
    rel_file = str(task.get("rel_file", ""))
    one_hop = str(task.get("one_hop_context", ""))
    train_io = list(task.get("verified_train_io") or [])
    heldout_io = list(task.get("verified_heldout_io") or [])

    # STRICT SEPARATION: heldout_io is NEVER passed into task_spec!
    task_spec = {
        "id": idx,
        "fn_id": fn_id,
        "fn_name": fn_name,
        "signature": str(task.get("signature", "")),
        "param_names": list(task.get("param_names") or []),
        "package": package,
        "rel_file": rel_file,
        "one_hop_context": one_hop,
        "train_io": train_io,
    }
    res = solve_python_task(
        task_spec,
        timeout_s=timeout_s,
        max_timeline=5,
        round_robin=True,
        round_robin_range=3,
        round_robin_iterations_limit=25,
        max_completions_per_sketch=32,
        include_module_siblings=True,
    )

    ho_passed, ho_total, ho_failures = _eval_on_cases(
        res["code"], fn_name, one_hop, package, rel_file, heldout_io
    )
    return {
        "fn_id": fn_id,
        "package": package,
        "fn_name": fn_name,
        "signature": str(task.get("signature", "")),
        "status": res["status"],
        "elapsed_s": res["elapsed_s"],
        "code": res["code"],
        "train_passed": int((res.get("diagnostics") or {}).get("train_passed", 0)),
        "train_total": len(train_io),
        "heldout_passed": ho_passed,
        "heldout_total": ho_total,
        "full_pass": (ho_total > 0 and ho_passed == ho_total),
        "heldout_failures_sample": ho_failures,
        "diagnostics": res.get("diagnostics") or {},
        "coverage_summary": res.get("coverage_summary") or {},
    }


def _run_task_isolated_subprocess(
    script_path: Path,
    dataset_path: str,
    fn_id: str,
    idx: int,
    timeout_s: float,
    t_raw: Dict[str, Any],
) -> Dict[str, Any]:
    """Run one task in a fresh isolated OS subprocess so a third-party crash/OOM/exit can never
    poison any sibling task."""
    with tempfile.NamedTemporaryFile(prefix=f"sypet_t{idx}_", suffix=".json", delete=False) as tf:
        tmp_out = Path(tf.name)
    try:
        cmd = [
            sys.executable,
            str(script_path),
            "--dataset",
            dataset_path,
            "--single-task-id",
            fn_id,
            "--single-task-idx",
            str(idx),
            "--out-json",
            str(tmp_out),
            "--timeout-s",
            str(timeout_s),
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=float(timeout_s) + 20.0,
        )
        if tmp_out.exists() and tmp_out.stat().st_size > 0:
            return json.loads(tmp_out.read_text(encoding="utf-8"))
        err_msg = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[-240:]
        return {
            "fn_id": fn_id,
            "package": str(t_raw.get("package", "")),
            "fn_name": str(t_raw.get("fn_name", "")),
            "signature": str(t_raw.get("signature", "")),
            "status": "ERROR",
            "elapsed_s": 0.0,
            "code": "",
            "train_passed": 0,
            "train_total": len(t_raw.get("verified_train_io") or []),
            "heldout_passed": 0,
            "heldout_total": len(t_raw.get("verified_heldout_io") or []),
            "full_pass": False,
            "heldout_failures_sample": [{"error": f"subproc_exit:{err_msg}"}],
            "diagnostics": {"error": f"subproc_exit:{err_msg}"},
            "coverage_summary": {},
        }
    except subprocess.TimeoutExpired:
        return {
            "fn_id": fn_id,
            "package": str(t_raw.get("package", "")),
            "fn_name": str(t_raw.get("fn_name", "")),
            "signature": str(t_raw.get("signature", "")),
            "status": "TIMEOUT",
            "elapsed_s": round(float(timeout_s), 2),
            "code": "",
            "train_passed": 0,
            "train_total": len(t_raw.get("verified_train_io") or []),
            "heldout_passed": 0,
            "heldout_total": len(t_raw.get("verified_heldout_io") or []),
            "full_pass": False,
            "heldout_failures_sample": [{"error": "hard_subprocess_timeout"}],
            "diagnostics": {"error": "hard_subprocess_timeout"},
            "coverage_summary": {},
        }
    finally:
        try:
            tmp_out.unlink(missing_ok=True)
        except OSError:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone zero-LLM 30-task benchmark for sypet_py")
    parser.add_argument("--dataset", required=True, help="Path to oss_single_section_todo_dataset.json")
    parser.add_argument("--sweep-summary", default="", help="Path to sweep_v1_4_30/sweep_summary.json")
    parser.add_argument("--out-json", required=True, help="Output summary JSON path")
    parser.add_argument("--timeout-s", type=float, default=20.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--single-task-id", default="", help="Internal: run exactly one task by fn_id")
    parser.add_argument("--single-task-idx", type=int, default=1)
    args = parser.parse_args()

    t0 = time.perf_counter()
    ds = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    by_id = {f["fn_id"]: f for f in ds["functions"]}

    if args.single_task_id:
        r = run_one_task((args.single_task_idx, by_id[args.single_task_id], args.timeout_s))
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(r, indent=2), encoding="utf-8")
        return 0

    sweep = json.loads(Path(args.sweep_summary).read_text(encoding="utf-8"))
    target_ids = [t["fn_id"] for t in sweep["tasks"]]
    selected = [by_id[fid] for fid in target_ids if fid in by_id]

    print("[TOWER_STEP 1/2] Running standalone zero-LLM SyPet across 30 open-source tasks (isolated per-task subprocesses)", flush=True)
    script_path = Path(__file__).resolve()
    results_by_id: Dict[str, Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        fut_to_fid = {
            ex.submit(
                _run_task_isolated_subprocess,
                script_path,
                args.dataset,
                t["fn_id"],
                i + 1,
                args.timeout_s,
                t,
            ): t["fn_id"]
            for i, t in enumerate(selected)
        }
        for fut in concurrent.futures.as_completed(fut_to_fid):
            r = fut.result()
            results_by_id[r["fn_id"]] = r
            done = len(results_by_id)
            print(
                f"[TOWER_PROGRESS {done}/{len(selected)} tasks] {r['fn_id']} "
                f"status={r['status']} train={r['train_passed']}/{r['train_total']} "
                f"heldout={r['heldout_passed']}/{r['heldout_total']} t={r['elapsed_s']:.2f}s",
                flush=True,
            )

    print("[TOWER_STEP 2/2] Rendering locked 6-column progress table and saving summary", flush=True)

    ordered = [results_by_id[fid] for fid in target_ids if fid in results_by_id]
    sypet_row = row_from_task_results(
        "SyPet (literal port, standalone)",
        ordered,
        target_total=len(target_ids),
    )
    table_md = render_progress_table([sypet_row])

    total_ho_p = sum(r["heldout_passed"] for r in ordered)
    total_ho_t = sum(r["heldout_total"] for r in ordered)
    summary = {
        "benchmark": "sypet_py_standalone_30",
        "solver": "SyPet (literal 1:1 port of utopia-group/sypet commit 82cbf47)",
        "zero_llm": True,
        "heldout_strictly_disjoint": True,
        "completed_tasks": len(ordered),
        "target_tasks": len(target_ids),
        "timeout_per_task_s": args.timeout_s,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "heldout_passed": total_ho_p,
        "heldout_total": total_ho_t,
        "heldout_pct": round(100.0 * total_ho_p / max(1, total_ho_t), 1),
        "full_pass_count": sum(1 for r in ordered if r["full_pass"]),
        "table_rows": [sypet_row],
        "table_md": table_md,
        "tasks": ordered,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n" + table_md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
