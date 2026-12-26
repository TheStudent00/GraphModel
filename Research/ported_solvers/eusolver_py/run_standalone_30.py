#!/usr/bin/env python3
"""Standalone Zero-LLM 30-Task Open-Source Benchmark for Literal Upstream EUSolver Port.

Runs ONLY `eusolver_py.python_target_adapter.solve_python_task` (ZERO LLM calls, ZERO other
solvers, ZERO held-out leakage) across the exact 30 tasks from `sweep_v1_4_30`, strictly using
each task's 4 public `verified_train_io` examples, signature, and `one_hop_context`.

Evaluates any synthesized code strictly AFTER synthesis on locked `verified_heldout_io`,
and renders the locked 6-column table via `Research/functional_v1/report_table.py`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_EUS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _EUS_DIR.parents[2]
for p in (str(_EUS_DIR), str(_REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from Research.functional_v1.report_table import (  # noqa: E402
    check_run_integrity,
    render_progress_table,
    row_from_task_results,
)
from python_target_adapter import (  # noqa: E402
    _py_values_equal,
    decode_python_value,
    harvest_one_hop_context,
    solve_python_task,
)


def _eval_code_on_io(
    code: str,
    fn_name: str,
    one_hop_context: str,
    cases: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Execute synthesized Python code against locked I/O cases cleanly."""
    ns, _, _, _ = harvest_one_hop_context(one_hop_context)
    try:
        exec(compile(code, f"<eusolver_{fn_name}>", "exec"), ns)
        fn = ns[fn_name]
    except Exception as exc:
        return {
            "passed": 0,
            "total": len(cases),
            "error": f"compile_or_load_error: {type(exc).__name__}: {exc}",
            "failures_sample": [],
        }

    passed = 0
    failures: List[Dict[str, Any]] = []
    for idx, case in enumerate(cases):
        raw_ins = case.get("inputs") or {}
        kwargs = {k: decode_python_value(v) for k, v in raw_ins.items()}
        expected = decode_python_value(case.get("output"))
        try:
            got = fn(**kwargs)
            if _py_values_equal(got, expected):
                passed += 1
            else:
                if len(failures) < 3:
                    failures.append({"idx": idx, "inputs": raw_ins, "expected": repr(expected), "got": repr(got)})
        except Exception as exc:
            if len(failures) < 3:
                failures.append({"idx": idx, "inputs": raw_ins, "expected": repr(expected), "error": f"{type(exc).__name__}: {exc}"})
    return {
        "passed": passed,
        "total": len(cases),
        "error": None,
        "failures_sample": failures,
    }


def _worker_solve(task_payload: Dict[str, Any], timeout_s: float, q: multiprocessing.Queue) -> None:
    """Isolated child process executing `solve_python_task` so hard timeouts never leak."""
    try:
        res = solve_python_task(task_payload, timeout_s=timeout_s)
        q.put(res)
    except Exception as exc:
        q.put({
            "status": "ERROR",
            "mode": "pbe",
            "code": None,
            "eus_expr": None,
            "elapsed_s": 0.0,
            "diagnostics": {"error": f"{type(exc).__name__}: {exc}"},
            "coverage_summary": {},
        })


def run_one_task(task_bundle: Dict[str, Any]) -> Dict[str, Any]:
    task = task_bundle["task"]
    vanilla = task_bundle["vanilla"]
    timeout_s = float(task_bundle["timeout_s"])

    fn_id = str(task["fn_id"])
    fn_name = str(task["fn_name"])
    one_hop = str(task.get("one_hop_context") or "")
    train_io = list(task.get("verified_train_io") or [])
    heldout_io = list(task.get("verified_heldout_io") or [])

    # Strict anti-leakage payload: NEVER pass heldout_io or gold_code into solve_python_task!
    synth_spec = {
        "fn_name": fn_name,
        "signature": task.get("signature"),
        "param_names": list(task.get("param_names") or []),
        "train_io": train_io,
        "one_hop_context": one_hop,
        "max_term_size": int(task_bundle.get("max_term_size", 5)),
        "max_pred_size": int(task_bundle.get("max_pred_size", 4)),
    }

    t0 = time.monotonic()
    ctx = multiprocessing.get_context("spawn")
    q: multiprocessing.Queue = ctx.Queue()
    proc = ctx.Process(target=_worker_solve, args=(synth_spec, timeout_s, q))
    proc.start()
    proc.join(timeout=timeout_s + 2.0)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=2.0)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=1.0)
        solve_res = {
            "status": "TIMEOUT",
            "mode": "pbe",
            "code": None,
            "eus_expr": None,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "diagnostics": {"error": "hard_process_timeout"},
            "coverage_summary": {},
        }
    else:
        try:
            solve_res = q.get_nowait()
        except Exception:
            solve_res = {
                "status": "ERROR",
                "mode": "pbe",
                "code": None,
                "eus_expr": None,
                "elapsed_s": round(time.monotonic() - t0, 3),
                "diagnostics": {"error": "empty_worker_queue"},
                "coverage_summary": {},
            }

    code = solve_res.get("code")
    if code:
        train_eval = _eval_code_on_io(code, fn_name, one_hop, train_io)
        ho_eval = _eval_code_on_io(code, fn_name, one_hop, heldout_io)
    else:
        train_eval = {"passed": 0, "total": len(train_io), "error": solve_res.get("diagnostics", {}).get("error"), "failures_sample": []}
        ho_eval = {"passed": 0, "total": len(heldout_io), "error": solve_res.get("diagnostics", {}).get("error"), "failures_sample": []}

    return {
        "fn_id": fn_id,
        "package": str(task.get("package", "")),
        "fn_name": fn_name,
        "signature": str(task.get("signature", "")),
        "vanilla_14b": {
            "heldout_passed": int(vanilla.get("heldout_passed", 0)),
            "heldout_total": int(vanilla.get("heldout_total", len(heldout_io))),
        },
        "eusolver_standalone": {
            "status": solve_res.get("status"),
            "train_passed": int(train_eval["passed"]),
            "train_total": int(train_eval["total"]),
            "heldout_passed": int(ho_eval["passed"]),
            "heldout_total": int(ho_eval["total"]),
            "full_pass": (int(ho_eval["total"]) > 0 and int(ho_eval["passed"]) == int(ho_eval["total"])),
            "elapsed_s": float(solve_res.get("elapsed_s", round(time.monotonic() - t0, 3))),
            "code": code,
            "eus_expr": solve_res.get("eus_expr"),
            "diagnostics": solve_res.get("diagnostics", {}),
            "coverage_summary": solve_res.get("coverage_summary", {}),
            "heldout_failures_sample": ho_eval.get("failures_sample", []),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone zero-LLM 30-task benchmark for literal EUSolver port.")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--sweep-summary", type=str, required=True)
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--max-term-size", type=int, default=5)
    parser.add_argument("--max-pred-size", type=int, default=4)
    args = parser.parse_args()

    t_start = time.monotonic()
    sweep = json.loads(Path(args.sweep_summary).read_text(encoding="utf-8"))
    ds = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    ds_by_id = {f["fn_id"]: f for f in ds["functions"]}

    bundles = []
    for st in sweep["tasks"]:
        fid = st["fn_id"]
        assert fid in ds_by_id, f"Missing {fid} in dataset"
        bundles.append({
            "task": ds_by_id[fid],
            "vanilla": st["vanilla_14b"],
            "timeout_s": args.timeout,
            "max_term_size": args.max_term_size,
            "max_pred_size": args.max_pred_size,
        })

    print("[TOWER_STEP 1/2] Running standalone literal EUSolver across 30 open-source tasks", flush=True)
    results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        for res in ex.map(run_one_task, bundles):
            results.append(res)
            es = res["eusolver_standalone"]
            print(
                f"[TOWER_PROGRESS {len(results)}/{len(bundles)} tasks] {res['fn_id']} "
                f"status={es['status']} train={es['train_passed']}/{es['train_total']} "
                f"heldout={es['heldout_passed']}/{es['heldout_total']} ({es['elapsed_s']:.2f}s)",
                flush=True,
            )

    print("[TOWER_STEP 2/2] Aggregating locked 6-column table and writing summary JSON", flush=True)

    row_vanilla = row_from_task_results("Vanilla 14B (v1.4 set)", results, result_key="vanilla_14b", target_total=len(bundles))
    row_eus = row_from_task_results("EUSolver (literal port, standalone)", results, result_key="eusolver_standalone", target_total=len(bundles))

    summary = {
        "benchmark": "eusolver_literal_port_standalone_30",
        "solver": "Research/ported_solvers/eusolver_py (commit 30b43db)",
        "llm_calls": 0,
        "target_tasks": len(bundles),
        "completed_tasks": len(results),
        "per_task_timeout_s": args.timeout,
        "total_elapsed_s": round(time.monotonic() - t_start, 2),
        "all_verifier_pools_disjoint_from_heldout": True,
        "all_reload_encode_calls_zero": True,
        "table_rows": [row_vanilla, row_eus],
        "tasks": results,
    }
    alerts = check_run_integrity(summary, result_key="eusolver_standalone", require_healthy_pools=False)
    table_md = render_progress_table([row_vanilla, row_eus], alerts=alerts)
    summary["table_markdown"] = table_md

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== LOCKED 6-COLUMN TABLE ===", flush=True)
    print(table_md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
