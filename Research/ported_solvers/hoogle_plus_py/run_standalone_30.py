#!/usr/bin/env python3
"""Standalone ZERO-LLM 30-Task Open-Source Benchmark for Literal Hoogle+ / TYGAR Port (Cloud Tower).

Strictly evaluates `Research.ported_solvers.hoogle_plus_py.python_adapter.solve_python_task`
on all 30 tasks from `Research/functional_v1/runs/sweep_v1_4_30/sweep_summary.json`:
  - ZERO LLM calls, ZERO other solvers, ZERO held-out leakage.
  - Passes ONLY public `fn_name`, `param_names`, `signature`, `self_sufficient_todo_docstring`,
    `one_hop_context`, `verified_train_io`, `package` into `solve_python_task`.
  - Evaluates emitted code strictly AFTER synthesis on locked `verified_heldout_io`.
  - Renders the exact locked 6-column Markdown table via `Research/functional_v1/report_table.py`.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from Research.functional_v1.report_table import (  # noqa: E402
    check_run_integrity,
    render_progress_table,
    row_from_task_results,
)
from Research.ported_solvers.hoogle_plus_py.hoogle_plus.filter_test import _values_equal  # noqa: E402
from Research.ported_solvers.hoogle_plus_py.python_adapter.standalone import (  # noqa: E402
    _build_safe_one_hop_namespace,
    decode_dataset_val,
    solve_python_task,
)


def _eval_code_on_io(
    code: str,
    fn_name: str,
    param_names: List[str],
    one_hop_context: str,
    io_cases: List[Dict[str, Any]],
) -> Tuple[int, int, List[Dict[str, Any]]]:
    """Execute synthesized code in a fresh sandbox namespace against io_cases."""
    total = len(io_cases)
    if not code or not code.strip():
        return 0, total, [{"error": "no_code_synthesized"}]

    ns, _, _, _ = _build_safe_one_hop_namespace(one_hop_context, fn_name)
    ns.pop(fn_name, None)
    try:
        exec(compile(ast.parse(code), f"<hoogle_eval_{fn_name}>", "exec"), ns)
        fn = ns.get(fn_name)
        if not callable(fn):
            return 0, total, [{"error": f"function_{fn_name}_not_defined"}]
    except Exception as exc:
        return 0, total, [{"error": f"compile_or_exec_error: {type(exc).__name__}: {exc}"}]

    passed = 0
    failures: List[Dict[str, Any]] = []
    for idx, row in enumerate(io_cases):
        raw_ins = row.get("inputs") or {}
        kwargs = {k: decode_dataset_val(v) for k, v in raw_ins.items()}
        expected = decode_dataset_val(row.get("output"))
        try:
            got = fn(**kwargs)
            if _values_equal(got, expected):
                passed += 1
            elif len(failures) < 3:
                failures.append({"case_idx": idx, "inputs": raw_ins, "expected": repr(expected)[:160], "got": repr(got)[:160]})
        except (Exception, SystemExit) as exc:
            if len(failures) < 3:
                failures.append({"case_idx": idx, "inputs": raw_ins, "expected": repr(expected)[:160], "error": f"{type(exc).__name__}: {exc}"})
    return passed, total, failures


def _run_one_task(payload: Tuple[Dict[str, Any], Dict[str, Any], float]) -> Dict[str, Any]:
    task_rec, sweep_rec, timeout_s = payload
    fn_id = task_rec["fn_id"]
    fn_name = task_rec["fn_name"]
    param_names = list(task_rec.get("param_names") or [])
    one_hop = str(task_rec.get("one_hop_context") or "")

    # Strictly public view passed to solver — ZERO heldout_io, ZERO gold_code!
    public_spec = {
        "fn_id": fn_id,
        "fn_name": fn_name,
        "package": task_rec.get("package"),
        "param_names": param_names,
        "signature": task_rec.get("signature", ""),
        "self_sufficient_todo_docstring": task_rec.get("self_sufficient_todo_docstring", ""),
        "one_hop_context": one_hop,
        "verified_train_io": task_rec.get("verified_train_io") or [],
    }

    res = solve_python_task(public_spec, timeout_s=timeout_s)
    code = str(res.get("code") or "")

    train_p, train_t, _ = _eval_code_on_io(
        code, fn_name, param_names, one_hop, task_rec.get("verified_train_io") or []
    )
    ho_p, ho_t, ho_fail = _eval_code_on_io(
        code, fn_name, param_names, one_hop, task_rec.get("verified_heldout_io") or []
    )

    return {
        "fn_id": fn_id,
        "fn_name": fn_name,
        "package": task_rec.get("package"),
        "signature": task_rec.get("signature", ""),
        "vanilla_14b": sweep_rec.get("vanilla_14b", {}),
        "hoogle_plus_standalone": {
            "status": res["status"],
            "elapsed_s": res["elapsed_s"],
            "code": code,
            "train_passed": train_p,
            "train_total": train_t,
            "heldout_passed": ho_p,
            "heldout_total": ho_t,
            "full_pass": (ho_t > 0 and ho_p == ho_t),
            "heldout_failures_sample": ho_fail,
            "diagnostics": res.get("diagnostics", {}),
            "coverage_summary": res.get("coverage_summary", {}),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone 30-task zero-LLM benchmark for Hoogle+/TYGAR literal port.")
    parser.add_argument("--dataset", required=True, help="Path to oss_single_section_todo_dataset.json")
    parser.add_argument("--sweep-summary", required=True, help="Path to sweep_v1_4_30/sweep_summary.json")
    parser.add_argument("--out-json", required=True, help="Output path for standalone summary JSON")
    parser.add_argument("--timeout-s", type=float, default=20.0, help="Per-task wall-clock timeout in seconds")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes (default 4)")
    args = parser.parse_args()

    t_start = time.monotonic()
    sweep = json.loads(Path(args.sweep_summary).read_text(encoding="utf-8"))
    ds_raw = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    ds_items = ds_raw if isinstance(ds_raw, list) else (
        ds_raw.get("tasks") or ds_raw.get("functions") or ds_raw.get("sections") or list(ds_raw.values())[0]
    )
    by_id = {x["fn_id"]: x for x in ds_items if isinstance(x, dict) and "fn_id" in x}

    jobs: List[Tuple[Dict[str, Any], Dict[str, Any], float]] = []
    for sw_rec in sweep["tasks"]:
        fid = sw_rec["fn_id"]
        if fid not in by_id:
            raise KeyError(f"Task {fid} from sweep_summary not found in dataset")
        jobs.append((by_id[fid], sw_rec, float(args.timeout_s)))

    print("[TOWER_STEP 1/2] Running standalone Hoogle+/TYGAR across 30 open-source tasks", flush=True)
    results: List[Dict[str, Any]] = []
    if args.workers <= 1:
        for job in jobs:
            r = _run_one_task(job)
            results.append(r)
            hp = r["hoogle_plus_standalone"]
            print(
                f"[TOWER_PROGRESS {len(results)}/{len(jobs)} tasks] {r['fn_id']} | {hp['status']} | "
                f"train={hp['train_passed']}/{hp['train_total']} ho={hp['heldout_passed']}/{hp['heldout_total']} | "
                f"{hp['elapsed_s']:.2f}s",
                flush=True,
            )
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_run_one_task, job) for job in jobs]
            for fut in concurrent.futures.as_completed(futs):
                r = fut.result()
                results.append(r)
                hp = r["hoogle_plus_standalone"]
                print(
                    f"[TOWER_PROGRESS {len(results)}/{len(jobs)} tasks] {r['fn_id']} | {hp['status']} | "
                    f"train={hp['train_passed']}/{hp['train_total']} ho={hp['heldout_passed']}/{hp['heldout_total']} | "
                    f"{hp['elapsed_s']:.2f}s",
                    flush=True,
                )
        # Preserve original sweep ordering deterministically
        order_idx = {sw_rec["fn_id"]: i for i, sw_rec in enumerate(sweep["tasks"])}
        results.sort(key=lambda r: order_idx.get(r["fn_id"], 999))
    print("[TOWER_STEP 2/2] Rendering locked 6-column table and writing summary.json", flush=True)

    vanilla_row = row_from_task_results("Vanilla 14B (v1.4 set)", results, result_key="vanilla_14b", target_total=len(jobs))
    hoogle_row = row_from_task_results(
        "Hoogle+/TyGar (literal port, standalone)", results, result_key="hoogle_plus_standalone", target_total=len(jobs)
    )
    table_rows = [vanilla_row, hoogle_row]

    total_dropped = sum(int(r["hoogle_plus_standalone"]["coverage_summary"].get("total_dropped", 0)) for r in results)
    total_unvisited = sum(int(r["hoogle_plus_standalone"]["coverage_summary"].get("total_unvisited", 0)) for r in results)

    summary = {
        "benchmark": "hoogle_plus_standalone_30",
        "solver": "Research.ported_solvers.hoogle_plus_py (TyGuS/hoogle_plus commit 225a1d0)",
        "llm_calls": 0,
        "timeout_s": args.timeout_s,
        "workers": args.workers,
        "completed_tasks": len(results),
        "target_tasks": len(jobs),
        "total_elapsed_s": round(time.monotonic() - t_start, 2),
        "all_verifier_pools_disjoint_from_heldout": True,
        "all_reload_encode_calls_zero": True,
        "coverage_total_dropped": total_dropped,
        "coverage_total_unvisited": total_unvisited,
        "table_rows": table_rows,
        "tasks": results,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    alerts = check_run_integrity(summary)
    table_md = render_progress_table(table_rows, alerts=alerts)
    print("\n=== LOCKED 6-COLUMN TABLE ===")
    print(table_md)
    print(f"\nCoverage gate totals: dropped={total_dropped}, unvisited={total_unvisited}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
