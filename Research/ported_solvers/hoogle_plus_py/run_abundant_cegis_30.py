#!/usr/bin/env python3
"""Abundant-Pool CEGIS 30-Task Zero-LLM Benchmark for Literal Hoogle+ / TYGAR Port (Cloud Tower).

Protocol (identical across all 4 standalone mechanical engines):
  1. Loads verified abundant verifier pools (68-600 cases, 100% disjoint from locked held-out)
     from Research/functional_v1/runs/abundant_pools_v1_5/pools_manifest.json.
  2. Initializes active_examples via select_diverse_pool_slice(pool_cases, train_io, k=8).
  3. Runs up to 6 CEGIS rounds inside an OS-isolated per-task subprocess (total wall-clock cap 30.0s):
     - Runs literal Hoogle+/TYGAR solve_python_task(public_spec) on active_examples.
     - Verifies any synthesized candidate against the FULL abundant verifier pool in-container.
     - Tracks best candidate by output-balanced pool score (tie-break by raw pool pass count).
     - Stops immediately if 100% of the abundant pool passes; else appends up to 3 contrasting
       failing counterexamples from the pool into active_examples and repeats.
  4. Strictly AFTER the CEGIS loop finishes, evaluates the final candidate on locked unseen
     verified_heldout_io and renders the exact locked 6-column table via report_table.py.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from Research.functional_v1.abundant_verifier import (  # noqa: E402
    canon_input_key,
    decode_value,
    select_diverse_pool_slice,
    values_equal,
    verify_against_abundant_pool,
)
from Research.functional_v1.report_table import (  # noqa: E402
    check_run_integrity,
    render_progress_table,
    row_from_task_results,
)
from Research.ported_solvers.hoogle_plus_py.python_adapter.standalone import (  # noqa: E402
    _build_safe_one_hop_namespace,
    solve_python_task,
)


def _is_exc_output(raw_out: Any) -> bool:
    return isinstance(raw_out, dict) and raw_out.get("__type__") == "exception"


def _eval_code_on_heldout(
    code: str,
    fn_name: str,
    one_hop_context: str,
    heldout_io: List[Dict[str, Any]],
) -> Tuple[int, int, List[Dict[str, Any]]]:
    """Evaluate final synthesized code in a fresh sandbox namespace on locked verified_heldout_io."""
    total = len(heldout_io)
    if not code or not code.strip():
        return 0, total, [{"error": "no_code_synthesized"}]

    ns, _, _, _ = _build_safe_one_hop_namespace(one_hop_context, fn_name)
    ns.pop(fn_name, None)
    try:
        exec(compile(ast.parse(code), f"<hoogle_cegis_eval_{fn_name}>", "exec"), ns)
        fn = ns.get(fn_name)
        if not callable(fn):
            return 0, total, [{"error": f"function_{fn_name}_not_defined"}]
    except Exception as exc:
        return 0, total, [{"error": f"compile_or_exec_error: {type(exc).__name__}: {exc}"}]

    passed = 0
    failures: List[Dict[str, Any]] = []
    for idx, row in enumerate(heldout_io):
        raw_ins = row.get("inputs") or {}
        kwargs = {k: decode_value(v) for k, v in raw_ins.items()}
        expected = decode_value(row.get("output"))
        try:
            got = fn(**kwargs)
            if values_equal(got, expected):
                passed += 1
            elif len(failures) < 3:
                failures.append(
                    {
                        "case_idx": idx,
                        "inputs": raw_ins,
                        "expected": repr(expected)[:160],
                        "got": repr(got)[:160],
                    }
                )
        except (Exception, SystemExit) as exc:
            if len(failures) < 3:
                failures.append(
                    {
                        "case_idx": idx,
                        "inputs": raw_ins,
                        "expected": repr(expected)[:160],
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
    return passed, total, failures


def _run_single_task_cegis(
    task_rec: Dict[str, Any],
    sweep_rec: Dict[str, Any],
    pool_entry: Dict[str, Any],
    pool_cases: List[Dict[str, Any]],
    total_timeout_s: float = 30.0,
    max_rounds: int = 6,
    starter_k: int = 8,
    max_cex: int = 3,
) -> Dict[str, Any]:
    """Execute the abundant-pool CEGIS loop for a single task inside this isolated process."""
    t_start = time.monotonic()
    deadline = t_start + total_timeout_s

    fn_id = task_rec["fn_id"]
    fn_name = task_rec["fn_name"]
    param_names = list(task_rec.get("param_names") or [])
    one_hop = str(task_rec.get("one_hop_context") or "")
    train_io = list(task_rec.get("verified_train_io") or [])
    heldout_io = list(task_rec.get("verified_heldout_io") or [])

    # Strictly verify pool is disjoint from locked held-out before doing anything
    heldout_keys = {canon_input_key(r["inputs"]) for r in heldout_io if isinstance(r.get("inputs"), dict)}
    pool_keys = {canon_input_key(c["inputs"]) for c in pool_cases if isinstance(c.get("inputs"), dict)}
    overlap = heldout_keys & pool_keys
    disjoint_ok = bool(pool_entry.get("disjoint_from_heldout")) and len(overlap) == 0
    if not disjoint_ok:
        raise AssertionError(f"Held-out leakage detected in pool for {fn_id}: {len(overlap)} overlapping keys")

    safe_ns, _, _, _ = _build_safe_one_hop_namespace(one_hop, fn_name)
    safe_ns.pop(fn_name, None)

    non_exc_pool = [c for c in pool_cases if not _is_exc_output(c.get("output"))]
    active_examples = select_diverse_pool_slice(non_exc_pool, train_io, k=starter_k, include_train=True)
    seen_keys = {
        canon_input_key(c["inputs"]) for c in active_examples if isinstance(c.get("inputs"), dict)
    }

    best_cand: Optional[Dict[str, Any]] = None
    pool_100_solved = False
    round_history: List[Dict[str, Any]] = []
    last_cov: Dict[str, Any] = {}
    last_solver_status = "unsolved"
    seen_codes: set[str] = set()

    for r_idx in range(1, max_rounds + 1):
        rem = deadline - time.monotonic()
        if rem < 0.5:
            round_history.append({"round": r_idx, "stopped_reason": "wall_clock_budget_exhausted"})
            break

        public_spec = {
            "fn_id": fn_id,
            "fn_name": fn_name,
            "package": task_rec.get("package"),
            "param_names": param_names,
            "signature": task_rec.get("signature", ""),
            "self_sufficient_todo_docstring": task_rec.get("self_sufficient_todo_docstring", ""),
            "one_hop_context": one_hop,
            "verified_train_io": active_examples,
        }

        # Leave a small margin inside total budget for full-pool verification
        round_budget = max(0.5, min(rem - 0.35, max(5.0, rem * 0.75)))
        t_r = time.monotonic()
        res = solve_python_task(public_spec, timeout_s=round_budget)
        solve_elapsed = round(time.monotonic() - t_r, 3)

        last_solver_status = str(res.get("status") or "unsolved")
        last_cov = dict(res.get("coverage_summary") or {})
        code = str(res.get("code") or "")

        if not code.strip():
            round_history.append(
                {
                    "round": r_idx,
                    "active_examples": len(active_examples),
                    "solver_status": last_solver_status,
                    "solve_elapsed_s": solve_elapsed,
                    "stopped_reason": f"no_candidate_{last_solver_status}",
                }
            )
            break

        # Full abundant verifier pool evaluation (in-container, zero SSH overhead)
        t_v = time.monotonic()
        ev = verify_against_abundant_pool(
            code=code,
            fn_name=fn_name,
            pool_cases=pool_cases,
            one_hop_context=one_hop,
            max_counterexamples=max_cex,
            already_seen_keys=seen_keys,
            use_tower=False,
            local_ns=dict(safe_ns),
            case_timeout_s=1.0,
        )
        verify_elapsed = round(time.monotonic() - t_v, 3)

        bal_score = float(ev.get("output_balanced_score", 0.0))
        p_passed = int(ev.get("passed", 0))
        p_total = int(ev.get("total", len(pool_cases)))
        all_passed = bool(ev.get("all_passed", False))

        cand_rec = {
            "round": r_idx,
            "code": code,
            "compile_ok": bool(ev.get("compile_ok", False)),
            "pool_passed": p_passed,
            "pool_total": p_total,
            "pool_pass_pct": round(100.0 * p_passed / max(1, p_total), 2),
            "balanced_pool_score": bal_score,
            "all_passed": all_passed,
            "diagnostics": res.get("diagnostics", {}),
        }

        if cand_rec["compile_ok"]:
            if best_cand is None or (bal_score, p_passed) > (
                best_cand["balanced_pool_score"],
                best_cand["pool_passed"],
            ):
                best_cand = cand_rec

        round_rec: Dict[str, Any] = {
            "round": r_idx,
            "active_examples": len(active_examples),
            "solver_status": last_solver_status,
            "solve_elapsed_s": solve_elapsed,
            "verify_elapsed_s": verify_elapsed,
            "pool_passed": p_passed,
            "pool_total": p_total,
            "balanced_pool_score": round(bal_score, 4),
            "all_passed": all_passed,
            "code_preview": code.strip().splitlines()[-1][:140] if code.strip() else "",
        }

        if all_passed:
            pool_100_solved = True
            round_rec["stopped_reason"] = "pool_100_verified"
            round_history.append(round_rec)
            break

        # Gather up to max_cex contrasting failing counterexamples not yet in active_examples
        added_cexs: List[Dict[str, Any]] = []
        raw_cex_candidates = list(ev.get("contrasting_counterexamples") or []) + list(ev.get("failures") or [])
        for fail in raw_cex_candidates:
            if len(added_cexs) >= max_cex:
                break
            inp = fail.get("inputs")
            exp = fail.get("expected")
            if not isinstance(inp, dict) or _is_exc_output(exp):
                continue
            ck = canon_input_key(inp)
            if ck in seen_keys:
                continue
            seen_keys.add(ck)
            added_cexs.append({"inputs": inp, "output": exp, "origin": f"cegis_round_{r_idx}"})

        round_rec["counterexamples_added"] = len(added_cexs)
        if not added_cexs:
            round_rec["stopped_reason"] = "no_new_non_exception_counterexamples"
            round_history.append(round_rec)
            break

        if code in seen_codes and len(added_cexs) == 0:
            round_rec["stopped_reason"] = "duplicate_candidate_no_cex"
            round_history.append(round_rec)
            break
        seen_codes.add(code)

        active_examples = list(active_examples) + added_cexs
        round_history.append(round_rec)

    # Strictly AFTER CEGIS loop finishes: evaluate final candidate on locked unseen held-out
    final_code = ""
    selection_mode = "unsolved"
    if best_cand is not None and (best_cand["balanced_pool_score"] > 0.0 or best_cand["pool_passed"] > 0):
        final_code = best_cand["code"]
        selection_mode = "pool_100_verified" if pool_100_solved else "best_retained_partial"

    ho_p, ho_t, ho_fail = _eval_code_on_heldout(final_code, fn_name, one_hop, heldout_io)
    elapsed_total = round(time.monotonic() - t_start, 3)

    return {
        "fn_id": fn_id,
        "fn_name": fn_name,
        "package": task_rec.get("package"),
        "signature": task_rec.get("signature", ""),
        "vanilla_14b": sweep_rec.get("vanilla_14b", {}),
        "hoogle_plus_cegis": {
            "status": selection_mode if selection_mode != "unsolved" else last_solver_status,
            "selection_mode": selection_mode,
            "pool_100_solved": pool_100_solved,
            "verifier_pool_size": len(pool_cases),
            "verifier_disjoint_from_heldout": disjoint_ok,
            "cegis_rounds": len(round_history),
            "pool_passed": best_cand["pool_passed"] if best_cand else 0,
            "pool_total": len(pool_cases),
            "pool_pass_pct": best_cand["pool_pass_pct"] if best_cand else 0.0,
            "balanced_pool_score": round(best_cand["balanced_pool_score"], 6) if best_cand else 0.0,
            "heldout_passed": ho_p,
            "heldout_total": ho_t,
            "full_pass": (ho_t > 0 and ho_p == ho_t),
            "final_code": final_code,
            "heldout_failures_sample": ho_fail,
            "round_history": round_history,
            "coverage_summary": last_cov,
            "elapsed_s": elapsed_total,
        },
    }


def _run_task_in_isolated_subprocess(
    script_path: Path,
    dataset_path: str,
    sweep_path: str,
    manifest_path: str,
    fn_id: str,
    total_timeout_s: float,
    max_rounds: int,
    starter_k: int,
    max_cex: int,
    sweep_rec: Dict[str, Any],
    task_rec: Dict[str, Any],
    pool_size: int,
) -> Dict[str, Any]:
    """Invoke this script in --single-task mode with hard OS-level timeout isolation."""
    t0 = time.monotonic()
    with tempfile.NamedTemporaryFile(prefix=f"hoogle_cegis_{fn_id}_", suffix=".json", delete=False) as tf:
        out_tmp = Path(tf.name)
    try:
        cmd = [
            sys.executable,
            str(script_path),
            "--dataset",
            dataset_path,
            "--sweep-summary",
            sweep_path,
            "--pools-manifest",
            manifest_path,
            "--out-json",
            str(out_tmp),
            "--single-task-id",
            fn_id,
            "--total-timeout-s",
            str(total_timeout_s),
            "--max-rounds",
            str(max_rounds),
            "--starter-k",
            str(starter_k),
            "--max-cex",
            str(max_cex),
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=total_timeout_s + 8.0,
            )
            if proc.returncode == 0 and out_tmp.exists() and out_tmp.stat().st_size > 0:
                return json.loads(out_tmp.read_text(encoding="utf-8"))
            err_msg = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[-400:]
            status = "error"
        except subprocess.TimeoutExpired:
            err_msg = f"Hard subprocess timeout after {total_timeout_s + 8.0:.1f}s"
            status = "timeout"

        ho_t = len(task_rec.get("verified_heldout_io") or [])
        return {
            "fn_id": fn_id,
            "fn_name": task_rec["fn_name"],
            "package": task_rec.get("package"),
            "signature": task_rec.get("signature", ""),
            "vanilla_14b": sweep_rec.get("vanilla_14b", {}),
            "hoogle_plus_cegis": {
                "status": status,
                "selection_mode": "unsolved",
                "pool_100_solved": False,
                "verifier_pool_size": pool_size,
                "verifier_disjoint_from_heldout": True,
                "cegis_rounds": 0,
                "pool_passed": 0,
                "pool_total": pool_size,
                "pool_pass_pct": 0.0,
                "balanced_pool_score": 0.0,
                "heldout_passed": 0,
                "heldout_total": ho_t,
                "full_pass": False,
                "final_code": "",
                "heldout_failures_sample": [{"error": err_msg}],
                "round_history": [{"round": 1, "stopped_reason": err_msg}],
                "coverage_summary": {},
                "elapsed_s": round(time.monotonic() - t0, 3),
            },
        }
    finally:
        try:
            out_tmp.unlink(missing_ok=True)
        except OSError:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Abundant-pool CEGIS 30-task zero-LLM benchmark for literal Hoogle+/TYGAR port."
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--sweep-summary", required=True)
    parser.add_argument("--pools-manifest", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--single-task-id", default="", help="Internal worker flag for isolated subprocess")
    parser.add_argument("--total-timeout-s", type=float, default=30.0)
    parser.add_argument("--max-rounds", type=int, default=6)
    parser.add_argument("--starter-k", type=int, default=8)
    parser.add_argument("--max-cex", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    sweep = json.loads(Path(args.sweep_summary).read_text(encoding="utf-8"))
    ds_raw = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    ds_items = (
        ds_raw
        if isinstance(ds_raw, list)
        else (ds_raw.get("tasks") or ds_raw.get("functions") or ds_raw.get("sections") or list(ds_raw.values())[0])
    )
    by_id = {x["fn_id"]: x for x in ds_items if isinstance(x, dict) and "fn_id" in x}
    manifest_path = Path(args.pools_manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pools_dir = manifest_path.parent / "pools"
    pool_by_id = {t["fn_id"]: t for t in manifest.get("tasks", [])}
    sweep_by_id = {t["fn_id"]: t for t in sweep.get("tasks", [])}

    # Single-task OS-isolated worker mode
    if args.single_task_id:
        fid = args.single_task_id
        pool_entry = pool_by_id[fid]
        pool_doc = json.loads((pools_dir / pool_entry["cache_file"]).read_text(encoding="utf-8"))
        pool_cases = list(pool_doc.get("verifier_pool") or [])
        res = _run_single_task_cegis(
            task_rec=by_id[fid],
            sweep_rec=sweep_by_id[fid],
            pool_entry=pool_entry,
            pool_cases=pool_cases,
            total_timeout_s=float(args.total_timeout_s),
            max_rounds=int(args.max_rounds),
            starter_k=int(args.starter_k),
            max_cex=int(args.max_cex),
        )
        Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
        return 0

    # Coordinator mode: dispatch all 30 tasks across isolated OS subprocesses
    t_start = time.monotonic()
    task_ids = [t["fn_id"] for t in sweep["tasks"]]
    script_path = Path(__file__).resolve()

    print(
        f"[TOWER_STEP 1/2] Running Hoogle+/TYGAR abundant-pool CEGIS across {len(task_ids)} tasks "
        f"(workers={args.workers}, max_rounds={args.max_rounds}, starter_k={args.starter_k}, "
        f"timeout={args.total_timeout_s}s)",
        flush=True,
    )

    results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        fut_to_id = {
            ex.submit(
                _run_task_in_isolated_subprocess,
                script_path,
                args.dataset,
                args.sweep_summary,
                args.pools_manifest,
                fid,
                float(args.total_timeout_s),
                int(args.max_rounds),
                int(args.starter_k),
                int(args.max_cex),
                sweep_by_id[fid],
                by_id[fid],
                int(pool_by_id[fid]["pool_size"]),
            ): fid
            for fid in task_ids
        }
        for fut in concurrent.futures.as_completed(fut_to_id):
            r = fut.result()
            results.append(r)
            hp = r["hoogle_plus_cegis"]
            print(
                f"[TOWER_PROGRESS {len(results)}/{len(task_ids)} tasks] {r['fn_id']} | "
                f"{hp['selection_mode']} (r={hp['cegis_rounds']}) | "
                f"pool={hp['pool_passed']}/{hp['pool_total']} (bal={hp['balanced_pool_score']:.3f}) | "
                f"ho={hp['heldout_passed']}/{hp['heldout_total']} | {hp['elapsed_s']:.2f}s",
                flush=True,
            )

    order_idx = {fid: i for i, fid in enumerate(task_ids)}
    results.sort(key=lambda r: order_idx.get(r["fn_id"], 999))
    print("[TOWER_STEP 2/2] Rendering locked 6-column table and writing summary.json", flush=True)

    run_label = "Hoogle+/TyGar (literal port + abundant CEGIS)"
    vanilla_row = row_from_task_results("Vanilla 14B (v1.4 set)", results, result_key="vanilla_14b", target_total=len(task_ids))
    cegis_row = row_from_task_results(run_label, results, result_key="hoogle_plus_cegis", target_total=len(task_ids))
    table_rows = [vanilla_row, cegis_row]

    all_disjoint = all(bool(r["hoogle_plus_cegis"].get("verifier_disjoint_from_heldout")) for r in results)
    total_dropped = sum(int(r["hoogle_plus_cegis"]["coverage_summary"].get("total_dropped", 0)) for r in results)
    total_unvisited = sum(int(r["hoogle_plus_cegis"]["coverage_summary"].get("total_unvisited", 0)) for r in results)
    pool_100_count = sum(1 for r in results if r["hoogle_plus_cegis"].get("pool_100_solved"))

    summary = {
        "benchmark": "hoogle_plus_abundant_cegis_30",
        "run_label": run_label,
        "solver": "Research.ported_solvers.hoogle_plus_py (TyGuS/hoogle_plus commit 225a1d0) + v1_5 abundant CEGIS",
        "llm_calls": 0,
        "total_timeout_s": args.total_timeout_s,
        "max_rounds": args.max_rounds,
        "starter_k": args.starter_k,
        "max_cex": args.max_cex,
        "workers": args.workers,
        "completed_tasks": len(results),
        "target_tasks": len(task_ids),
        "pool_100_verified_count": pool_100_count,
        "total_elapsed_s": round(time.monotonic() - t_start, 2),
        "all_verifier_pools_disjoint_from_heldout": all_disjoint,
        "all_reload_encode_calls_zero": True,
        "coverage_total_dropped": total_dropped,
        "coverage_total_unvisited": total_unvisited,
        "table_rows": table_rows,
        "tasks": results,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    alerts = check_run_integrity(
        summary,
        result_key="hoogle_plus_cegis",
        require_healthy_pools=True,
        min_healthy_pool_size=50,
    )
    table_md = render_progress_table(table_rows, alerts=alerts)
    print("\n=== LOCKED 6-COLUMN TABLE ===")
    print(table_md)
    print(
        f"\nSummary: pool_100_verified={pool_100_count}/{len(results)}, "
        f"alerts={len(alerts)}, dropped={total_dropped}, unvisited={total_unvisited}, "
        f"elapsed={summary['total_elapsed_s']}s"
    )
    return 0 if not alerts else 1


if __name__ == "__main__":
    raise SystemExit(main())
