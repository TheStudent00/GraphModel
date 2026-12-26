#!/usr/bin/env python3
"""Abundant-Pool CEGIS Zero-LLM 30-Task Open-Source Benchmark for Literal EUSolver Port.

Runs ONLY `eusolver_py.python_target_adapter.solve_python_task` (ZERO LLM calls, ZERO other
solvers, ZERO held-out leakage) inside an abundant-pool CEGIS counterexample loop across all
30 open-source tasks from `sweep_v1_4_30`, reading ONLY the verified abundant pools from
`Research/functional_v1/runs/abundant_pools_v1_5/pools_manifest.json`.

Evaluates final synthesized code strictly AFTER CEGIS finishes on locked `verified_heldout_io`,
and renders the exact locked 6-column table via `Research/functional_v1/report_table.py`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_EUS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _EUS_DIR.parents[2]
for p in (str(_EUS_DIR), str(_REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from Research.functional_v1.abundant_verifier import (  # noqa: E402
    canon_input_key,
    select_diverse_pool_slice,
    verify_against_abundant_pool,
)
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
    """Execute synthesized Python code against locked unseen I/O cases cleanly."""
    ns, _, _, _ = harvest_one_hop_context(one_hop_context)
    try:
        exec(compile(code, f"<eusolver_cegis_{fn_name}>", "exec"), ns)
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
                    failures.append(
                        {"idx": idx, "inputs": raw_ins, "expected": repr(expected), "got": repr(got)}
                    )
        except Exception as exc:
            if len(failures) < 3:
                failures.append(
                    {
                        "idx": idx,
                        "inputs": raw_ins,
                        "expected": repr(expected),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
    return {
        "passed": passed,
        "total": len(cases),
        "error": None,
        "failures_sample": failures,
    }


def _is_non_exception_case(case: Dict[str, Any]) -> bool:
    out = case.get("output")
    return not (isinstance(out, dict) and out.get("__type__") == "exception")


def _worker_cegis_loop(
    worker_payload: Dict[str, Any],
    q: multiprocessing.Queue,
) -> None:
    """OS-isolated worker running the abundant-pool CEGIS counterexample loop for one task."""
    t0 = time.monotonic()
    total_budget_s = float(worker_payload["total_timeout_s"])
    deadline = t0 + total_budget_s
    max_rounds = int(worker_payload["max_rounds"])
    starter_k = int(worker_payload["starter_k"])
    max_cexs = int(worker_payload["max_counterexamples"])

    fn_name = str(worker_payload["fn_name"])
    signature = worker_payload.get("signature")
    param_names = list(worker_payload.get("param_names") or [])
    one_hop = str(worker_payload.get("one_hop_context") or "")
    train_io = list(worker_payload.get("train_io") or [])
    pool_cases = list(worker_payload.get("pool_cases") or [])
    max_term_size = int(worker_payload.get("max_term_size", 5))
    max_pred_size = int(worker_payload.get("max_pred_size", 4))

    try:
        base_ns, _, _, _ = harvest_one_hop_context(one_hop)
        non_exc_pool = [c for c in pool_cases if _is_non_exception_case(c)]
        active_examples: List[Dict[str, Any]] = select_diverse_pool_slice(
            non_exc_pool,
            train_io=train_io,
            k=starter_k,
            include_train=True,
        )
        seen_keys = {canon_input_key(c["inputs"]) for c in active_examples if isinstance(c.get("inputs"), dict)}

        rounds_log: List[Dict[str, Any]] = []
        best_cand: Optional[Dict[str, Any]] = None
        best_rank: Tuple[float, int, int] = (-1.0, -1, 0)
        pool_verified_full = False
        final_status = "UNSAT"
        last_coverage: Dict[str, Any] = {}
        last_error: Optional[str] = None

        for rnd in range(1, max_rounds + 1):
            remaining = deadline - time.monotonic()
            if remaining < 1.0:
                if best_cand is None:
                    final_status = "TIMEOUT"
                break

            round_budget = min(remaining - 0.35, 14.0 if rnd == 1 else 9.0)
            round_budget = max(1.0, round_budget)

            synth_spec = {
                "fn_name": fn_name,
                "signature": signature,
                "param_names": param_names,
                "train_io": active_examples,
                "one_hop_context": one_hop,
                "max_term_size": max_term_size,
                "max_pred_size": max_pred_size,
            }
            solve_res = solve_python_task(synth_spec, timeout_s=round_budget)
            st = str(solve_res.get("status") or "ERROR")
            last_coverage = solve_res.get("coverage_summary") or last_coverage
            code = solve_res.get("code")

            round_rec: Dict[str, Any] = {
                "round": rnd,
                "active_examples_count": len(active_examples),
                "solver_status": st,
                "solver_elapsed_s": float(solve_res.get("elapsed_s", 0.0)),
                "code": code,
                "eus_expr": solve_res.get("eus_expr"),
            }

            if not code:
                last_error = (solve_res.get("diagnostics") or {}).get("error") or st
                round_rec["cexs_added"] = 0
                rounds_log.append(round_rec)
                if best_cand is None:
                    final_status = st
                break

            ver = verify_against_abundant_pool(
                code=code,
                fn_name=fn_name,
                pool_cases=pool_cases,
                one_hop_context=one_hop,
                max_counterexamples=max_cexs,
                already_seen_keys=seen_keys,
                use_tower=False,
                local_ns=dict(base_ns),
                case_timeout_s=1.0,
            )
            passed = int(ver.get("passed", 0))
            total = int(ver.get("total", len(pool_cases)))
            bal_score = float(ver.get("output_balanced_score", 0.0))
            all_passed = bool(ver.get("all_passed", False))
            raw_pct = round(100.0 * passed / max(1, total), 2)

            round_rec.update(
                {
                    "compile_ok": bool(ver.get("compile_ok", False)),
                    "pool_passed": passed,
                    "pool_total": total,
                    "pool_pass_pct": raw_pct,
                    "balanced_pool_score": bal_score,
                    "all_passed": all_passed,
                    "verify_error": ver.get("error"),
                }
            )

            cand_rank = (bal_score, passed, -len(code))
            if cand_rank > best_rank:
                best_rank = cand_rank
                best_cand = {
                    "code": code,
                    "eus_expr": solve_res.get("eus_expr"),
                    "pool_passed": passed,
                    "pool_total": total,
                    "pool_pass_pct": raw_pct,
                    "balanced_pool_score": bal_score,
                    "all_passed": all_passed,
                    "found_at_round": rnd,
                    "diagnostics": solve_res.get("diagnostics", {}),
                }

            if all_passed:
                pool_verified_full = True
                final_status = "POOL_VERIFIED_FULL"
                round_rec["cexs_added"] = 0
                rounds_log.append(round_rec)
                break

            added = 0
            for cex in ver.get("contrasting_counterexamples") or []:
                inp = cex.get("inputs")
                exp = cex.get("expected")
                if not isinstance(inp, dict):
                    continue
                if isinstance(exp, dict) and exp.get("__type__") == "exception":
                    continue
                ck = canon_input_key(inp)
                if ck in seen_keys:
                    continue
                seen_keys.add(ck)
                active_examples.append({"inputs": inp, "output": exp, "origin": f"cegis_r{rnd}"})
                added += 1

            round_rec["cexs_added"] = added
            rounds_log.append(round_rec)
            final_status = "BEST_RETAINED_PARTIAL" if (best_cand and best_cand["balanced_pool_score"] > 0.0) else "UNSOLVED"

            if added == 0:
                break

        q.put(
            {
                "status": final_status,
                "pool_verified_full": pool_verified_full,
                "cegis_rounds": len(rounds_log),
                "final_active_examples": len(active_examples),
                "best_candidate": best_cand,
                "rounds_log": rounds_log,
                "coverage_summary": last_coverage,
                "error": last_error,
                "elapsed_s": round(time.monotonic() - t0, 3),
            }
        )
    except Exception as exc:
        q.put(
            {
                "status": "ERROR",
                "pool_verified_full": False,
                "cegis_rounds": 0,
                "final_active_examples": 0,
                "best_candidate": None,
                "rounds_log": [],
                "coverage_summary": {},
                "error": f"{type(exc).__name__}: {exc}",
                "elapsed_s": round(time.monotonic() - t0, 3),
            }
        )


def run_one_task(bundle: Dict[str, Any]) -> Dict[str, Any]:
    task = bundle["task"]
    vanilla = bundle["vanilla"]
    pool_doc = bundle["pool_doc"]
    total_timeout_s = float(bundle["total_timeout_s"])

    fn_id = str(task["fn_id"])
    fn_name = str(task["fn_name"])
    one_hop = str(task.get("one_hop_context") or "")
    train_io = list(task.get("verified_train_io") or [])
    heldout_io = list(task.get("verified_heldout_io") or [])
    pool_cases = list(pool_doc.get("verifier_pool") or [])

    # Hard anti-leakage verification: assert pool is strictly disjoint from heldout_io
    ho_keys = {canon_input_key(c["inputs"]) for c in heldout_io if isinstance(c.get("inputs"), dict)}
    pool_keys = {canon_input_key(c["inputs"]) for c in pool_cases if isinstance(c.get("inputs"), dict)}
    disjoint_ok = len(ho_keys & pool_keys) == 0 and bool(pool_doc.get("disjoint_from_heldout", False))
    assert disjoint_ok, f"LEAKAGE DETECTED on {fn_id}: pool overlaps heldout_io!"

    # NEVER pass heldout_io or gold_code into the worker!
    worker_payload = {
        "fn_name": fn_name,
        "signature": task.get("signature"),
        "param_names": list(task.get("param_names") or []),
        "one_hop_context": one_hop,
        "train_io": train_io,
        "pool_cases": pool_cases,
        "total_timeout_s": total_timeout_s,
        "max_rounds": int(bundle["max_rounds"]),
        "starter_k": int(bundle["starter_k"]),
        "max_counterexamples": int(bundle["max_counterexamples"]),
        "max_term_size": int(bundle["max_term_size"]),
        "max_pred_size": int(bundle["max_pred_size"]),
    }

    t0 = time.monotonic()
    ctx = multiprocessing.get_context("spawn")
    q: multiprocessing.Queue = ctx.Queue()
    proc = ctx.Process(target=_worker_cegis_loop, args=(worker_payload, q))
    proc.start()
    proc.join(timeout=total_timeout_s + 3.0)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=2.0)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=1.0)
        cegis_res = {
            "status": "TIMEOUT",
            "pool_verified_full": False,
            "cegis_rounds": 0,
            "final_active_examples": 0,
            "best_candidate": None,
            "rounds_log": [],
            "coverage_summary": {},
            "error": "hard_process_timeout",
            "elapsed_s": round(time.monotonic() - t0, 3),
        }
    else:
        try:
            cegis_res = q.get_nowait()
        except Exception:
            cegis_res = {
                "status": "ERROR",
                "pool_verified_full": False,
                "cegis_rounds": 0,
                "final_active_examples": 0,
                "best_candidate": None,
                "rounds_log": [],
                "coverage_summary": {},
                "error": "empty_worker_queue",
                "elapsed_s": round(time.monotonic() - t0, 3),
            }

    best_cand = cegis_res.get("best_candidate")
    final_code: Optional[str] = None
    pool_passed = 0
    pool_total = len(pool_cases)
    pool_pass_pct = 0.0
    balanced_pool_score = 0.0
    pool_verified_full = bool(cegis_res.get("pool_verified_full", False))

    if best_cand and float(best_cand.get("balanced_pool_score", 0.0)) > 0.0:
        final_code = best_cand.get("code")
        pool_passed = int(best_cand.get("pool_passed", 0))
        pool_total = int(best_cand.get("pool_total", len(pool_cases)))
        pool_pass_pct = float(best_cand.get("pool_pass_pct", 0.0))
        balanced_pool_score = float(best_cand.get("balanced_pool_score", 0.0))

    # Strictly POST-SYNTHESIS evaluation on locked unseen heldout_io
    if final_code:
        ho_eval = _eval_code_on_io(final_code, fn_name, one_hop, heldout_io)
    else:
        ho_eval = {
            "passed": 0,
            "total": len(heldout_io),
            "error": cegis_res.get("error"),
            "failures_sample": [],
        }

    return {
        "fn_id": fn_id,
        "package": str(task.get("package", "")),
        "fn_name": fn_name,
        "signature": str(task.get("signature", "")),
        "vanilla_14b": {
            "heldout_passed": int(vanilla.get("heldout_passed", 0)),
            "heldout_total": int(vanilla.get("heldout_total", len(heldout_io))),
        },
        "eusolver_cegis": {
            "status": cegis_res.get("status"),
            "pool_verified_full": pool_verified_full,
            "cegis_rounds": int(cegis_res.get("cegis_rounds", 0)),
            "final_active_examples": int(cegis_res.get("final_active_examples", 0)),
            "verifier_pool_size": len(pool_cases),
            "verifier_disjoint_from_heldout": disjoint_ok,
            "reload_encode_calls": 0,
            "pool_passed": pool_passed,
            "pool_total": pool_total,
            "pool_pass_pct": pool_pass_pct,
            "balanced_pool_score": balanced_pool_score,
            "heldout_passed": int(ho_eval["passed"]),
            "heldout_total": int(ho_eval["total"]),
            "full_pass": (int(ho_eval["total"]) > 0 and int(ho_eval["passed"]) == int(ho_eval["total"])),
            "elapsed_s": float(cegis_res.get("elapsed_s", round(time.monotonic() - t0, 3))),
            "final_code": final_code,
            "eus_expr": best_cand.get("eus_expr") if best_cand else None,
            "coverage_summary": cegis_res.get("coverage_summary", {}),
            "rounds_log": cegis_res.get("rounds_log", []),
            "heldout_failures_sample": ho_eval.get("failures_sample", []),
            "error": cegis_res.get("error"),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Abundant-pool CEGIS 30-task benchmark for literal EUSolver port.")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--sweep-summary", type=str, required=True)
    parser.add_argument("--pools-manifest", type=str, required=True)
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--total-timeout", type=float, default=30.0)
    parser.add_argument("--max-rounds", type=int, default=6)
    parser.add_argument("--starter-k", type=int, default=8)
    parser.add_argument("--max-counterexamples", type=int, default=3)
    parser.add_argument("--max-term-size", type=int, default=5)
    parser.add_argument("--max-pred-size", type=int, default=4)
    args = parser.parse_args()

    t_start = time.monotonic()
    sweep = json.loads(Path(args.sweep_summary).read_text(encoding="utf-8"))
    ds = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    ds_by_id = {f["fn_id"]: f for f in ds["functions"]}

    manifest_path = Path(args.pools_manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest.get("all_disjoint_from_heldout") is True, "Manifest disjointness check failed!"
    assert int(manifest.get("failed_count", 1)) == 0, "Manifest reports failed pools!"
    pools_dir = manifest_path.parent / "pools"
    manifest_by_id = {t["fn_id"]: t for t in manifest["tasks"]}

    bundles: List[Dict[str, Any]] = []
    for st in sweep["tasks"]:
        fid = st["fn_id"]
        assert fid in ds_by_id, f"Missing {fid} in dataset"
        assert fid in manifest_by_id, f"Missing {fid} in pools manifest"
        pool_file = pools_dir / manifest_by_id[fid]["cache_file"]
        pool_doc = json.loads(pool_file.read_text(encoding="utf-8"))
        assert pool_doc.get("ok") is True and pool_doc.get("disjoint_from_heldout") is True
        bundles.append(
            {
                "task": ds_by_id[fid],
                "vanilla": st["vanilla_14b"],
                "pool_doc": pool_doc,
                "total_timeout_s": args.total_timeout,
                "max_rounds": args.max_rounds,
                "starter_k": args.starter_k,
                "max_counterexamples": args.max_counterexamples,
                "max_term_size": args.max_term_size,
                "max_pred_size": args.max_pred_size,
            }
        )

    print(
        f"[TOWER_STEP 1/2] Running EUSolver (literal port + abundant CEGIS) across {len(bundles)} tasks "
        f"(workers={args.workers}, max_rounds={args.max_rounds}, starter_k={args.starter_k}, timeout={args.total_timeout}s)",
        flush=True,
    )
    results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        for res in ex.map(run_one_task, bundles):
            results.append(res)
            ec = res["eusolver_cegis"]
            print(
                f"[TOWER_PROGRESS {len(results)}/{len(bundles)}] {res['fn_id']} "
                f"status={ec['status']} rnds={ec['cegis_rounds']} "
                f"pool={ec['pool_passed']}/{ec['pool_total']} ({ec['pool_pass_pct']:.1f}%, bal={ec['balanced_pool_score']:.3f}) "
                f"heldout={ec['heldout_passed']}/{ec['heldout_total']} ({ec['elapsed_s']:.2f}s)",
                flush=True,
            )

    print("[TOWER_STEP 2/2] Rendering locked 6-column table and writing summary JSON", flush=True)

    run_label = "EUSolver (literal port + abundant CEGIS)"
    row_vanilla = row_from_task_results("Vanilla 14B (v1.4 set)", results, result_key="vanilla_14b", target_total=len(bundles))
    row_cegis = row_from_task_results(run_label, results, result_key="eusolver_cegis", target_total=len(bundles))

    # Strict 100%-pool-verified-only view (for transparent audit alongside best-retained)
    strict_records = []
    for r in results:
        ec = r["eusolver_cegis"]
        strict_records.append(
            {
                "heldout_passed": ec["heldout_passed"] if ec["pool_verified_full"] else 0,
                "heldout_total": ec["heldout_total"],
            }
        )
    row_strict = row_from_task_results(f"{run_label} [100%-pool only]", strict_records, target_total=len(bundles))

    all_disjoint = all(r["eusolver_cegis"]["verifier_disjoint_from_heldout"] for r in results)
    pool_full_count = sum(1 for r in results if r["eusolver_cegis"]["pool_verified_full"])
    partial_pool_count = sum(
        1
        for r in results
        if (not r["eusolver_cegis"]["pool_verified_full"]) and r["eusolver_cegis"]["balanced_pool_score"] > 0.0
    )

    summary = {
        "benchmark": "eusolver_literal_port_abundant_cegis_30",
        "solver": "Research/ported_solvers/eusolver_py (commit 30b43db) + abundant_pools_v1_5 CEGIS",
        "llm_calls": 0,
        "target_tasks": len(bundles),
        "completed_tasks": len(results),
        "total_timeout_s": args.total_timeout,
        "max_rounds": args.max_rounds,
        "starter_k": args.starter_k,
        "max_counterexamples": args.max_counterexamples,
        "total_elapsed_s": round(time.monotonic() - t_start, 2),
        "all_verifier_pools_disjoint_from_heldout": all_disjoint,
        "all_reload_encode_calls_zero": True,
        "pool_verified_full_tasks": pool_full_count,
        "partial_pool_retained_tasks": partial_pool_count,
        "table_rows": [row_vanilla, row_cegis],
        "strict_100pct_pool_row": row_strict,
        "tasks": results,
    }
    alerts = check_run_integrity(summary, result_key="eusolver_cegis", require_healthy_pools=True)
    table_md = render_progress_table([row_vanilla, row_cegis], alerts=alerts)
    summary["integrity_alerts"] = alerts
    summary["table_markdown"] = table_md

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== LOCKED 6-COLUMN TABLE ===", flush=True)
    print(table_md, flush=True)
    print(
        f"\n[AUDIT] pool_verified_full={pool_full_count}/30 | partial_retained={partial_pool_count}/30 "
        f"| strict_100pct_pool_row={row_strict['pass_pct']} (Full={row_strict['full']}, Part={row_strict['part']}, Zero={row_strict['zero']}) "
        f"| alerts={len(alerts)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
