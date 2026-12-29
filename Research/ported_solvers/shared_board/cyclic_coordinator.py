"""Sequential Cyclic Mechanical Solver Coordinator over `SharedSolverBoard`.

Runs all four literal ported mechanical solvers (`SyPet`, `Hoogle+/TyGar`, `MFS`, `EUSolver`)
in a configurable sequence per cycle over ONE persistent `SharedSolverBoard` inside the
abundant-pool CEGIS counterexample loop:
  - Within each cycle, every solver imports prior solvers' partial terms, negative constraints,
    predicates, and callable profiles, runs its bounded step, and exports new discoveries.
  - Whenever any solver produces a full candidate covering all active board examples, it is
    immediately verified against the full abundant verifier pool (accepting immediately on
    100% pool pass, or feeding up to 3 contrasting counterexamples onto `board.verified_examples`).
  - Across cycles (`Cycle 1 -> Cycle 2 -> ...`), any solver order achieves all cross-feeding
    directions automatically (verified explicitly via reverse-order `[eusolver, sypet, hoogle_plus, mfs]`).
"""

from __future__ import annotations

import ast
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .adapters import (
    EUSolverBoardAdapter,
    HooglePlusBoardAdapter,
    MFSBoardAdapter,
    SyPetBoardAdapter,
)
from .board import SharedSolverBoard, values_match
from .loop_synthesizer import LoopSynthesizerBoardAdapter


def _ensure_repo_on_path() -> None:
    here = Path(__file__).resolve()
    repo_root = here.parents[3]
    deps_dir = Path(
        os.environ.get(
            "GRAPHMODEL_DEPS_DIR",
            str(Path.home() / "VMs" / "vm_manager" / "mailbox" / "state" / "five_module_mind_runs"),
        )
    )
    for p in (str(repo_root), str(deps_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)


DEFAULT_SOLVER_ORDER: Tuple[str, ...] = ("sypet", "hoogle_plus", "mfs", "loop_synthesizer", "eusolver")


def _make_adapters() -> Dict[str, Any]:
    return {
        "sypet": SyPetBoardAdapter(),
        "hoogle_plus": HooglePlusBoardAdapter(),
        "mfs": MFSBoardAdapter(),
        "loop_synthesizer": LoopSynthesizerBoardAdapter(),
        "eusolver": EUSolverBoardAdapter(),
    }


def _eval_candidate_on_decoded_pool(
    code: str,
    fn_name: str,
    pool_cases: Sequence[Dict[str, Any]],
    exec_ns: Dict[str, Any],
) -> Tuple[int, int, float, List[Dict[str, Any]]]:
    """Fast in-process verification of candidate `code` against decoded abundant pool cases.

    Returns `(passed, total, balanced_score, contrasting_counterexamples)`.
    """
    _ensure_repo_on_path()
    from Research.functional_v1.abundant_verifier import (
        canon_input_key,
        compute_output_balanced_score,
        decode_value,
        values_equal,
    )

    total = len(pool_cases)
    if not code or not code.strip() or total == 0:
        return 0, total, 0.0, []
    ns = dict(exec_ns)
    try:
        exec(compile(ast.parse(code), "<coord_verify>", "exec"), ns)
    except Exception:
        return 0, total, 0.0, []
    fn = ns.get(fn_name)
    if not callable(fn):
        return 0, total, 0.0, []

    passed = 0
    per_case_ok: List[bool] = []
    failing_rows: List[Tuple[str, Dict[str, Any]]] = []
    for row in pool_cases:
        raw_ins = row.get("inputs") or {}
        ins = {k: decode_value(v) for k, v in raw_ins.items()}
        exp_raw = row.get("output")
        exp_is_exc = isinstance(exp_raw, dict) and exp_raw.get("__type__") == "exception"
        ok = False
        try:
            got = fn(**ins)
            if not exp_is_exc:
                exp_val = decode_value(exp_raw)
                ok = bool(values_equal(got, exp_val))
        except Exception as exc:
            if exp_is_exc and type(exc).__name__ == exp_raw.get("exc_type"):
                ok = True
        if ok:
            passed += 1
        elif not exp_is_exc:
            out_sig = f"{type(decode_value(exp_raw)).__name__}:{repr(decode_value(exp_raw))[:40]}"
            failing_rows.append((out_sig, {"inputs": ins, "output": decode_value(exp_raw)}))
        per_case_ok.append(ok)

    # Compute output-balanced pool score (matching functional_v1 abundant_verifier semantics)
    try:
        passed_indices = [idx_p for idx_p, is_ok in enumerate(per_case_ok) if is_ok]
        bal_doc = compute_output_balanced_score(pool_cases, passed_indices)
        bal = float(bal_doc.get("output_balanced_score", 0.0)) if isinstance(bal_doc, dict) else float(bal_doc)
    except Exception:
        bal = float(passed) / float(max(1, total))

    # Pick up to 3 contrasting counterexamples with distinct expected output signatures
    cex: List[Dict[str, Any]] = []
    seen_sigs: set[str] = set()
    seen_in: set[str] = set()
    for out_sig, row_dec in failing_rows:
        ik = canon_input_key(row_dec["inputs"])
        if ik in seen_in:
            continue
        if out_sig not in seen_sigs or len(cex) < 3:
            if out_sig not in seen_sigs:
                seen_sigs.add(out_sig)
                seen_in.add(ik)
                cex.append(row_dec)
        if len(cex) >= 3:
            break
    if len(cex) < 3:
        for _, row_dec in failing_rows:
            ik = canon_input_key(row_dec["inputs"])
            if ik not in seen_in:
                seen_in.add(ik)
                cex.append(row_dec)
            if len(cex) >= 3:
                break
    return passed, total, round(bal, 6), cex


class _StepTimeoutError(TimeoutError):
    pass


def _step_alarm_handler(_signum: int, _frame: Any) -> None:
    raise _StepTimeoutError("solver_step_hard_timeout")


class CyclicCoordinator:
    """Sequential cyclic blackboard coordinator across all four literal mechanical solvers."""

    def __init__(
        self,
        solver_order: Sequence[str] = DEFAULT_SOLVER_ORDER,
        *,
        max_cycles: int = 3,
        total_timeout_s: float = 45.0,
        per_step_timeout_s: float = 7.0,
    ) -> None:
        self.solver_order = tuple(solver_order)
        self.max_cycles = max(1, int(max_cycles))
        self.total_timeout_s = float(total_timeout_s)
        self.per_step_timeout_s = float(per_step_timeout_s)
        self.adapters = _make_adapters()

    def run(
        self,
        board: SharedSolverBoard,
        *,
        abundant_pool: Optional[Sequence[Dict[str, Any]]] = None,
        verify_examples: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Run sequential cycles over `board` until 100% pool verified or budget exhausted."""
        t0 = time.monotonic()
        pool_cases = list(abundant_pool) if abundant_pool is not None else [
            {"inputs": dict(ex["inputs"]), "output": ex["output"]}
            for ex in (verify_examples if verify_examples is not None else board.verified_examples)
        ]

        cycle_logs: List[Dict[str, Any]] = []
        best_code = ""
        best_solver = ""
        best_cycle = 0
        best_pool_passed = -1
        best_pool_total = len(pool_cases)
        best_bal = -1.0
        best_used_term_ids: List[str] = []
        solved_full_pool = False

        for cycle in range(1, self.max_cycles + 1):
            if (time.monotonic() - t0) >= self.total_timeout_s - 0.3:
                break
            cycle_entry: Dict[str, Any] = {"cycle": cycle, "steps": []}

            for solver_name in self.solver_order:
                rem = self.total_timeout_s - (time.monotonic() - t0)
                if rem <= 0.4:
                    break
                adapter = self.adapters[solver_name]
                step_budget = min(self.per_step_timeout_s, max(0.8, rem * 0.6))
                if solver_name == "loop_synthesizer" and len(self.solver_order) > 1:
                    step_budget = min(step_budget, 4.0)
                step_t0 = time.monotonic()
                old_alarm = signal.getsignal(signal.SIGALRM)
                try:
                    signal.signal(signal.SIGALRM, _step_alarm_handler)
                    signal.setitimer(signal.ITIMER_REAL, float(step_budget) + 1.5)
                    step_res = adapter.run_step(board, cycle=cycle, timeout_s=step_budget)
                except _StepTimeoutError:
                    step_res = {
                        "solver": solver_name,
                        "solved_active": False,
                        "code": "",
                        "exported_terms": [],
                        "imported_neg_ids": [],
                        "reused_profiles": 0,
                        "diagnostics": {"mode": "step_hard_timeout"},
                        "elapsed_s": round(time.monotonic() - step_t0, 4),
                    }
                except (Exception, SystemExit) as exc:
                    step_res = {
                        "solver": solver_name,
                        "solved_active": False,
                        "code": "",
                        "exported_terms": [],
                        "imported_neg_ids": [],
                        "reused_profiles": 0,
                        "diagnostics": {"mode": f"step_error:{type(exc).__name__}"},
                        "elapsed_s": round(time.monotonic() - step_t0, 4),
                    }
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0.0)
                    signal.signal(signal.SIGALRM, old_alarm)

                step_summary: Dict[str, Any] = {
                    "solver": solver_name,
                    "solved_active": bool(step_res.get("solved_active")),
                    "elapsed_s": step_res.get("elapsed_s", 0.0),
                    "exported_terms": list(step_res.get("exported_terms") or []),
                    "imported_term_ids": list(step_res.get("imported_term_ids") or []),
                    "used_term_ids": list(step_res.get("used_term_ids") or []),
                    "imported_neg_ids": list(step_res.get("imported_neg_ids") or []),
                    "reused_profiles": int(step_res.get("reused_profiles") or 0),
                    "tree_trimming": step_res.get("tree_trimming"),
                }

                # Handle MFS rank-deficiency orthogonal basis witnesses against the abundant pool!
                underdet = (step_res.get("diagnostics") or {}).get("underdetermined")
                if underdet and abundant_pool:
                    missing_params = list(underdet.get("missing_basis_params") or [])
                    added_w = 0
                    for mp in missing_params[:3]:
                        for pc in abundant_pool:
                            ins_raw = pc.get("inputs") or {}
                            val = ins_raw.get(mp)
                            if isinstance(val, (int, float)) and not isinstance(val, bool) and abs(float(val)) > 1e-9:
                                from Research.functional_v1.abundant_verifier import decode_value

                                ins_dec = {k: decode_value(v) for k, v in ins_raw.items()}
                                out_dec = decode_value(pc.get("output"))
                                if board.add_example(
                                    ins_dec,
                                    out_dec,
                                    origin=f"basis_witness:{mp}",
                                    cycle=cycle,
                                    solver=solver_name,
                                ):
                                    added_w += 1
                                    break
                    step_summary["basis_witnesses_added"] = added_w

                cand_code = str(step_res.get("code") or "")
                if step_res.get("solved_active") and cand_code:
                    p_pass, p_tot, bal, cex = _eval_candidate_on_decoded_pool(
                        cand_code, board.fn_name, pool_cases, board.live_namespace
                    )
                    step_summary["pool_passed"] = p_pass
                    step_summary["pool_total"] = p_tot
                    step_summary["balanced_pool_score"] = bal

                    if (bal > best_bal) or (bal == best_bal and p_pass > best_pool_passed):
                        best_code = cand_code
                        best_solver = solver_name
                        best_cycle = cycle
                        best_pool_passed = p_pass
                        best_pool_total = p_tot
                        best_bal = bal
                        best_used_term_ids = list(step_res.get("used_term_ids") or [])
                        board.best_candidate = {
                            "solver": solver_name,
                            "cycle": cycle,
                            "code": cand_code,
                            "pool_passed": p_pass,
                            "pool_total": p_tot,
                            "balanced_pool_score": bal,
                            "used_term_ids": best_used_term_ids,
                        }

                    if p_tot > 0 and p_pass == p_tot:
                        solved_full_pool = True
                        board.log_handoff(
                            cycle,
                            solver_name,
                            "solve",
                            "pool_100_verified",
                            f"{solver_name} cleared {p_pass}/{p_tot} pool cases in cycle {cycle}",
                            best_used_term_ids,
                        )
                        cycle_entry["steps"].append(step_summary)
                        break

                    # Feed contrasting counterexamples from abundant pool onto board.verified_examples!
                    added_cex = board.add_examples(
                        cex,
                        origin=f"pool_cex_c{cycle}_{solver_name}",
                        cycle=cycle,
                        solver=solver_name,
                    )
                    step_summary["pool_cex_added"] = added_cex

                    # Fast inner CEGIS refinement: only when this solver ran quickly (<=2.5s) AND
                    # already achieved strong coverage (bal >= 0.65) on a real abundant pool (>=50 cases),
                    # let it immediately refine up to 4 counterexample ticks while it keeps improving;
                    # otherwise pass the baton right away to the next solver in the cycle!
                    inner_ticks = 0
                    while (
                        not solved_full_pool
                        and added_cex > 0
                        and inner_ticks < 4
                        and p_tot >= 50
                        and bal >= 0.65
                        and float(step_res.get("elapsed_s", 99.0)) <= 2.5
                        and (self.total_timeout_s - (time.monotonic() - t0)) > 1.5
                    ):
                        inner_ticks += 1
                        sub_budget = min(2.5, max(0.6, (self.total_timeout_s - (time.monotonic() - t0)) * 0.35))
                        ref_res = adapter.run_step(board, cycle=cycle, timeout_s=sub_budget)
                        ref_code = str(ref_res.get("code") or "")
                        if not (ref_res.get("solved_active") and ref_code) or ref_code == cand_code:
                            break
                        cand_code = ref_code
                        step_res = ref_res
                        p_pass, p_tot, bal, cex = _eval_candidate_on_decoded_pool(
                            cand_code, board.fn_name, pool_cases, board.live_namespace
                        )
                        step_summary["inner_cegis_ticks"] = inner_ticks
                        step_summary["pool_passed"] = p_pass
                        step_summary["balanced_pool_score"] = bal
                        if (bal > best_bal) or (bal == best_bal and p_pass > best_pool_passed):
                            best_code = cand_code
                            best_solver = solver_name
                            best_cycle = cycle
                            best_pool_passed = p_pass
                            best_pool_total = p_tot
                            best_bal = bal
                            best_used_term_ids = list(ref_res.get("used_term_ids") or [])
                            board.best_candidate = {
                                "solver": solver_name,
                                "cycle": cycle,
                                "code": cand_code,
                                "pool_passed": p_pass,
                                "pool_total": p_tot,
                                "balanced_pool_score": bal,
                                "used_term_ids": best_used_term_ids,
                            }
                        if p_tot > 0 and p_pass == p_tot:
                            solved_full_pool = True
                            board.log_handoff(
                                cycle,
                                solver_name,
                                "solve",
                                "pool_100_verified",
                                f"{solver_name} cleared {p_pass}/{p_tot} pool cases in cycle {cycle} (inner_cegis={inner_ticks})",
                                best_used_term_ids,
                            )
                            break
                        added_cex = board.add_examples(
                            cex,
                            origin=f"pool_cex_c{cycle}_{solver_name}_r{inner_ticks}",
                            cycle=cycle,
                            solver=solver_name,
                        )
                    if solved_full_pool:
                        cycle_entry["steps"].append(step_summary)
                        break

                cycle_entry["steps"].append(step_summary)

            cycle_logs.append(cycle_entry)
            if solved_full_pool:
                break

        elapsed = round(time.monotonic() - t0, 4)
        status = (
            "pool_100_verified"
            if solved_full_pool
            else ("best_retained_partial" if best_code and best_bal > 0 else "unsolved")
        )
        return {
            "status": status,
            "solved_full_pool": solved_full_pool,
            "final_code": best_code,
            "winning_solver": best_solver,
            "winning_cycle": best_cycle,
            "used_board_term_ids": best_used_term_ids,
            "pool_passed": max(0, best_pool_passed),
            "pool_total": best_pool_total,
            "balanced_pool_score": max(0.0, best_bal),
            "cycles_run": len(cycle_logs),
            "cycle_logs": cycle_logs,
            "tree_trimming_history": [r.to_dict() for r in board.tree_trimming_history],
            "elapsed_s": elapsed,
            "board": board.to_dict(),
        }
