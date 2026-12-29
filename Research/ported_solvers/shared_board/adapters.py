"""Thin Import/Export Board Adapters for all four literal ported mechanical solvers.

Wraps the ACTUAL literal solvers (zero clean-room substitutes):
  - SyPetBoardAdapter       -> Research/ported_solvers/sypet_py/
  - HooglePlusBoardAdapter  -> Research/ported_solvers/hoogle_plus_py/
  - MFSBoardAdapter         -> mechanical_frame_solver.py + Research/functional_v1/solver_bridge.py
  - EUSolverBoardAdapter    -> Research/ported_solvers/eusolver_py/

Every adapter performs genuine IMPORT from SharedSolverBoard before invoking its solver
and genuine EXPORT of discovered partial terms, negative constraints, predicates, and
callable profiles back onto SharedSolverBoard, logging every handoff to `handoff_ledger`.
"""

from __future__ import annotations

import ast
import inspect
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from .board import (
    SharedSolverBoard,
    extract_inline_expr_from_code,
    runtime_type_name,
    values_match,
)


def _ensure_deps_on_path() -> None:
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


def _profile_scope_callables(
    board: SharedSolverBoard,
    solver_name: str,
    cycle: int,
) -> Tuple[int, int]:
    """Profile unary callables in `board.live_namespace` once on the board, reusing cached profiles."""
    reused = 0
    newly_profiled = 0
    reused_ids: List[str] = []
    if not board.verified_examples or not board.param_names:
        return 0, 0
    _UNSAFE_PROBE_NAMES = {
        "main", "run", "exit", "quit", "abort", "system", "popen", "exec", "eval",
        "open", "close", "closerange", "read", "write", "unlink", "remove", "rmdir",
        "mkdir", "makedirs", "chmod", "chown", "kill", "fork", "input", "print",
        "serve", "install", "uninstall", "load_app", "prcal", "prmonth", "init",
        "read_mime_types", "add_type", "fdopen", "dup", "dup2", "pipe", "ftruncate",
        "NamedTemporaryFile", "TemporaryFile", "SpooledTemporaryFile", "mkstemp", "mkdtemp",
        "rmtree", "format_exc", "print_exc",
    }
    _UNSAFE_MOD_PREFIXES = (
        "os", "posix", "nt", "sys", "io", "_io", "shutil", "subprocess", "socket",
        "signal", "gc", "ctypes", "tempfile", "pathlib", "importlib", "threading",
        "multiprocessing", "webbrowser", "urllib.request", "logging", "atexit",
    )

    def _safe_profile_one(label: str, fn_obj: Any) -> None:
        nonlocal reused, newly_profiled
        if not callable(fn_obj) or inspect.ismodule(fn_obj) or inspect.isclass(fn_obj):
            return
        leaf = label.rsplit(".", 1)[-1]
        if leaf.startswith("_") or leaf == board.fn_name or leaf in _UNSAFE_PROBE_NAMES:
            return
        obj_mod = str(getattr(fn_obj, "__module__", "") or "")
        if any(obj_mod == p or obj_mod.startswith(p + ".") for p in _UNSAFE_MOD_PREFIXES):
            return
        arg_pos: Optional[List[int]] = None
        try:
            sig = inspect.signature(fn_obj)
            req = [
                p
                for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                and p.default is inspect.Parameter.empty
            ]
            if len(req) == 1:
                arg_pos = [0]
            elif 1 < len(req) == len(board.param_names) <= 3:
                arg_pos = list(range(len(req)))
            elif len(req) == 0:
                pos_all = [
                    p
                    for p in sig.parameters.values()
                    if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                ]
                if pos_all:
                    arg_pos = [0]
        except (TypeError, ValueError):
            # Some C builtins (e.g. pwd.getpwuid) may lack inspect.signature on older builds -> try unary probe safely
            if len(board.param_names) >= 1:
                arg_pos = [0]
        if not arg_pos:
            return
        try:
            _prof, was_reused = board.get_or_profile_callable(label, fn_obj, arg_pos, solver=solver_name, cycle=cycle)
        except (Exception, SystemExit):
            return
        if was_reused:
            reused += 1
            reused_ids.append(f"{label}@{tuple(arg_pos)}")
        else:
            newly_profiled += 1

    # 1. Profile direct callables in live_namespace
    for name, obj in sorted(board.live_namespace.items()):
        if name.startswith("_") or name == board.fn_name or name in _UNSAFE_PROBE_NAMES:
            continue
        if inspect.ismodule(obj):
            continue
        _safe_profile_one(name, obj)

    # 2. Profile safe callables on imported modules when referenced in tight 1-hop symbols or safe stdlib modules
    mod_probed = 0
    ctx_blob = (board.one_hop_context or "") + " " + " ".join(board.tight_one_hop_symbols.keys())
    for name, obj in sorted(board.live_namespace.items()):
        if mod_probed >= 8:
            break
        if not inspect.ismodule(obj) or name.startswith("_"):
            continue
        mod_nm = str(getattr(obj, "__name__", "") or "")
        if any(mod_nm == p or mod_nm.startswith(p + ".") for p in _UNSAFE_MOD_PREFIXES):
            continue
        for attr in sorted(dir(obj)):
            if mod_probed >= 8:
                break
            if attr.startswith("_") or attr == board.fn_name or attr in _UNSAFE_PROBE_NAMES:
                continue
            if attr not in ctx_blob:
                continue
            val = getattr(obj, attr, None)
            if callable(val) and not inspect.ismodule(val) and not inspect.isclass(val):
                _safe_profile_one(f"{name}.{attr}", val)
                mod_probed += 1
    if reused > 0:
        board.log_handoff(
            cycle,
            solver_name,
            "import",
            "callable_profile",
            f"reused {reused} cached callable profile(s) from board",
            reused_ids[:8],
        )
    return reused, newly_profiled


def _collect_excluded_callables(board: SharedSolverBoard, solver_name: str, cycle: int) -> Tuple[List[str], List[str]]:
    """Import `callable_type_error` and `dead_end_collapse` negative constraints from board."""
    negs = board.get_negative_constraints(kinds=["callable_type_error", "dead_end_collapse"], exclude_solver=solver_name)
    excluded: List[str] = []
    ids: List[str] = []
    for n in negs:
        cname = str(n.payload.get("callable") or "").strip()
        if cname and cname not in excluded:
            excluded.append(cname)
            ids.append(n.constraint_id)
    if ids:
        board.log_handoff(
            cycle,
            solver_name,
            "import",
            "negative_constraint",
            f"imported {len(ids)} negative constraint(s): excluding {excluded[:6]}",
            ids,
        )
    return excluded, ids


def _build_base_task_spec(board: SharedSolverBoard, examples: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "fn_name": board.fn_name,
        "param_names": list(board.param_names),
        "signature": board.signature,
        "one_hop_context": board.one_hop_context,
        "package": board.package,
        "rel_file": board.rel_file,
        "train_io": [{"inputs": dict(ex["inputs"]), "output": ex["output"]} for ex in examples],
        "verified_train_io": [{"inputs": dict(ex["inputs"]), "output": ex["output"]} for ex in examples],
        "exec_namespace": dict(board.live_namespace),
        "extra_namespace": dict(board.live_namespace),
    }


def _export_synthesized_code(
    board: SharedSolverBoard,
    code: str,
    solver_name: str,
    cycle: int,
    *,
    require_nonempty_cover: bool = True,
) -> Optional[str]:
    """Extract inline expr from synthesized code and export as PartialTermRecord onto board."""
    if not code or not code.strip():
        return None
    inline_expr = extract_inline_expr_from_code(code, board.param_names)
    if inline_expr:
        rec = board.export_partial_term(
            inline_expr,
            solver_name,
            cycle,
            full_code=code,
            require_nonempty_cover=require_nonempty_cover,
        )
        return rec.term_id if rec else None
    return None


# ---------------------------------------------------------------------------
# 1. SyPet Board Adapter (wraps literal Research/ported_solvers/sypet_py/)
# ---------------------------------------------------------------------------


class SyPetBoardAdapter:
    name = "sypet"

    def run_step(
        self,
        board: SharedSolverBoard,
        cycle: int,
        timeout_s: float = 8.0,
    ) -> Dict[str, Any]:
        _ensure_deps_on_path()
        from Research.ported_solvers.sypet_py.python_solver_api import solve_python_task as sypet_solve

        t0 = time.monotonic()
        reused_profs, _ = _profile_scope_callables(board, self.name, cycle)
        excluded, imported_neg_ids = _collect_excluded_callables(board, self.name, cycle)

        # Also import type_refinement_split rules from Hoogle+/TyGar if present
        type_splits = board.get_negative_constraints(kinds=["type_refinement_split"], exclude_solver=self.name)
        if type_splits:
            board.log_handoff(
                cycle,
                self.name,
                "import",
                "type_refinement_split",
                f"imported {len(type_splits)} type split(s) from board",
                [ts.constraint_id for ts in type_splits],
            )

        # 1. Skip redundant full straight-line search if board already proved `unsat_no_straight_line`
        #    for this solver at the current example count!
        already_unsat_full = any(
            nc.kind == "unsat_no_straight_line"
            and nc.source_solver == self.name
            and int(nc.payload.get("num_examples", -1)) == len(board.verified_examples)
            for nc in board.negative_constraints.values()
        )
        exported_terms: List[str] = []
        full_code = ""
        res: Dict[str, Any] = {"diagnostics": {}}
        total_transitions = 0
        total_sketches = 0
        total_completed = 0
        total_dedup = 0
        total_distinct_obs = 0
        skipped_full = 0

        if not already_unsat_full:
            full_budget = max(1.5, timeout_s * 0.45)
            spec_full = _build_base_task_spec(board, board.verified_examples)
            res = sypet_solve(
                spec_full,
                timeout_s=full_budget,
                max_timeline=5,
                round_robin=True,
                extra_modules=board.extra_modules,
                extra_classes=board.extra_classes,
                excluded_callables=excluded,
            )
            diag_full = dict(res.get("diagnostics") or {})
            total_transitions += int(diag_full.get("petri_transitions", 0))
            total_sketches += int(diag_full.get("num_sketches", 0))
            total_completed += int(diag_full.get("num_completed_programs", 0))
            total_dedup += int(diag_full.get("dedup_skipped", 0))
            total_distinct_obs += int(diag_full.get("distinct_obs_sigs", 0))
            if res.get("status") == "SOLVED" and res.get("code"):
                full_code = str(res["code"])
                tid = _export_synthesized_code(board, full_code, self.name, cycle)
                if tid:
                    exported_terms.append(tid)
                pruned_by_board = len(excluded)
                pruned_during = total_dedup + max(0, total_completed - 1) + max(0, total_transitions - max(1, total_sketches))
                init_cands = max(total_transitions + total_completed + total_dedup + pruned_by_board, pruned_by_board + pruned_during + 1)
                trim_rec = board.record_tree_trimming(
                    self.name,
                    cycle,
                    initial_candidates=init_cands,
                    pruned_by_board=pruned_by_board,
                    pruned_during_search=pruned_during,
                    surviving_frontier=1,
                    notes="solved_full",
                )
                return {
                    "solver": self.name,
                    "solved_active": True,
                    "code": full_code,
                    "exported_terms": exported_terms,
                    "imported_neg_ids": imported_neg_ids,
                    "reused_profiles": reused_profs,
                    "tree_trimming": trim_rec.to_dict(),
                    "diagnostics": res.get("diagnostics", {}),
                    "elapsed_s": round(time.monotonic() - t0, 4),
                }
        else:
            prev_sypet = next((r for r in reversed(board.tree_trimming_history) if r.solver == self.name), None)
            skipped_full = max(1, prev_sypet.surviving_frontier if prev_sypet else 1)
            board.log_handoff(
                cycle,
                self.name,
                "import",
                "negative_constraint:unsat_no_straight_line",
                f"skipped redundant full straight-line search ({len(board.verified_examples)} examples); focusing on uncovered branch partitions",
                [nc.constraint_id for nc in board.negative_constraints.values() if nc.kind == "unsat_no_straight_line" and nc.source_solver == self.name][:2],
            )

        # 2. Full task unsolved (likely needs branching!) -> run SyPet ONLY on uncovered branch partitions
        #    so SyPet exports multi-step API chain PartialTermRecords for EUSolver!
        partitions = board.compute_branch_partitions(max_partitions=4)
        # Filter out partitions whose examples are ALREADY 100%-covered by an existing board PartialTerm!
        uncovered_parts: List[Tuple[str, List[Dict[str, Any]]]] = []
        skipped_covered_parts = 0
        for label, sub_rows in partitions:
            sub_mask = 0
            for idx_e, ex in enumerate(board.verified_examples):
                if any(ex["inputs"] == sr["inputs"] for sr in sub_rows):
                    sub_mask |= 1 << idx_e
            if sub_mask == 0:
                continue
            already_covered = any((pt.solved_mask & sub_mask) == sub_mask for pt in board.partial_terms.values())
            if not already_covered:
                uncovered_parts.append((label, sub_rows))
            else:
                skipped_covered_parts += 1

        rem = max(0.0, timeout_s - (time.monotonic() - t0))
        if uncovered_parts and rem >= 0.8:
            per_part = max(1.0, rem / max(1, len(uncovered_parts)))
            for label, sub_rows in uncovered_parts:
                if (time.monotonic() - t0) >= timeout_s - 0.2:
                    break
                if len(sub_rows) < 1:
                    continue
                sub_spec = _build_base_task_spec(board, sub_rows)
                sub_res = sypet_solve(
                    sub_spec,
                    timeout_s=min(per_part, max(0.6, timeout_s - (time.monotonic() - t0))),
                    max_timeline=4,
                    round_robin=True,
                    extra_modules=board.extra_modules,
                    extra_classes=board.extra_classes,
                    excluded_callables=excluded,
                )
                sub_diag = dict(sub_res.get("diagnostics") or {})
                total_transitions += int(sub_diag.get("petri_transitions", 0))
                total_sketches += int(sub_diag.get("num_sketches", 0))
                total_completed += int(sub_diag.get("num_completed_programs", 0))
                total_dedup += int(sub_diag.get("dedup_skipped", 0))
                total_distinct_obs += int(sub_diag.get("distinct_obs_sigs", 0))
                if sub_res.get("status") == "SOLVED" and sub_res.get("code"):
                    tid = _export_synthesized_code(board, str(sub_res["code"]), self.name, cycle)
                    if tid:
                        exported_terms.append(tid)
                    if not label.startswith("pred:") and not label.startswith("type("):
                        board.export_predicate(label, self.name, cycle)

        if not already_unsat_full and not full_code:
            board.export_negative_constraint(
                "unsat_no_straight_line",
                self.name,
                cycle,
                f"SyPet found no straight-line API chain covering all {len(board.verified_examples)} examples",
                {"solver": self.name, "num_examples": len(board.verified_examples)},
            )

        pruned_by_board = len(excluded) + skipped_covered_parts + skipped_full
        pruned_during = total_dedup + max(0, total_completed - total_distinct_obs) + max(0, total_transitions - total_sketches)
        surviving = total_distinct_obs if total_distinct_obs > 0 else len(uncovered_parts)
        init_cands = max(total_transitions + total_completed + total_dedup + pruned_by_board, pruned_by_board + pruned_during + surviving)
        trim_rec = board.record_tree_trimming(
            self.name,
            cycle,
            initial_candidates=init_cands,
            pruned_by_board=pruned_by_board,
            pruned_during_search=pruned_during,
            surviving_frontier=surviving,
            notes="unsolved_or_partial_partitions",
        )

        return {
            "solver": self.name,
            "solved_active": False,
            "code": "",
            "exported_terms": exported_terms,
            "imported_neg_ids": imported_neg_ids,
            "reused_profiles": reused_profs,
            "tree_trimming": trim_rec.to_dict(),
            "diagnostics": res.get("diagnostics", {}),
            "elapsed_s": round(time.monotonic() - t0, 4),
        }


# ---------------------------------------------------------------------------
# 2. Hoogle+ / TyGar Board Adapter (wraps literal Research/ported_solvers/hoogle_plus_py/)
# ---------------------------------------------------------------------------


class HooglePlusBoardAdapter:
    name = "hoogle_plus"

    def run_step(
        self,
        board: SharedSolverBoard,
        cycle: int,
        timeout_s: float = 7.0,
    ) -> Dict[str, Any]:
        _ensure_deps_on_path()
        from Research.ported_solvers.hoogle_plus_py.python_adapter.standalone import solve_python_task as hoogle_solve

        t0 = time.monotonic()
        reused_profs, _ = _profile_scope_callables(board, self.name, cycle)
        excluded, imported_neg_ids = _collect_excluded_callables(board, self.name, cycle)

        # Build extra_callables from live_namespace (for controlled/custom callables not in one_hop_context)
        extra_callables: List[Tuple[str, Any, str]] = []
        for nm, obj in sorted(board.live_namespace.items()):
            if nm.startswith("_") or nm == board.fn_name or nm in excluded:
                continue
            if callable(obj) and not inspect.ismodule(obj) and not inspect.isclass(obj):
                extra_callables.append((nm, obj, nm))

        full_budget = max(1.5, timeout_s * 0.55)
        spec_full = _build_base_task_spec(board, board.verified_examples)
        spec_full["excluded_callables"] = excluded
        if extra_callables:
            spec_full["extra_callables"] = extra_callables

        res = hoogle_solve(spec_full, timeout_s=full_budget)
        diag = dict(res.get("diagnostics") or {})
        exported_terms: List[str] = []
        total_env_syms = int(diag.get("env_symbols_count", 0))
        total_reflected = int(diag.get("reflected_callables_count", 0))
        total_raw_checked = int(diag.get("raw_candidates_checked", 0))
        total_crashed = len(diag.get("crashed_callables") or {})

        # Export any AlwaysFail crashing callables & TyGar type refinement splits observed during FilterTest!
        crashed = diag.get("crashed_callables") or {}
        for callee, errs in sorted(crashed.items()):
            board.export_negative_constraint(
                "callable_type_error",
                self.name,
                cycle,
                f"Hoogle+ FilterTest caught {callee} crashing with {errs} on all active examples",
                {"callable": callee, "errors": errs},
            )
            if "TypeError" in errs or "AttributeError" in errs:
                board.export_negative_constraint(
                    "type_refinement_split",
                    self.name,
                    cycle,
                    f"TyGar split required: {callee} rejected coarse input type ({errs})",
                    {"callable": callee, "errors": errs, "param_types": diag.get("param_types", [])},
                )

        # Export any partial FilterTest candidates discovered during search
        for pc in (diag.get("partial_candidates") or [])[:4]:
            tid = _export_synthesized_code(board, str(pc.get("code") or ""), self.name, cycle)
            if tid:
                exported_terms.append(tid)

        if res.get("status") == "solved" and res.get("code"):
            code = str(res["code"])
            tid = _export_synthesized_code(board, code, self.name, cycle)
            if tid:
                exported_terms.append(tid)
            pruned_by_board = len(excluded)
            pruned_during = total_crashed + max(0, total_raw_checked - 1)
            init_cands = max(total_env_syms + total_reflected + total_raw_checked + pruned_by_board, pruned_by_board + pruned_during + 1)
            trim_rec = board.record_tree_trimming(
                self.name,
                cycle,
                initial_candidates=init_cands,
                pruned_by_board=pruned_by_board,
                pruned_during_search=pruned_during,
                surviving_frontier=1,
                notes="solved_full",
            )
            return {
                "solver": self.name,
                "solved_active": True,
                "code": code,
                "exported_terms": exported_terms,
                "imported_neg_ids": imported_neg_ids,
                "reused_profiles": reused_profs,
                "tree_trimming": trim_rec.to_dict(),
                "diagnostics": diag,
                "elapsed_s": round(time.monotonic() - t0, 4),
            }

        # Branch partition sub-solves for partial API chains (skipping already-covered partitions)
        partitions = board.compute_branch_partitions(max_partitions=3)
        uncovered_parts: List[Tuple[str, List[Dict[str, Any]]]] = []
        skipped_covered_parts = 0
        for label, sub_rows in partitions:
            sub_mask = 0
            for idx_e, ex in enumerate(board.verified_examples):
                if any(ex["inputs"] == sr["inputs"] for sr in sub_rows):
                    sub_mask |= 1 << idx_e
            if sub_mask == 0:
                continue
            already_covered = any((pt.solved_mask & sub_mask) == sub_mask for pt in board.partial_terms.values())
            if not already_covered:
                uncovered_parts.append((label, sub_rows))
            else:
                skipped_covered_parts += 1

        rem = max(0.0, timeout_s - (time.monotonic() - t0))
        if uncovered_parts and rem >= 0.8:
            per_part = max(0.5, rem / max(1, len(uncovered_parts)))
            for _label, sub_rows in uncovered_parts:
                if (time.monotonic() - t0) >= timeout_s - 0.2:
                    break
                sub_spec = _build_base_task_spec(board, sub_rows)
                sub_spec["excluded_callables"] = excluded
                if extra_callables:
                    sub_spec["extra_callables"] = extra_callables
                sub_res = hoogle_solve(sub_spec, timeout_s=min(per_part, max(0.4, timeout_s - (time.monotonic() - t0))))
                sub_diag = dict(sub_res.get("diagnostics") or {})
                total_env_syms += int(sub_diag.get("env_symbols_count", 0))
                total_reflected += int(sub_diag.get("reflected_callables_count", 0))
                total_raw_checked += int(sub_diag.get("raw_candidates_checked", 0))
                total_crashed += len(sub_diag.get("crashed_callables") or {})
                if sub_res.get("status") == "solved" and sub_res.get("code"):
                    tid = _export_synthesized_code(board, str(sub_res["code"]), self.name, cycle)
                    if tid:
                        exported_terms.append(tid)

        pruned_by_board = len(excluded) + skipped_covered_parts
        surviving = len(exported_terms) if exported_terms else len(uncovered_parts)
        pruned_during = total_crashed + max(0, total_raw_checked - surviving)
        init_cands = max(total_env_syms + total_reflected + total_raw_checked + pruned_by_board, pruned_by_board + pruned_during + surviving)
        trim_rec = board.record_tree_trimming(
            self.name,
            cycle,
            initial_candidates=init_cands,
            pruned_by_board=pruned_by_board,
            pruned_during_search=pruned_during,
            surviving_frontier=surviving,
            notes="unsolved_or_partial_partitions",
        )

        return {
            "solver": self.name,
            "solved_active": False,
            "code": "",
            "exported_terms": exported_terms,
            "imported_neg_ids": imported_neg_ids,
            "reused_profiles": reused_profs,
            "tree_trimming": trim_rec.to_dict(),
            "diagnostics": diag,
            "elapsed_s": round(time.monotonic() - t0, 4),
        }


# ---------------------------------------------------------------------------
# 3. Mechanical Frame Solver Adapter (wraps literal mechanical_frame_solver.py + solver_bridge.py)
# ---------------------------------------------------------------------------


def _is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _is_finite_num_out(v: Any) -> bool:
    if _is_finite_num(v):
        return True
    if isinstance(v, (tuple, list)) and len(v) > 0:
        return all(_is_finite_num(x) for x in v)
    return False


class MFSBoardAdapter:
    name = "mfs"

    def _try_linear_subset(
        self,
        board: SharedSolverBoard,
        rows: Sequence[Dict[str, Any]],
    ) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        """Run literal `mfs.solve_linear_real_blueprint` on finite numeric rows of `rows`."""
        import mechanical_frame_solver as mfs

        # Filter to rows with finite numeric outputs FIRST so NaN/Inf edge cases in
        # cross-type abundant pools do not zero out `num_params`!
        fin_out_rows = [r for r in rows if _is_finite_num_out(r["output"])]
        if len(fin_out_rows) < 2:
            return None, None
        # Keep rows whose non-bool numeric inputs are all finite, and identify parameters
        # that are genuinely numeric in the majority of finite-output rows (so a single
        # cross-type `bool` mutation in an abundant pool doesn't disqualify a float param!).
        cand_num_params = [
            p
            for p in board.param_names
            if sum(1 for r in fin_out_rows if _is_finite_num(r["inputs"].get(p))) >= max(2, len(fin_out_rows) // 2)
        ]
        if not cand_num_params:
            return None, None
        fin_rows = [
            r
            for r in fin_out_rows
            if all(_is_finite_num(r["inputs"].get(p)) for p in cand_num_params)
            and not any(isinstance(v, float) and not math.isfinite(v) for v in (r.get("inputs") or {}).values())
        ]
        if len(fin_rows) < 2:
            return None, None
        num_params = cand_num_params
        ptypes = [
            (p, "float" if any(isinstance(r["inputs"].get(p), float) for r in fin_rows) else "int")
            for p in num_params
        ]
        worked = [
            mfs.WorkedTrace(f"m{i}", {p: r["inputs"][p] for p in num_params}, r["output"])
            for i, r in enumerate(fin_rows)
        ]
        res = mfs.solve_linear_real_blueprint(board.fn_name, ptypes, worked)
        if res.status == "UNIQUE" and res.survivors:
            expr = res.survivors[0].ast_expr
            return expr, {**dict(res.stats or {}), "finite_rows_matched": len(fin_rows)}
        if res.status == "AMBIGUOUS" and (res.stats or {}).get("linear_real_underdetermined"):
            return None, {
                "underdetermined": True,
                "missing_basis_params": res.stats.get("missing_basis_params", []),
                "orthogonal_witnesses": res.stats.get("orthogonal_witnesses", []),
            }
        return None, None

    def run_step(
        self,
        board: SharedSolverBoard,
        cycle: int,
        timeout_s: float = 8.0,
    ) -> Dict[str, Any]:
        _ensure_deps_on_path()
        import mechanical_frame_solver as mfs
        from Research.functional_v1.solver_bridge import SolverCoNodeBridge

        t0 = time.monotonic()
        reused_profs, _ = _profile_scope_callables(board, self.name, cycle)
        excluded, imported_neg_ids = _collect_excluded_callables(board, self.name, cycle)

        exported_terms: List[str] = []
        underdetermined_info: Optional[Dict[str, Any]] = None
        fin_all = [r for r in board.verified_examples if _is_finite_num_out(r["output"])]
        already_unsat_linear = any(
            nc.kind == "unsat_no_straight_line"
            and nc.source_solver == self.name
            and int(nc.payload.get("numeric_examples", -1)) == len(fin_all)
            for nc in board.negative_constraints.values()
        )
        linear_probes = 0
        failed_linear_probes = 0
        skipped_linear_global = 0
        skipped_covered_parts = 0

        # Stage A: Global Linear-Real solve across finite numeric examples
        expr_global: Optional[str] = None
        lin_meta: Optional[Dict[str, Any]] = None
        if not already_unsat_linear:
            linear_probes += 1
            expr_global, lin_meta = self._try_linear_subset(board, board.verified_examples)
        else:
            skipped_linear_global = 1
            board.log_handoff(
                cycle,
                self.name,
                "import",
                "negative_constraint:unsat_no_straight_line",
                f"skipped redundant global linear-real hyperplane check ({len(fin_all)} numeric examples)",
                [nc.constraint_id for nc in board.negative_constraints.values() if nc.kind == "unsat_no_straight_line" and nc.source_solver == self.name][:2],
            )

        if expr_global:
            full_code = f"{board.signature}\n    return {expr_global}"
            tid = board.export_partial_term(expr_global, self.name, cycle, full_code=full_code)
            fin_matched = int((lin_meta or {}).get("finite_rows_matched", 0))
            if tid:
                exported_terms.append(tid.term_id)
                if tid.solved_count == len(board.verified_examples) or (
                    fin_matched >= 2 and tid.solved_count >= fin_matched
                ):
                    trim_rec = board.record_tree_trimming(
                        self.name,
                        cycle,
                        initial_candidates=max(1, len(excluded) + linear_probes),
                        pruned_by_board=len(excluded),
                        pruned_during_search=0,
                        surviving_frontier=1,
                        notes="solved_linear_real_global",
                    )
                    return {
                        "solver": self.name,
                        "solved_active": True,
                        "code": full_code,
                        "exported_terms": exported_terms,
                        "imported_neg_ids": imported_neg_ids,
                        "reused_profiles": reused_profs,
                        "tree_trimming": trim_rec.to_dict(),
                        "diagnostics": {"mode": "linear_real_global", **(lin_meta or {})},
                        "elapsed_s": round(time.monotonic() - t0, 4),
                    }
        elif lin_meta and lin_meta.get("underdetermined"):
            underdetermined_info = lin_meta
        else:
            # Global linear failed -> export semantic UNSAT note and probe uncovered branch partitions
            if not already_unsat_linear:
                failed_linear_probes += 1
                if len(fin_all) >= 3:
                    board.export_negative_constraint(
                        "unsat_no_straight_line",
                        self.name,
                        cycle,
                        f"No single linear-real hyperplane fits all {len(fin_all)} numeric examples (branch split required)",
                        {"solver": self.name, "numeric_examples": len(fin_all)},
                    )
            if len(fin_all) >= 3:
                for _label, sub_rows in board.compute_branch_partitions(max_partitions=6):
                    sub_mask = 0
                    for idx_e, ex in enumerate(board.verified_examples):
                        if any(ex["inputs"] == sr["inputs"] for sr in sub_rows):
                            sub_mask |= 1 << idx_e
                    if sub_mask and any((pt.solved_mask & sub_mask) == sub_mask for pt in board.partial_terms.values()):
                        skipped_covered_parts += 1
                        continue
                    linear_probes += 1
                    sub_expr, _ = self._try_linear_subset(board, sub_rows)
                    if sub_expr:
                        rec = board.export_partial_term(
                            sub_expr,
                            self.name,
                            cycle,
                            full_code=f"{board.signature}\n    return {sub_expr}",
                        )
                        if rec:
                            exported_terms.append(rec.term_id)
                    else:
                        failed_linear_probes += 1

        # Stage B: Observational-MITM / Structured Rung-0 via SolverCoNodeBridge
        # Skip Stage B if Stage A already exported solved branch linear formulas covering the branches!
        rem = max(0.0, timeout_s - (time.monotonic() - t0))
        mitm_stats: Dict[str, Any] = {}
        ops_avail = len(board.tight_one_hop_symbols) + linear_probes
        if (not exported_terms) and rem >= 1.0:
            try:
                import z3  # type: ignore

                z3.set_param("timeout", min(2500, max(600, int(rem * 250))))
                z3.set_param("memory_max_size", 512)
            except Exception:
                pass
            with tempfile.TemporaryDirectory(prefix="mfs_board_") as td:
                bridge = SolverCoNodeBridge(Path(td) / "solver_cache.json")
                full_lib = bridge._general_op_library()
                extra_ops = [
                    full_lib[nm]
                    for nm in ("abs_val", "neg", "mul", "floordiv", "mod", "min2", "max2", "bit_or", "bit_and", "bit_xor", "if_else_int", "if_else_str")
                    if nm in full_lib and nm not in excluded
                ]
                ops_avail = len(extra_ops) + len(board.tight_one_hop_symbols) + linear_probes
                clean_rows = [
                    {"inputs": dict(r["inputs"]), "output": r["output"]}
                    for r in board.verified_examples
                    if not any(isinstance(v, float) and not math.isfinite(v) for v in r["inputs"].values())
                    and not (isinstance(r["output"], float) and not math.isfinite(r["output"]))
                ]
                if clean_rows:
                    try:
                        res_u = bridge._solve_structured_rung0_local(
                            fn_name=board.fn_name,
                            param_names=board.param_names,
                            train_io=clean_rows,
                            one_hop_context=board.one_hop_context,
                            extra_ops=extra_ops,
                            max_ops=3 if len(board.param_names) >= 3 else 4,
                            tight_one_hop_symbols=board.tight_one_hop_symbols,
                            prefer_z3=False,
                            enable_pruning_and_priority=True,
                        )
                        mitm_stats = dict(res_u.get("stats") or {})
                        if res_u.get("ok") and res_u.get("composed_code"):
                            code_u = str(res_u["composed_code"])
                            tid_u = _export_synthesized_code(board, code_u, self.name, cycle)
                            if tid_u:
                                exported_terms.append(tid_u)
                            eq_pruned = int(mitm_stats.get("eq_classes_pruned", 0))
                            dead_pruned = int(mitm_stats.get("dead_ends_pruned", 0))
                            cands_tested = int(mitm_stats.get("callables_probed", mitm_stats.get("candidates_tested", 0)))
                            pruned_by_board = len(excluded) + skipped_linear_global + skipped_covered_parts
                            pruned_during = eq_pruned + dead_pruned + failed_linear_probes + max(0, cands_tested - 1)
                            init_cands = max(ops_avail + cands_tested + eq_pruned + dead_pruned + pruned_by_board, pruned_by_board + pruned_during + 1)
                            trim_rec = board.record_tree_trimming(
                                self.name,
                                cycle,
                                initial_candidates=init_cands,
                                pruned_by_board=pruned_by_board,
                                pruned_during_search=pruned_during,
                                surviving_frontier=1,
                                notes=f"solved_{res_u.get('mode', 'mitm')}",
                            )
                            return {
                                "solver": self.name,
                                "solved_active": True,
                                "code": code_u,
                                "exported_terms": exported_terms,
                                "imported_neg_ids": imported_neg_ids,
                                "reused_profiles": reused_profs,
                                "tree_trimming": trim_rec.to_dict(),
                                "diagnostics": {"mode": res_u.get("mode", "mitm"), **mitm_stats},
                                "elapsed_s": round(time.monotonic() - t0, 4),
                            }
                    except Exception:
                        pass

        eq_pruned = int(mitm_stats.get("eq_classes_pruned", 0))
        dead_pruned = int(mitm_stats.get("dead_ends_pruned", 0))
        cands_tested = int(mitm_stats.get("callables_probed", mitm_stats.get("candidates_tested", 0)))
        pruned_by_board = len(excluded) + skipped_linear_global + skipped_covered_parts
        pruned_during = eq_pruned + dead_pruned + failed_linear_probes
        surviving = len(exported_terms) if exported_terms else max(0, cands_tested - dead_pruned)
        init_cands = max(ops_avail + cands_tested + eq_pruned + dead_pruned + pruned_by_board, pruned_by_board + pruned_during + surviving)
        trim_rec = board.record_tree_trimming(
            self.name,
            cycle,
            initial_candidates=init_cands,
            pruned_by_board=pruned_by_board,
            pruned_during_search=pruned_during,
            surviving_frontier=surviving,
            notes="partial_or_unsat",
        )

        return {
            "solver": self.name,
            "solved_active": False,
            "code": "",
            "exported_terms": exported_terms,
            "imported_neg_ids": imported_neg_ids,
            "reused_profiles": reused_profs,
            "tree_trimming": trim_rec.to_dict(),
            "diagnostics": {
                "mode": "partial_or_unsat",
                "underdetermined": underdetermined_info,
                **mitm_stats,
            },
            "elapsed_s": round(time.monotonic() - t0, 4),
        }


# ---------------------------------------------------------------------------
# 4. EUSolver Board Adapter (wraps literal Research/ported_solvers/eusolver_py/)
# ---------------------------------------------------------------------------


class EUSolverBoardAdapter:
    name = "eusolver"

    def _discover_and_export_predicates(self, board: SharedSolverBoard, cycle: int) -> List[str]:
        """Export simple splitting boolean predicates discovered over verified_examples onto board."""
        exported: List[str] = []
        n = len(board.verified_examples)
        if n < 2:
            return exported
        for p in board.param_names:
            vals = [ex["inputs"].get(p) for ex in board.verified_examples]
            # Bool param
            if all(type(v) is bool for v in vals):
                rec = board.export_predicate(p, self.name, cycle)
                if rec:
                    exported.append(rec.pred_id)
            # Numeric sign / zero predicates
            if all(_is_finite_num(v) for v in vals):
                for expr in (f"{p} < 0", f"{p} == 0", f"{p} > 0"):
                    rec = board.export_predicate(expr, self.name, cycle)
                    if rec:
                        exported.append(rec.pred_id)
            # Type check predicates (polymorphic inputs)
            types_seen = {runtime_type_name(v) for v in vals}
            if len(types_seen) > 1:
                for tn in sorted(types_seen):
                    if tn == "NoneType":
                        expr = f"{p} is None"
                    elif tn in ("bool", "int", "float", "str", "bytes", "list", "tuple", "dict", "set"):
                        expr = f"isinstance({p}, {tn})"
                    else:
                        continue
                    rec = board.export_predicate(expr, self.name, cycle)
                    if rec:
                        exported.append(rec.pred_id)
            # String prefix predicates
            if all(isinstance(v, str) for v in vals):
                seen_p: Set[str] = set()
                for v in vals:
                    for sep in (":", "/", "_", "-"):
                        if sep in v:
                            pref = v.split(sep, 1)[0] + sep
                            if 1 <= len(pref) <= 10 and pref not in seen_p:
                                seen_p.add(pref)
                                rec = board.export_predicate(f"{p}.startswith({pref!r})", self.name, cycle)
                                if rec:
                                    exported.append(rec.pred_id)
        return exported

    def run_step(
        self,
        board: SharedSolverBoard,
        cycle: int,
        timeout_s: float = 8.0,
    ) -> Dict[str, Any]:
        _ensure_deps_on_path()
        from Research.ported_solvers.eusolver_py.python_target_adapter import (
            parse_type_tag,
            solve_python_task as eusolver_solve,
        )

        t0 = time.monotonic()
        reused_profs, _ = _profile_scope_callables(board, self.name, cycle)
        excluded, imported_neg_ids = _collect_excluded_callables(board, self.name, cycle)

        # IMPORT ALL PARTIAL TERMS FROM BOARD AS FIRST-CLASS ATOMIC LEAF TERMS IN EUSOLVER!
        extra_leaf_terms: List[Tuple[str, Callable[..., Any], str, Any]] = []
        imported_term_ids: List[str] = []
        for term in board.partial_terms.values():
            try:
                compiled = compile(term.expr_python, f"<board_{term.term_id}>", "eval")
            except SyntaxError:
                continue
            pnames = list(board.param_names)
            base_ns = dict(board.live_namespace)

            def _make_fn(_co: Any = compiled, _pns: List[str] = pnames, _ns: Dict[str, Any] = base_ns) -> Callable[..., Any]:
                def _eval(*args: Any) -> Any:
                    env = dict(_ns)
                    for pn, av in zip(_pns, args):
                        env[pn] = av
                    return eval(_co, env)

                return _eval

            eus_ret = parse_type_tag(term.ret_type if term.ret_type != "NoneType" else "none")
            extra_leaf_terms.append((term.term_id, _make_fn(), term.expr_python, eus_ret))
            imported_term_ids.append(term.term_id)

        if imported_term_ids:
            board.log_handoff(
                cycle,
                self.name,
                "import",
                "partial_term",
                f"injected {len(imported_term_ids)} board partial term(s) into EUSolver grammar",
                imported_term_ids,
            )

        # Also inject any board predicates as size-1 boolean leaves
        extra_predicates: List[Tuple[str, Callable[..., Any], str]] = []
        imported_pred_ids: List[str] = []
        # Discover & export structural predicates BEFORE running EUSolver so both this run & next cycle benefit
        exported_preds = self._discover_and_export_predicates(board, cycle)
        for pred in board.predicates.values():
            try:
                p_co = compile(pred.expr_python, f"<board_{pred.pred_id}>", "eval")
            except SyntaxError:
                continue
            pnames = list(board.param_names)
            base_ns = dict(board.live_namespace)

            def _make_pfn(_co: Any = p_co, _pns: List[str] = pnames, _ns: Dict[str, Any] = base_ns) -> Callable[..., Any]:
                def _eval(*args: Any) -> bool:
                    env = dict(_ns)
                    for pn, av in zip(_pns, args):
                        env[pn] = av
                    return bool(eval(_co, env))

                return _eval

            extra_predicates.append((pred.pred_id, _make_pfn(), pred.expr_python))
            imported_pred_ids.append(pred.pred_id)

        if imported_pred_ids:
            board.log_handoff(
                cycle,
                self.name,
                "import",
                "predicate",
                f"injected {len(imported_pred_ids)} board predicate(s) into EUSolver StartBool",
                imported_pred_ids,
            )

        spec = _build_base_task_spec(board, board.verified_examples)
        # For real OSS package tasks, let EUSolver use its own scoped reflection over
        # `one_hop_context` + `package` + imported `extra_leaf_terms` rather than turning
        # every raw symbol in `mod.__dict__` into a grammar production (which blows up size).
        if board.package and len(board.live_namespace) > 25:
            spec["extra_namespace"] = {}
        spec["excluded_callables"] = excluded
        spec["extra_leaf_terms"] = extra_leaf_terms
        spec["extra_predicates"] = extra_predicates
        min_atomic_size = len(board.param_names) + 1
        spec["max_term_size"] = max(4, min_atomic_size) if extra_leaf_terms else max(5, min_atomic_size)
        spec["max_pred_size"] = max(5, min_atomic_size + 1)

        # Fast-path inside literal upstream EUSolver: if imported board partial terms ALREADY
        # cover 100% of active examples in union, run literal EUSolver DT unification directly
        # over the imported board terms + predicates first (milliseconds, zero bloat)!
        full_mask = (1 << len(board.verified_examples)) - 1
        union_mask = 0
        for term in board.partial_terms.values():
            union_mask |= int(term.solved_mask)
        res = None
        fast_path_used = False
        if extra_leaf_terms and full_mask > 0 and (union_mask & full_mask) == full_mask:
            fast_spec = dict(spec)
            fast_spec["callable_specs"] = []
            fast_spec["constants"] = []
            fast_spec["max_term_size"] = min_atomic_size
            fast_spec["max_pred_size"] = max(min_atomic_size + 1, 5)
            res_fast = eusolver_solve(fast_spec, timeout_s=min(2.5, timeout_s * 0.4))
            if res_fast.get("status") == "SOLVED" and res_fast.get("code"):
                res = res_fast
                fast_path_used = True

        if res is None:
            rem_eu = max(0.5, timeout_s - (time.monotonic() - t0))
            res = eusolver_solve(spec, timeout_s=rem_eu)
        code = str(res.get("code") or "")
        solved_active = res.get("status") == "SOLVED" and bool(code)

        used_term_ids: List[str] = []
        if solved_active:
            for term in board.partial_terms.values():
                if term.expr_python in code:
                    used_term_ids.append(term.term_id)
            if used_term_ids:
                board.log_handoff(
                    cycle,
                    self.name,
                    "solve",
                    "cross_solver_unification",
                    f"EUSolver unified {len(used_term_ids)} imported board term(s) into final solution",
                    used_term_ids,
                )

        diag_eu = dict(res.get("diagnostics") or {})
        callable_cnt = int(diag_eu.get("callable_count", 0))
        constant_cnt = int(diag_eu.get("constant_count", 0))
        distinct_terms = int(diag_eu.get("num_distinct_terms", 0))
        distinct_preds = int(diag_eu.get("num_distinct_preds", 0))
        pruned_by_board = len(excluded) + (max(1, len(board.live_namespace)) if fast_path_used else 0)
        surviving = 1 if solved_active else max(0, distinct_terms + distinct_preds)
        pruned_during = max(0, callable_cnt + constant_cnt - distinct_terms) + (
            max(0, distinct_terms - 1) if solved_active else 0
        )
        init_cands = max(
            callable_cnt + constant_cnt + distinct_terms + distinct_preds + pruned_by_board,
            pruned_by_board + pruned_during + surviving,
        )
        trim_rec = board.record_tree_trimming(
            self.name,
            cycle,
            initial_candidates=init_cands,
            pruned_by_board=pruned_by_board,
            pruned_during_search=pruned_during,
            surviving_frontier=surviving,
            notes="solved_fast_unification" if fast_path_used else ("solved" if solved_active else "unsolved"),
        )

        return {
            "solver": self.name,
            "solved_active": solved_active,
            "code": code if solved_active else "",
            "imported_term_ids": imported_term_ids,
            "used_term_ids": used_term_ids,
            "imported_neg_ids": imported_neg_ids,
            "exported_predicates": exported_preds,
            "reused_profiles": reused_profs,
            "tree_trimming": trim_rec.to_dict(),
            "diagnostics": diag_eu,
            "elapsed_s": round(time.monotonic() - t0, 4),
        }
