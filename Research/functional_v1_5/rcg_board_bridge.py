"""Bidirectional RCG <-> SharedSolverBoard bridge for Functional v1.5.

Maps all five shared-board artifacts directly onto TwoTierLatentVault nodes and edges:
  1. Rung 0 verified examples & pool counterexamples -> immutable Rung 0 evidence co-nodes
  2. Partial sub-solutions -> Rung 1/2 candidate sub-nodes with coverage masks + cached KV handles
  3. Ruled-out branches / UNSAT cores / type errors -> Rung 1 Negative-Constraint Co-Nodes
  4. Live callable behavior maps -> WarmHeaders on 1-hop callable co-nodes
  5. Structured LLM hypotheses -> board predicates (branch partitions), nominated callables, & seam splits
"""

from __future__ import annotations

import ast
import importlib
import json
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from Research.functional_v1.epistemic_rcg_adapter import (
    EpistemicRCGAdapter,
    stepping_certainty_continuum,
)
from Research.functional_v1.latent_vault import TwoTierLatentVault
from Research.ported_solvers.shared_board.board import SharedSolverBoard, example_key


_UNSAFE_IMPORT_MODULES = frozenset({"subprocess", "shutil", "ctypes", "multiprocessing", "socket", "signal"})


def extract_one_hop_file_imports(
    one_hop_context: str,
    *,
    package: str = "",
    rel_file: str = "",
) -> Dict[str, Any]:
    """Extract clean non-relative 1-hop import statements and resolve safe stdlib/package symbols."""
    import_lines: List[str] = []
    imported_names: List[str] = []
    namespace: Dict[str, Any] = {}
    seen_lines: set[str] = set()

    if one_hop_context and one_hop_context.strip():
        try:
            tree = ast.parse(one_hop_context)
        except SyntaxError:
            tree = None
        if tree is not None:
            for node in tree.body:
                if isinstance(node, ast.Import):
                    src_line = ast.unparse(node)
                    if src_line in seen_lines:
                        continue
                    seen_lines.add(src_line)
                    import_lines.append(src_line)
                    for alias in node.names:
                        top = alias.name.split(".", 1)[0]
                        if top in _UNSAFE_IMPORT_MODULES:
                            continue
                        asname = alias.asname or top
                        imported_names.append(asname)
                        try:
                            mod = importlib.import_module(alias.name if alias.asname else top)
                            namespace[asname] = mod
                        except Exception:
                            pass
                elif isinstance(node, ast.ImportFrom):
                    if node.level and node.level > 0:
                        continue
                    mod_name = node.module or ""
                    top = mod_name.split(".", 1)[0]
                    src_line = ast.unparse(node)
                    if src_line in seen_lines:
                        continue
                    seen_lines.add(src_line)
                    import_lines.append(src_line)
                    if top in _UNSAFE_IMPORT_MODULES or not mod_name:
                        continue
                    try:
                        mod = importlib.import_module(mod_name)
                    except Exception:
                        continue
                    for alias in node.names:
                        if alias.name == "*":
                            continue
                        asname = alias.asname or alias.name
                        imported_names.append(asname)
                        if hasattr(mod, alias.name):
                            namespace[asname] = getattr(mod, alias.name)

    # Also attempt safe package submodule import for 1-hop module-level context (e.g. pwd in netrc)
    if package and package != "stdlib" and rel_file:
        mod_guess = rel_file.replace("/", ".").removesuffix(".py").removesuffix(".__init__")
        if mod_guess and mod_guess.split(".", 1)[0] not in _UNSAFE_IMPORT_MODULES:
            try:
                mod = importlib.import_module(mod_guess)
                for attr_name in dir(mod):
                    if attr_name.startswith("__"):
                        continue
                    val = getattr(mod, attr_name, None)
                    if isinstance(val, type(importlib)) and val.__name__.split(".", 1)[0] not in _UNSAFE_IMPORT_MODULES:
                        if attr_name not in namespace:
                            namespace[attr_name] = val
                            imported_names.append(attr_name)
                            line = f"import {val.__name__}" + (f" as {attr_name}" if attr_name != val.__name__ else "")
                            if line not in seen_lines:
                                seen_lines.add(line)
                                import_lines.append(line)
            except Exception:
                pass

    return {
        "import_lines": import_lines[:30],
        "imported_names": sorted(set(imported_names)),
        "namespace": namespace,
    }


def _resolve_dotted_callable(name: str, existing_ns: Dict[str, Any]) -> Tuple[Optional[str], Optional[Any]]:
    """Safely resolve a dotted callable name like 'math.isnan' or 'urllib.parse.quote'."""
    clean = str(name or "").strip()
    if not clean or "(" in clean or " " in clean:
        return None, None
    if clean in existing_ns and callable(existing_ns[clean]):
        return clean, existing_ns[clean]
    if hasattr(__builtins__, clean):
        obj = getattr(__builtins__, clean)
        if callable(obj):
            return clean, obj
    if isinstance(__builtins__, dict) and clean in __builtins__ and callable(__builtins__[clean]):
        return clean, __builtins__[clean]
    if "." not in clean:
        return None, None
    parts = clean.split(".")
    if parts[0] in _UNSAFE_IMPORT_MODULES:
        return None, None
    # Try longest importable module prefix
    for split_idx in range(len(parts) - 1, 0, -1):
        mod_name = ".".join(parts[:split_idx])
        try:
            obj: Any = importlib.import_module(mod_name)
        except Exception:
            continue
        ok = True
        for attr in parts[split_idx:]:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and callable(obj):
            return clean, obj
    return None, None


class RCGBoardBridge:
    """1-to-1 bridge mapping SharedSolverBoard records onto TwoTierLatentVault RCG nodes."""

    def __init__(self, vault: TwoTierLatentVault, adapter: EpistemicRCGAdapter) -> None:
        self.vault = vault
        self.adapter = adapter
        self._synced_example_keys: set[str] = set()
        self._synced_term_ids: set[str] = set()
        self._synced_neg_ids: set[str] = set()
        self._synced_profile_keys: set[str] = set()
        self.recorded_hypotheses: List[Dict[str, Any]] = []
        self.falsified_hypotheses: List[Dict[str, Any]] = []

    def sync_board_to_rcg(
        self,
        board: SharedSolverBoard,
        backend: Any,
        *,
        task_id: str,
        pkg_id: str,
        cycle: int,
        record_hit: Optional[Callable[[bool], None]] = None,
    ) -> Dict[str, int]:
        """Project newly added board artifacts onto RCG Rung 0/1/2 nodes & co-nodes."""
        hit_fn = record_hit or (lambda _h: None)
        counts = {"rung0_examples": 0, "partial_sub_nodes": 0, "neg_co_nodes": 0, "callable_profiles": 0}

        # 1. Rung 0 verified examples & pool counterexamples -> immutable evidence co-node
        new_examples = [
            (example_key(ex["inputs"]), ex)
            for ex in board.verified_examples
            if example_key(ex["inputs"]) not in self._synced_example_keys
        ]
        if new_examples:
            ev_nid = f"rung0_evidence::{board.fn_name}"
            if ev_nid not in self.vault.headers:
                self.vault.register_node(
                    ev_nid,
                    designation="co_node",
                    super_node_id=pkg_id,
                    anchor_summary=f"Rung 0 verified examples and pool counterexamples for {board.fn_name}",
                    certainty_u=0.99,
                    certainty_f=stepping_certainty_continuum(0.99),
                    rung_band=0,
                )
                self.vault.link_nodes(task_id, ev_nid, link_kind="co_node")
            lines = []
            for ek, ex in new_examples:
                self._synced_example_keys.add(ek)
                lines.append(
                    f"[{ex.get('origin', 'rung0')}] inputs={ex['inputs']!r} => output={ex['output']!r}"
                )
            text = "Rung 0 Verified I/O Evidence:\n" + "\n".join(lines[:12])
            _, hit = self.vault.encode_and_append(
                ev_nid,
                f"rung0_batch_c{cycle}_{len(self._synced_example_keys)}",
                text,
                backend,
                certainty_u=0.99,
                rung_band=0,
                verified_rung0=True,
                rollup_super_node=True,
            )
            hit_fn(hit)
            counts["rung0_examples"] = len(new_examples)

        # 2. Partial sub-solutions -> Rung 1/2 candidate sub-nodes with coverage masks
        for tid, term in board.partial_terms.items():
            if tid in self._synced_term_ids:
                continue
            self._synced_term_ids.add(tid)
            cov = float(term.solved_count) / float(max(1, term.total_examples))
            u_val = min(0.92, round(0.50 + 0.40 * cov, 4))
            rung = 1 if cov >= 0.80 else 2
            sub_nid = f"partial_sub::{board.fn_name}::{tid}"
            anchor = (
                f"Partial candidate from {term.source_solver} (cycle {term.cycle}): "
                f"covers {term.solved_count}/{term.total_examples} active examples ({round(100*cov, 1)}%): "
                f"{term.expr_python[:140]}"
            )
            self.vault.register_node(
                sub_nid,
                designation="sub_node",
                super_node_id=task_id,
                anchor_summary=anchor,
                certainty_u=u_val,
                certainty_f=stepping_certainty_continuum(u_val),
                rung_band=rung,
            )
            self.vault.link_nodes(task_id, sub_nid, link_kind="sub_node")
            payload_txt = (
                f"Partial Sub-Solution ({tid}, solver={term.source_solver}, cycle={term.cycle}):\n"
                f"expr: {term.expr_python}\n"
                f"coverage: {term.solved_count}/{term.total_examples} (mask={bin(term.solved_mask)})\n"
                f"ret_type: {term.ret_type}"
            )
            _, hit = self.vault.encode_and_append(
                sub_nid,
                f"partial_term_{tid}",
                payload_txt,
                backend,
                certainty_u=u_val,
                rung_band=rung,
                verified_rung0=False,
                rollup_super_node=True,
            )
            hit_fn(hit)
            counts["partial_sub_nodes"] += 1

        # 3. Ruled-out branches / UNSAT cores / type errors -> Rung 1 Negative-Constraint Co-Nodes
        for nid, nc in board.negative_constraints.items():
            if nid in self._synced_neg_ids:
                continue
            self._synced_neg_ids.add(nid)
            constraint_text = f"[{nc.kind}] ({nc.source_solver}, cycle {nc.cycle}): {nc.detail}"
            self.adapter.record_negative_constraint_co_node(
                self.vault,
                task_node_id=task_id,
                pkg_id=pkg_id,
                neg_node_id=f"neg_co::{board.fn_name}::{nid}",
                constraint_text=constraint_text,
                backend=backend,
                certainty_u=0.88,
            )
            counts["neg_co_nodes"] += 1

        # 4. Shared live callable behavior maps -> 1-hop callable co-nodes
        for cname, prof in board.callable_profiles.items():
            if cname in self._synced_profile_keys:
                continue
            self._synced_profile_keys.add(cname)
            cnid = f"callable_co::{board.fn_name}::{cname}"
            anchor = (
                f"1-hop callable {cname} ({', '.join(prof.arg_types)} -> {prof.ret_type}); "
                f"errors={prof.error_types[:3]}"
            )
            self.vault.register_node(
                cnid,
                designation="co_node",
                super_node_id=pkg_id,
                anchor_summary=anchor,
                certainty_u=0.88,
                certainty_f=stepping_certainty_continuum(0.88),
                rung_band=1,
            )
            self.vault.link_nodes(task_id, cnid, link_kind="co_node")
            counts["callable_profiles"] += 1

        return counts

    def apply_llm_hypotheses_to_board(
        self,
        board: SharedSolverBoard,
        hypotheses: Dict[str, Any],
        *,
        cycle: int,
    ) -> Dict[str, Any]:
        """Inject LLM structured hypotheses (branch partitions, nominated callables, seam splits) onto board."""
        added_preds: List[str] = []
        rejected_preds: List[Dict[str, str]] = []
        added_callables: List[str] = []
        seams: List[Dict[str, Any]] = []

        # 1. Branch-partition predicates -> board.export_predicate (drives mechanical branch slicing + EUSolver!)
        for raw_pred in (hypotheses.get("branch_partitions") or [])[:8]:
            pred_str = str(raw_pred or "").strip()
            if not pred_str:
                continue
            try:
                ast.parse(pred_str, mode="eval")
            except SyntaxError:
                rejected_preds.append({"predicate": pred_str, "reason": "syntax_error"})
                continue
            rec = board.export_predicate(pred_str, source_solver="llm_hypothesis", cycle=cycle)
            if rec is not None:
                added_preds.append(pred_str)
            else:
                rejected_preds.append({"predicate": pred_str, "reason": "non_separating_or_eval_error"})
                # Record trivial/non-separating hypothesis feedback
                self.falsified_hypotheses.append(
                    {
                        "cycle": cycle,
                        "kind": "branch_partition",
                        "hypothesis": pred_str,
                        "reason": "Did not separate the active Rung 0 examples (constant True/False or error).",
                    }
                )

        # 2. Nominated callables -> safely resolve into board.live_namespace
        for raw_call in (hypotheses.get("nominated_callables") or [])[:15]:
            cname, cobj = _resolve_dotted_callable(str(raw_call), board.live_namespace)
            if cname and cobj is not None:
                # Bind module root or leaf name so expressions & reflection can invoke it cleanly
                if "." in cname:
                    root_mod_name = cname.split(".", 1)[0]
                    if root_mod_name not in board.live_namespace:
                        try:
                            board.live_namespace[root_mod_name] = importlib.import_module(root_mod_name)
                        except Exception:
                            pass
                    leaf_name = cname.rsplit(".", 1)[-1]
                    if leaf_name not in board.live_namespace:
                        board.live_namespace[leaf_name] = cobj
                else:
                    board.live_namespace[cname] = cobj
                added_callables.append(cname)

        # 3. Seam splits -> logged onto board ledger for trace audit & Cycle 2+ refinement
        for raw_seam in (hypotheses.get("seam_splits") or [])[:4]:
            if isinstance(raw_seam, dict):
                seams.append(raw_seam)
            elif isinstance(raw_seam, str) and raw_seam.strip():
                seams.append({"description": raw_seam.strip()})

        summary = {
            "cycle": cycle,
            "added_predicates": added_preds,
            "rejected_predicates": rejected_preds,
            "added_callables": added_callables,
            "seam_splits": seams,
            "hypothesis_note": str(hypotheses.get("hypothesis_note") or "").strip(),
        }
        self.recorded_hypotheses.append(summary)
        board.log_handoff(
            cycle,
            "llm_hypothesis",
            "export",
            "structured_hypotheses",
            f"preds={len(added_preds)} callables={len(added_callables)} seams={len(seams)}",
            added_preds + added_callables,
        )
        return summary

    def render_rcg_prompt_brief(
        self,
        board: SharedSolverBoard,
        *,
        cycle: int,
        last_pool_summary: Optional[Dict[str, Any]] = None,
        extra_import_lines: Sequence[str] = (),
    ) -> str:
        """Build a concise, high-signal RCG state brief for LLM Cycle c."""
        sections: List[str] = [f"=== RCG STATE BRIEF (Cycle {cycle}) ==="]

        if extra_import_lines:
            sections.append("1-hop file imports in scope:\n" + "\n".join(extra_import_lines[:15]))

        # Rung 0 verified examples (cap display to keep prompt crisp, always including newest pool counterexamples!)
        exs = board.verified_examples
        if len(exs) > 14:
            shown = exs[:6] + exs[-8:]
        else:
            shown = exs
        ex_lines = [
            f"  - [{e.get('origin', 'seed')}] {e['inputs']!r} -> {e['output']!r}"
            for e in shown
        ]
        sections.append(f"Rung 0 verified examples ({len(exs)} total, showing {len(shown)}):\n" + "\n".join(ex_lines))

        # Best candidate & pool coverage so far
        if last_pool_summary:
            p_pass = last_pool_summary.get("pool_passed", 0)
            p_tot = last_pool_summary.get("pool_total", 0)
            bal = last_pool_summary.get("balanced_pool_score", 0.0)
            src = last_pool_summary.get("source", "prior")
            sections.append(
                f"Best candidate so far ({src}): passed {p_pass}/{p_tot} abundant verifier pool cases "
                f"(output-balanced score: {bal:.3f})."
            )
            if last_pool_summary.get("failing_samples"):
                flines = []
                for fs in last_pool_summary["failing_samples"][:4]:
                    flines.append(
                        f"  - inputs={fs.get('inputs')!r} | expected={fs.get('expected')!r} | got={fs.get('got', fs.get('error'))!r}"
                    )
                sections.append("Contrasting abundant-pool failures to fix:\n" + "\n".join(flines))

        # Rung 1/2 partial sub-solutions discovered by mechanical solvers
        ranked_terms = sorted(
            board.partial_terms.values(),
            key=lambda t: (-t.solved_count, len(t.expr_python)),
        )[:6]
        if ranked_terms:
            tlines = [
                f"  - [{t.source_solver} c{t.cycle}] covers {t.solved_count}/{t.total_examples}: `{t.expr_python}`"
                for t in ranked_terms
            ]
            sections.append("Rung 1/2 partial sub-solutions on RCG (verified on subsets):\n" + "\n".join(tlines))

        # Rung 1 Negative-Constraint Co-Nodes (what mechanical solvers already ruled out!)
        negs = list(board.negative_constraints.values())[-8:]
        if negs:
            nlines = [f"  - [{n.kind} via {n.source_solver}] {n.detail}" for n in negs]
            sections.append("Rung 1 Negative-Constraint Co-Nodes (DO NOT REPEAT these disproved paths):\n" + "\n".join(nlines))

        if self.falsified_hypotheses:
            fh = self.falsified_hypotheses[-4:]
            flines = [f"  - [c{x['cycle']} {x['kind']}] {x['hypothesis']}: {x['reason']}" for x in fh]
            sections.append("Falsified earlier hypotheses:\n" + "\n".join(flines))

        return "\n\n".join(sections)
