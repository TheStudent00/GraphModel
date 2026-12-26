"""Faithful Python translation of EUSolver (Enumerative Unification Solver — Divide-and-Conquer
Decision-Tree Synthesis with Multi-Label ID3 Information Gain).

Separates:
  1. Subset-covering Term Enumeration (bottom-up observational equivalence + SyPet chains + linear leaves)
  2. Predicate Enumeration (isinstance, None, truthiness, comparisons, membership, boolean callables)
  3. Multi-Label ID3 Information-Gain Decision-Tree Unification -> idiomatic nested Python if/elif/else ASTs.
"""

from __future__ import annotations

import ast
import dataclasses
import datetime
import itertools
import math
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .python_universe import (
    CallableSpec,
    CallableUniverse,
    canon_value,
    infer_runtime_type,
    values_equal,
)


@dataclasses.dataclass
class EUSolverConfig:
    max_term_depth: int = 5
    max_terms_pool: int = 600
    max_predicates_pool: int = 300
    max_tree_depth: int = 6
    time_budget_s: float = 4.0
    max_backtrack_branches: int = 8


@dataclasses.dataclass
class TermEntry:
    expr: str
    outputs: Tuple[Any, ...]
    coverage_mask: int
    depth: int
    source: str = "enum"


@dataclasses.dataclass
class PredicateEntry:
    expr: str
    truth_mask: int  # bit i = 1 iff predicate evaluates True on worked_traces[i]
    complexity: int


@dataclasses.dataclass
class DTNode:
    """Decision-tree node: either a Leaf(term) or Branch(pred, then_node, else_node)."""

    leaf_expr: Optional[str] = None
    pred_expr: Optional[str] = None
    then_branch: Optional["DTNode"] = None
    else_branch: Optional["DTNode"] = None

    def is_leaf(self) -> bool:
        return self.leaf_expr is not None

    def to_python_stmts(self) -> List[str]:
        """Compile decision tree to clean, idiomatic Python if/elif/else return statements."""
        if self.is_leaf():
            return [f"return {self.leaf_expr}"]
        assert self.pred_expr is not None and self.then_branch is not None and self.else_branch is not None
        lines: List[str] = [f"if {self.pred_expr}:"]
        for st in self.then_branch.to_python_stmts():
            lines.append(f"    {st}")
        # Flatten right-nested else -> elif cleanly
        cur = self.else_branch
        while cur is not None and not cur.is_leaf():
            assert cur.pred_expr is not None and cur.then_branch is not None
            lines.append(f"elif {cur.pred_expr}:")
            for st in cur.then_branch.to_python_stmts():
                lines.append(f"    {st}")
            cur = cur.else_branch
        assert cur is not None and cur.is_leaf()
        lines.append("else:")
        for st in cur.to_python_stmts():
            lines.append(f"    {st}")
        return lines


@dataclasses.dataclass
class EUSolverResult:
    solved: bool
    python_code: Optional[str]
    body_stmts: List[str]
    tree_depth: int
    branch_count: int
    terms_enumerated: int
    subset_terms_retained: int
    predicates_enumerated: int
    eq_classes_pruned: int
    elapsed_ms: float


def _popcount(mask: int) -> int:
    return bin(mask).count("1")


def _extract_observed_literals(worked_traces: Sequence[Dict[str, Any]], extra_constants: Dict[str, Any]) -> List[Tuple[str, Any]]:
    """Harvest clean candidate literals from worked examples, output tokens, and 1-hop constants."""
    lits: List[Tuple[str, Any]] = []
    seen: Set[Any] = set()

    def _add(expr: str, val: Any) -> None:
        k = canon_value(val)
        if k not in seen:
            seen.add(k)
            lits.append((expr, val))

    # Universal baseline constants
    for expr, val in [
        ("0", 0), ("1", 1), ("-1", -1), ("-1.0", -1.0), ("0.0", 0.0), ("1.0", 1.0),
        ("True", True), ("False", False), ("None", None),
        ("''", ""), ("' '", " "), ("','", ","), ("';'", ";"), ("'/'", "/"), ("':'", ":"), ("'.'", "."), ("'-'", "-"),
        ("[]", []), ("()", ()), ("{}", {}),
    ]:
        _add(expr, val)

    # 1-hop named constants (preserve symbolic name!)
    for cname, cval in sorted(extra_constants.items()):
        if isinstance(cval, (int, float, bool, str, bytes, tuple, list, dict, set, frozenset)) or cval is None:
            _add(cname, cval)

    # Concrete sentinel output literals ONLY (never dump arbitrary numbers or long strings -> prevents lookup-table overfits!)
    for tr in worked_traces:
        out = tr["expected"]
        if isinstance(out, bool) or out is None:
            _add(repr(out), out)
        elif isinstance(out, (int, float)) and abs(float(out)) <= 2.0:
            _add(repr(out), out)
        elif isinstance(out, (str, bytes)) and len(out) <= 1:
            _add(repr(out), out)
        elif isinstance(out, (list, tuple)) and len(out) == 0:
            _add(repr(out), out)
        # Harvest concrete timedelta zero if inputs/outputs are timedelta
        if isinstance(out, datetime.timedelta):
            _add("datetime.timedelta(0)", datetime.timedelta(0))
        for v in (tr.get("inputs") or {}).values():
            if isinstance(v, datetime.timedelta):
                _add("datetime.timedelta(0)", datetime.timedelta(0))
            elif isinstance(v, str):
                for sep in ("/", ";", ":", ",", "=", "-", "_", "'", " ", "\n"):
                    if sep in v:
                        _add(repr(sep), sep)
    return lits


def _reachability_score(out_vals: Tuple[Any, ...], expected_outs: Tuple[Any, ...]) -> float:
    """Heuristic closeness score prioritizing observational states near the target output."""
    n = len(expected_outs)
    if n == 0:
        return 0.0
    score = 0.0
    for got, exp in zip(out_vals, expected_outs):
        if values_equal(got, exp):
            score += 3.0
        elif isinstance(got, (list, tuple)) and isinstance(exp, (list, tuple)):
            # Cross-sequence similarity (e.g. list ['a','b'] is 1 step away from tuple ('a','b')!)
            if len(got) == len(exp):
                elem_hits = sum(1 for a, b in zip(got, exp) if values_equal(a, b))
                score += 0.6 + 1.8 * (elem_hits / max(1, len(exp)))
            else:
                score += 0.3
        elif type(got) is type(exp):
            score += 0.6
            if isinstance(got, str) and isinstance(exp, str):
                if got and (got in exp or exp in got):
                    score += 0.8
            elif isinstance(got, (int, float)) and isinstance(exp, (int, float)) and not isinstance(got, bool):
                diff = abs(float(got) - float(exp))
                score += 0.5 / (1.0 + diff)
    return score / n


class EUSolverDT:
    """Divide-and-Conquer Observational Term + Predicate + Multi-Label ID3 Decision Tree Solver."""

    def __init__(self, universe: CallableUniverse, config: Optional[EUSolverConfig] = None) -> None:
        self.universe = universe
        self.config = config or EUSolverConfig()

    def _enumerate_terms(
        self,
        param_names: Sequence[str],
        worked_traces: Sequence[Dict[str, Any]],
        extra_constants: Dict[str, Any],
        seed_terms: Sequence[TermEntry],
        deadline: float,
    ) -> Tuple[List[TermEntry], int, int]:
        """Bottom-up observational term enumerator keeping subset-covering terms."""
        n_traces = len(worked_traces)
        expected_outs = tuple(tr["expected"] for tr in worked_traces)
        full_mask = (1 << n_traces) - 1

        # All enumerated value-carrying expressions (for composition): (expr, outputs, depth, score)
        expr_bank: List[Tuple[str, Tuple[Any, ...], int, float]] = []
        seen_obs: Set[Any] = set()
        eq_pruned = 0

        # Best (shortest) term per non-zero coverage bitmask
        by_mask: Dict[int, TermEntry] = {}

        def _register_expr(expr: str, outputs: Tuple[Any, ...], depth: int, source: str = "enum") -> Optional[TermEntry]:
            nonlocal eq_pruned
            obs_key = tuple(canon_value(v) for v in outputs)
            mask = 0
            for i in range(n_traces):
                if values_equal(outputs[i], expected_outs[i]):
                    mask |= (1 << i)
            entry = TermEntry(expr=expr, outputs=outputs, coverage_mask=mask, depth=depth, source=source) if mask != 0 else None
            if entry is not None:
                prev = by_mask.get(mask)
                if prev is None or (entry.depth, len(entry.expr)) < (prev.depth, len(prev.expr)):
                    by_mask[mask] = entry
            if obs_key in seen_obs:
                eq_pruned += 1
                return entry
            seen_obs.add(obs_key)
            sc = _reachability_score(outputs, expected_outs)
            expr_bank.append((expr, outputs, depth, sc))
            return entry

        # Depth 0: parameters
        for pname in param_names:
            vals = tuple(tr["inputs"][pname] for tr in worked_traces)
            _register_expr(pname, vals, depth=0, source="param")

        # Depth 0: external seed terms (SyPet chains, linear real expressions, etc.)
        for st in seed_terms:
            _register_expr(st.expr, st.outputs, depth=max(1, st.depth), source=st.source)

        # Depth 0: constants/literals
        lits = _extract_observed_literals(worked_traces, extra_constants)
        for lexpr, lval in lits[:48]:
            vals = tuple(lval for _ in range(n_traces))
            _register_expr(lexpr, vals, depth=0, source="literal")

        # If a single full-covering term already exists, we can still keep going briefly or return fast
        if full_mask in by_mask:
            return list(by_mask.values()), len(expr_bank), eq_pruned

        # Select non-predicate specs (unless target is bool)
        out_types = {infer_runtime_type(o) for o in expected_outs}
        active_specs = [
            sp for sp in self.universe.all_specs()
            if (not sp.is_predicate or "bool" in out_types) and sp.arity >= 1
        ]
        # Prioritize helpers/stdlib/nominated/methods before generic operators
        cat_rank = {"nominated": 0, "helper": 1, "stdlib": 2, "regex": 3, "method": 4, "constructor": 5, "builtin": 6, "operator": 7}
        active_specs.sort(key=lambda s: (cat_rank.get(s.category, 9), s.arity, s.name))

        for depth in range(1, self.config.max_term_depth + 1):
            if time.perf_counter() > deadline or len(expr_bank) >= self.config.max_terms_pool:
                break
            # Priority-ranked pool of sub-expressions for this depth (reachability-guided!)
            ranked_pool = sorted(expr_bank, key=lambda item: (-item[3], item[2], len(item[0])))[:64]
            new_this_depth: List[Tuple[str, Tuple[Any, ...], int]] = []

            for sp in active_specs:
                if time.perf_counter() > deadline or len(expr_bank) + len(new_this_depth) >= self.config.max_terms_pool:
                    break
                ar = sp.arity
                if ar > 4:
                    # For very high-arity callables, try matching directly against param_names + top pool items
                    if len(param_names) == ar:
                        combos: List[Tuple[int, ...]] = [tuple(range(ar))]
                    else:
                        continue
                else:
                    # Filter pool indices compatible with each parameter slot's coarse/concrete type
                    per_slot: List[List[int]] = []
                    feasible = True
                    for pt in sp.param_types:
                        idxs: List[int] = []
                        for idx, (_, vals, d_sub, _) in enumerate(ranked_pool):
                            if d_sub >= depth:
                                continue
                            # At least one worked trace must type-match (allows partial subset terms!)
                            if pt == "Any" or any(self.universe.lattice.is_subtype(infer_runtime_type(v), pt) for v in vals):
                                idxs.append(idx)
                        if not idxs:
                            feasible = False
                            break
                        per_slot.append(idxs[:10 if ar <= 2 else 4])
                    if not feasible:
                        continue
                    raw_combos = list(itertools.product(*per_slot))
                    if sp.commutative and ar == 2:
                        raw_combos = [c for c in raw_combos if c[0] <= c[1]]
                    # At least one arg should be at depth - 1 for depth > 1 to avoid re-testing older combos
                    if depth > 1:
                        raw_combos = [c for c in raw_combos if any(ranked_pool[i][2] == depth - 1 for i in c)]
                    combos = raw_combos[:32]

                for combo in combos:
                    arg_exprs = [ranked_pool[i][0] for i in combo]
                    out_vals: List[Any] = []
                    any_ok = False
                    # Per-trace safe evaluation (crucial for polymorphic Python! A term might succeed on 2 traces
                    # and raise TypeError on the other 2 traces — EUSolver will guard it with an isinstance branch!)
                    _SENTINEL_ERR = object()
                    for t_i in range(n_traces):
                        call_args = [ranked_pool[i][1][t_i] for i in combo]
                        if any(a is _SENTINEL_ERR for a in call_args):
                            out_vals.append(_SENTINEL_ERR)
                            continue
                        ok, val, _ = sp.safe_call(call_args)
                        if ok:
                            any_ok = True
                            out_vals.append(val)
                        else:
                            out_vals.append(_SENTINEL_ERR)
                    if not any_ok:
                        continue

                    out_tup = tuple(out_vals)
                    expr = sp.render_expr(arg_exprs)
                    # Compute mask only on non-error traces
                    mask = 0
                    for i in range(n_traces):
                        if out_tup[i] is not _SENTINEL_ERR and values_equal(out_tup[i], expected_outs[i]):
                            mask |= (1 << i)
                    if mask != 0:
                        ent = TermEntry(expr=expr, outputs=out_tup, coverage_mask=mask, depth=depth, source="enum")
                        prev = by_mask.get(mask)
                        if prev is None or (ent.depth, len(ent.expr)) < (prev.depth, len(prev.expr)):
                            by_mask[mask] = ent
                        if mask == full_mask:
                            return list(by_mask.values()), len(expr_bank) + len(new_this_depth), eq_pruned
                    # Only propagate fully-defined expressions into deeper compositions
                    if not any(v is _SENTINEL_ERR for v in out_tup):
                        new_this_depth.append((expr, out_tup, depth))

            for expr, out_tup, d_val in new_this_depth:
                _register_expr(expr, out_tup, depth=d_val, source="enum")

            # Early stop if union of subset terms already covers all worked traces AND we have depth >= 2
            union_mask = 0
            for m in by_mask:
                union_mask |= m
            if union_mask == full_mask and depth >= 2:
                break

        return list(by_mask.values()), len(expr_bank), eq_pruned

    def _enumerate_predicates(
        self,
        param_names: Sequence[str],
        worked_traces: Sequence[Dict[str, Any]],
        extra_constants: Dict[str, Any],
    ) -> List[PredicateEntry]:
        """Enumerate general Python boolean predicates deduplicated by truth-vector bitmask."""
        n_traces = len(worked_traces)
        full_mask = (1 << n_traces) - 1
        by_mask: Dict[int, PredicateEntry] = {}

        def _add_pred(expr: str, bools: Sequence[Optional[bool]], complexity: int) -> None:
            if any(b is None for b in bools):
                return
            mask = 0
            for i, b in enumerate(bools):
                if b:
                    mask |= (1 << i)
            if mask == 0 or mask == full_mask:
                return  # Trivial constant predicate cannot split any set
            # Normalize: also keep exact mask; prefer simpler expression for same partition
            prev = by_mask.get(mask)
            if prev is None or (complexity, len(expr)) < (prev.complexity, len(prev.expr)):
                by_mask[mask] = PredicateEntry(expr=expr, truth_mask=mask, complexity=complexity)

        # 1. Per-parameter unary predicates: isinstance, is None, truthiness, sign, emptiness
        builtin_type_checks: List[Tuple[str, Any]] = [
            ("bool", bool),
            ("int", int),
            ("float", float),
            ("str", str),
            ("bytes", bytes),
            ("tuple", tuple),
            ("list", list),
            ("dict", dict),
            ("set", set),
            ("frozenset", frozenset),
            ("(tuple, list, set, dict)", (tuple, list, set, dict)),
            ("(tuple, list, set, frozenset)", (tuple, list, set, frozenset)),
            ("(int, float)", (int, float)),
            ("(str, bytes)", (str, bytes)),
        ]

        for pname in param_names:
            vals = [tr["inputs"][pname] for tr in worked_traces]
            # Direct boolean parameter
            if all(type(v) is bool for v in vals):
                _add_pred(pname, [bool(v) for v in vals], complexity=1)
                _add_pred(f"not {pname}", [not bool(v) for v in vals], complexity=2)
            # None check
            _add_pred(f"{pname} is None", [v is None for v in vals], complexity=1)
            _add_pred(f"{pname} is not None", [v is not None for v in vals], complexity=2)
            # Truthiness / emptiness
            try:
                _add_pred(f"not {pname}", [not bool(v) for v in vals], complexity=2)
                _add_pred(f"bool({pname})", [bool(v) for v in vals], complexity=2)
            except Exception:
                pass
            # isinstance checks (critical for Python duck typing!)
            for t_label, t_obj in builtin_type_checks:
                _add_pred(f"isinstance({pname}, {t_label})", [isinstance(v, t_obj) for v in vals], complexity=2)
            # Numeric & comparable threshold checks
            if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
                for cmp_sym, fn_c in [("< 0", lambda x: x < 0), ("<= 0", lambda x: x <= 0), ("== 0", lambda x: x == 0), ("> 0", lambda x: x > 0), (">= 0", lambda x: x >= 0)]:
                    _add_pred(f"{pname} {cmp_sym}", [fn_c(v) for v in vals], complexity=2)
                # Threshold splits against observed distinct values (high complexity so general predicates & conjunctions win!)
                uniq_nums = sorted({v for v in vals})
                for u in uniq_nums[:6]:
                    _add_pred(f"{pname} == {u!r}", [v == u for v in vals], complexity=7)
                    _add_pred(f"{pname} < {u!r}", [v < u for v in vals], complexity=6)
                    _add_pred(f"{pname} <= {u!r}", [v <= u for v in vals], complexity=6)
            # Timedelta comparison with zero (e.g., humanize._abs_timedelta)
            if all(isinstance(v, datetime.timedelta) for v in vals):
                z_td = datetime.timedelta(0)
                _add_pred(f"{pname} < datetime.timedelta(0)", [v < z_td for v in vals], complexity=2)
            # Sequence length checks
            if all(isinstance(v, (str, bytes, list, tuple, dict, set)) for v in vals):
                _add_pred(f"len({pname}) == 0", [len(v) == 0 for v in vals], complexity=2)
                _add_pred(f"len({pname}) == 1", [len(v) == 1 for v in vals], complexity=3)
                _add_pred(f"len({pname}) > 1", [len(v) > 1 for v in vals], complexity=3)
            # String membership / prefix / suffix checks
            if all(isinstance(v, str) for v in vals):
                for sep in ("/", ";", ":", ",", "=", "-", " ", "\n", ".", "'", '"', "*"):
                    _add_pred(f"{sep!r} in {pname}", [sep in v for v in vals], complexity=3)
                    _add_pred(f"{pname}.startswith({sep!r})", [v.startswith(sep) for v in vals], complexity=3)
                    _add_pred(f"{pname}.endswith({sep!r})", [v.endswith(sep) for v in vals], complexity=3)

        # 2. Pairwise parameter comparisons (p_i < p_j, p_i == p_j, p_i in p_j)
        # NEVER compare bool against int/float (Python True == 1.0 causes spurious predicates!)
        for p1, p2 in itertools.combinations(param_names, 2):
            v1s = [tr["inputs"][p1] for tr in worked_traces]
            v2s = [tr["inputs"][p2] for tr in worked_traces]
            has_bool1 = any(type(v) is bool for v in v1s)
            has_bool2 = any(type(v) is bool for v in v2s)
            has_num1 = any(isinstance(v, (int, float)) and type(v) is not bool for v in v1s)
            has_num2 = any(isinstance(v, (int, float)) and type(v) is not bool for v in v2s)
            if not ((has_bool1 and has_num2) or (has_bool2 and has_num1)):
                try:
                    _add_pred(f"{p1} == {p2}", [a == b for a, b in zip(v1s, v2s)], complexity=2)
                    _add_pred(f"{p1} < {p2}", [a < b for a, b in zip(v1s, v2s)], complexity=2)
                    _add_pred(f"{p1} <= {p2}", [a <= b for a, b in zip(v1s, v2s)], complexity=2)
                except Exception:
                    pass
            try:
                _add_pred(f"{p1} in {p2}", [a in b for a, b in zip(v1s, v2s)], complexity=3)
                _add_pred(f"{p2} in {p1}", [b in a for a, b in zip(v1s, v2s)], complexity=3)
            except Exception:
                pass

        # 3. Harvested boolean callables from CallableUniverse (regex match, 1-hop predicates, etc.)
        for sp in self.universe.all_specs():
            if not sp.is_predicate or sp.arity != 1:
                continue
            for pname in param_names:
                vals = [tr["inputs"][pname] for tr in worked_traces]
                bools: List[Optional[bool]] = []
                for v in vals:
                    ok, res, _ = sp.safe_call([v])
                    if not ok:
                        bools.append(None)
                        break
                    bools.append(bool(res))
                _add_pred(sp.render_expr([pname]), bools, complexity=3)

        # 4. Pairwise conjunctions / disjunctions of top simple predicates (replaces higher-complexity memorized thresholds!)
        base_preds = sorted([p for p in by_mask.values() if p.complexity <= 3], key=lambda p: (p.complexity, len(p.expr)))[:24]
        for a, b in itertools.combinations(base_preds, 2):
            if len(by_mask) >= self.config.max_predicates_pool:
                break
            and_mask = a.truth_mask & b.truth_mask
            and_c = a.complexity + b.complexity + 1
            if and_mask not in (0, full_mask):
                prev = by_mask.get(and_mask)
                if prev is None or and_c < prev.complexity:
                    by_mask[and_mask] = PredicateEntry(f"({a.expr} and {b.expr})", and_mask, and_c)
            or_mask = a.truth_mask | b.truth_mask
            or_c = a.complexity + b.complexity + 1
            if or_mask not in (0, full_mask):
                prev = by_mask.get(or_mask)
                if prev is None or or_c < prev.complexity:
                    by_mask[or_mask] = PredicateEntry(f"({a.expr} or {b.expr})", or_mask, or_c)

        return sorted(by_mask.values(), key=lambda p: (p.complexity, len(p.expr)))

    @staticmethod
    def _multi_label_entropy(active_mask: int, terms: Sequence[TermEntry], n_traces: int) -> float:
        """Exact EUSolver multi-label probabilistic entropy over subset `active_mask`."""
        pts = [i for i in range(n_traces) if (active_mask >> i) & 1]
        if not pts:
            return 0.0
        n_pts = len(pts)
        # Weight each term proportionally to 1 / |terms covering point i| for each point i in S
        term_weights: Dict[int, float] = {}
        for i in pts:
            bit = 1 << i
            covering = [t_idx for t_idx, t in enumerate(terms) if (t.coverage_mask & bit)]
            if not covering:
                return 1e9  # Uncoverable point
            w = 1.0 / len(covering)
            for t_idx in covering:
                term_weights[t_idx] = term_weights.get(t_idx, 0.0) + w
        ent = 0.0
        for w_sum in term_weights.values():
            p = w_sum / n_pts
            if p > 0.0:
                ent -= p * math.log2(p)
        return ent

    def _learn_dt(
        self,
        active_mask: int,
        terms: Sequence[TermEntry],
        predicates: Sequence[PredicateEntry],
        n_traces: int,
        depth_left: int,
    ) -> Optional[DTNode]:
        """ID3 multi-label information-gain decision tree unification with backtracking."""
        # Base case: a single term covers all points in active_mask
        # Prefer parameter-dependent terms over bare literals when both cover active_mask!
        covering_all = [t for t in terms if (t.coverage_mask & active_mask) == active_mask]
        if covering_all:
            covering_all.sort(key=lambda t: (1 if t.source == "literal" else 0, t.depth, len(t.expr), t.expr))
            return DTNode(leaf_expr=covering_all[0].expr)

        if depth_left <= 0 or _popcount(active_mask) <= 1:
            return None

        # Verify every active point is covered by at least one term
        union_all = 0
        for t in terms:
            union_all |= t.coverage_mask
        if (union_all & active_mask) != active_mask:
            return None

        h_parent = self._multi_label_entropy(active_mask, terms, n_traces)
        n_active = _popcount(active_mask)

        # Rank all splitting predicates by Information Gain (EUSolver ID3 criterion)
        scored_preds: List[Tuple[float, int, PredicateEntry, int, int]] = []
        for pred in predicates:
            t_mask = active_mask & pred.truth_mask
            f_mask = active_mask & (~pred.truth_mask)
            if t_mask == 0 or f_mask == 0:
                continue
            ht = self._multi_label_entropy(t_mask, terms, n_traces)
            hf = self._multi_label_entropy(f_mask, terms, n_traces)
            ig = h_parent - (_popcount(t_mask) / n_active) * ht - (_popcount(f_mask) / n_active) * hf
            scored_preds.append((ig, -pred.complexity, pred, t_mask, f_mask))

        scored_preds.sort(key=lambda x: (-x[0], -x[1], len(x[2].expr)))

        for _, _, pred, t_mask, f_mask in scored_preds[: self.config.max_backtrack_branches]:
            then_node = self._learn_dt(t_mask, terms, predicates, n_traces, depth_left - 1)
            if then_node is None:
                continue
            else_node = self._learn_dt(f_mask, terms, predicates, n_traces, depth_left - 1)
            if else_node is None:
                continue
            return DTNode(pred_expr=pred.expr, then_branch=then_node, else_branch=else_node)

        return None

    def _tree_stats(self, node: DTNode) -> Tuple[int, int]:
        if node.is_leaf():
            return 0, 1
        assert node.then_branch is not None and node.else_branch is not None
        d1, b1 = self._tree_stats(node.then_branch)
        d2, b2 = self._tree_stats(node.else_branch)
        return 1 + max(d1, d2), b1 + b2

    def synthesize(
        self,
        fn_name: str,
        param_names: Sequence[str],
        worked_traces: Sequence[Dict[str, Any]],
        extra_constants: Optional[Dict[str, Any]] = None,
        seed_terms: Optional[Sequence[TermEntry]] = None,
        signature_override: Optional[str] = None,
    ) -> EUSolverResult:
        """Run full EUSolver Divide-and-Conquer Decision-Tree synthesis."""
        t0 = time.perf_counter()
        if not worked_traces:
            return EUSolverResult(False, None, [], 0, 0, 0, 0, 0, 0, 0.0)

        deadline = t0 + self.config.time_budget_s
        n_traces = len(worked_traces)
        full_mask = (1 << n_traces) - 1
        consts = dict(extra_constants or {})

        terms, terms_enumerated, eq_pruned = self._enumerate_terms(
            param_names=param_names,
            worked_traces=worked_traces,
            extra_constants=consts,
            seed_terms=seed_terms or (),
            deadline=deadline,
        )
        predicates = self._enumerate_predicates(
            param_names=param_names,
            worked_traces=worked_traces,
            extra_constants=consts,
        )

        root = self._learn_dt(
            active_mask=full_mask,
            terms=terms,
            predicates=predicates,
            n_traces=n_traces,
            depth_left=self.config.max_tree_depth,
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if root is None:
            return EUSolverResult(
                solved=False,
                python_code=None,
                body_stmts=[],
                tree_depth=0,
                branch_count=0,
                terms_enumerated=terms_enumerated,
                subset_terms_retained=len(terms),
                predicates_enumerated=len(predicates),
                eq_classes_pruned=eq_pruned,
                elapsed_ms=elapsed_ms,
            )

        body_stmts = root.to_python_stmts()
        sig_line = signature_override.strip() if signature_override else f"def {fn_name}({', '.join(param_names)}):"
        if not sig_line.endswith(":"):
            sig_line += ":"
        raw_src = sig_line + "\n" + "\n".join(f"    {st}" for st in body_stmts) + "\n"
        try:
            clean_code = ast.unparse(ast.parse(raw_src))
        except SyntaxError:
            clean_code = raw_src

        t_depth, b_count = self._tree_stats(root)
        return EUSolverResult(
            solved=True,
            python_code=clean_code,
            body_stmts=body_stmts,
            tree_depth=t_depth,
            branch_count=b_count,
            terms_enumerated=terms_enumerated,
            subset_terms_retained=len(terms),
            predicates_enumerated=len(predicates),
            eq_classes_pruned=eq_pruned,
            elapsed_ms=elapsed_ms,
        )
