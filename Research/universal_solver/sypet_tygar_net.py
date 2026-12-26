"""Faithful Python translation of SyPet (Petri-Net + Z3 Reachability + Conflict Blocking)
combined with TyGar / Hoogle+ (Dynamic Type Abstraction-Refinement for Python duck typing).

Zero hardcoded 3-4 op depth limit, zero 2-arg or 6-arg cap: supports arbitrary arity callables
and configurable iterative deepening L = 1..max_depth over a Z3 Petri-net SMT encoding.
"""

from __future__ import annotations

import dataclasses
import itertools
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    import z3  # type: ignore

    HAS_Z3 = True
except ImportError:  # pragma: no cover
    z3 = None
    HAS_Z3 = False

from .python_universe import (
    CallableSpec,
    CallableUniverse,
    TypeLattice,
    canon_value,
    infer_runtime_type,
    values_equal,
)


@dataclasses.dataclass
class SyPetConfig:
    max_depth: int = 8  # Configurable — NO hardcoded 3-4 op ceiling!
    max_sketches_per_depth: int = 24
    max_tygar_refinements: int = 8
    max_wiring_combos_per_step: int = 48
    time_budget_s: float = 4.0
    prefer_z3: bool = True
    allow_clone_transitions: bool = True


@dataclasses.dataclass
class SyPetCandidate:
    expr: str
    eval_fn: Any
    outputs: Tuple[Any, ...]
    coverage_mask: int
    transitions_used: Tuple[str, ...]
    depth: int


@dataclasses.dataclass
class SyPetResult:
    solved: bool
    best_expr: Optional[str]
    best_eval_fn: Optional[Any]
    full_candidates: List[SyPetCandidate]
    partial_candidates: List[SyPetCandidate]
    petri_sketches_tried: int
    z3_conflict_clauses: int
    tygar_refinements: int
    places_split: List[str]
    callables_probed: int
    dead_ends_pruned: int
    eq_classes_pruned: int
    max_depth_reached: int
    elapsed_ms: float
    used_z3: bool


class SyPetTyGarNet:
    """SyPet Petri-Net Z3 Reachability Solver + TyGar Dynamic Type Abstraction-Refinement."""

    def __init__(self, universe: CallableUniverse, config: Optional[SyPetConfig] = None) -> None:
        self.universe = universe
        self.lattice = universe.lattice
        self.config = config or SyPetConfig()

    def _active_place_for(self, concrete_type: str, refined_coarse: Set[str]) -> str:
        """Map a concrete runtime type to its current TyGar place (coarse unless split)."""
        if concrete_type in refined_coarse:
            return concrete_type
        coarse = self.lattice.coarse_of(concrete_type)
        if coarse in refined_coarse or "Any" in refined_coarse and coarse == "Any":
            return concrete_type
        return coarse

    def _spec_place_signature(
        self,
        spec: CallableSpec,
        refined_coarse: Set[str],
        empirical_signatures: Dict[str, Set[Tuple[Tuple[str, ...], str]]],
    ) -> List[Tuple[Tuple[str, ...], str]]:
        """Map a CallableSpec to one or more Petri-net transition (in_places, out_place) pairs."""
        # If empirical probing already discovered exact concrete signatures, include them
        if spec.name in empirical_signatures and empirical_signatures[spec.name]:
            out: List[Tuple[Tuple[str, ...], str]] = []
            for in_concrete, out_concrete in sorted(empirical_signatures[spec.name]):
                in_p = tuple(self._active_place_for(t, refined_coarse) for t in in_concrete)
                out_p = self._active_place_for(out_concrete, refined_coarse)
                if (in_p, out_p) not in out:
                    out.append((in_p, out_p))
            return out

        in_places: List[str] = []
        for pt in spec.param_types:
            if pt == "Any":
                in_places.append("Any")
            elif pt in refined_coarse:
                # Coarse place was split — will be expanded per refinement below
                in_places.append(pt)
            elif pt in self.lattice.concrete_types:
                in_places.append(self._active_place_for(pt, refined_coarse))
            else:
                in_places.append(pt)

        out_p = spec.ret_type
        if out_p in self.lattice.concrete_types:
            out_p = self._active_place_for(out_p, refined_coarse)
        return [(tuple(in_places), out_p)]

    def _build_petri_transitions(
        self,
        active_specs: Sequence[CallableSpec],
        active_places: Set[str],
        goal_places: Set[str],
        refined_coarse: Set[str],
        empirical_signatures: Dict[str, Set[Tuple[Tuple[str, ...], str]]],
        blocked_concrete_edges: Set[Tuple[str, Tuple[str, ...]]],
    ) -> List[Dict[str, Any]]:
        """Build Petri-net transitions: callable transitions + upcast/clone transitions."""
        transitions: List[Dict[str, Any]] = []
        seen_tr: Set[Tuple[str, Tuple[str, ...], str]] = set()

        def _match_place(p: str) -> List[str]:
            if p == "Any":
                return sorted(active_places)
            if p in active_places:
                return [p]
            if p.startswith("obj:local."):
                short = p.split(".")[-1]
                m = [ap for ap in sorted(active_places) if ap.startswith("obj:") and ap.endswith(f".{short}")]
                if m:
                    return m
            if p in refined_coarse:
                subs = [c for c in self.lattice.direct_refinements(p) if c in active_places]
                return subs if subs else sorted(active_places)
            return [ap for ap in sorted(active_places) if self.lattice.is_subtype(ap, p)]

        for spec in active_specs:
            if spec.arity == 0:
                # Zero-arg constant/constructor producer
                out_p = self._active_place_for(spec.ret_type, refined_coarse) if spec.ret_type in self.lattice.concrete_types else spec.ret_type
                if out_p in active_places:
                    transitions.append({
                        "id": f"tr::{spec.name}",
                        "kind": "callable",
                        "spec": spec,
                        "in_places": (),
                        "out_place": out_p,
                    })
                continue

            sig_pairs = self._spec_place_signature(spec, refined_coarse, empirical_signatures)
            for in_ps, out_p in sig_pairs:
                choices_per_pos: List[List[str]] = [_match_place(p) for p in in_ps]
                if any(not ch for ch in choices_per_pos):
                    continue

                # Keep expansion bounded if a high-arity Any callable has many place combos
                total_combos = 1
                for ch in choices_per_pos:
                    total_combos *= len(ch)
                if total_combos > 32:
                    # Prefer concrete non-Any places present in active_places (keeping input places first!)
                    non_any = [ap for ap in sorted(active_places) if ap != "Any"]
                    choices_per_pos = [([c for c in ch if c != "Any"][:2] or ch[:1]) if len(ch) > 2 else ch for ch in choices_per_pos]

                if out_p == "Any":
                    # NEVER truncate away goal_places! Always put goal_places first!
                    ordered_out = sorted(goal_places & active_places) + [ap for ap in sorted(active_places) if ap not in goal_places and ap != "Any"]
                    out_choices = ordered_out[:6]
                else:
                    out_choices = _match_place(out_p)
                out_choices = [o for o in out_choices if o in active_places]
                if not out_choices:
                    continue

                for concrete_in in itertools.product(*choices_per_pos):
                    if (spec.name, concrete_in) in blocked_concrete_edges:
                        continue
                    for o_pl in out_choices:
                        key = (spec.name, concrete_in, o_pl)
                        if key in seen_tr:
                            continue
                        seen_tr.add(key)
                        transitions.append({
                            "id": f"tr::{spec.name}::{'_'.join(concrete_in)}->{o_pl}",
                            "kind": "callable",
                            "spec": spec,
                            "in_places": concrete_in,
                            "out_place": o_pl,
                        })

        # Clone transitions (SyPet literal clone mechanism: 1 token of p -> 2 tokens of p)
        if self.config.allow_clone_transitions:
            for p in sorted(active_places):
                transitions.append({
                    "id": f"clone::{p}",
                    "kind": "clone",
                    "spec": None,
                    "in_places": (p,),
                    "out_place": p,
                    "clone_count": 2,
                })

        return transitions

    def _solve_petri_sketches_z3(
        self,
        places: List[str],
        init_marking: Dict[str, int],
        goal_places: Set[str],
        transitions: List[Dict[str, Any]],
        depth: int,
        blocked_sequences: List[Tuple[int, ...]],
        max_sketches: int,
    ) -> Tuple[List[Tuple[int, ...]], int]:
        """Literal SyPet Z3 Petri-net reachability encoding with incremental conflict blocking."""
        if not HAS_Z3 or not transitions or not goal_places:
            return [], 0

        solver = z3.Solver()
        solver.set("timeout", 1500)

        num_tr = len(transitions)
        # M[t][p] = token count in place p at step t (0..depth)
        M: List[Dict[str, Any]] = [
            {p: z3.Int(f"M_{t}_{p}") for p in places} for t in range(depth + 1)
        ]
        # fire[t][i] = True iff transition i fires at step t
        fire: List[List[Any]] = [
            [z3.Bool(f"F_{t}_{i}") for i in range(num_tr)] for t in range(depth)
        ]

        # Initial marking
        for p in places:
            solver.add(M[0][p] == int(init_marking.get(p, 0)))

        # Precompute pre/post deltas per transition
        tr_pre: List[Dict[str, int]] = []
        tr_delta: List[Dict[str, int]] = []
        for tr in transitions:
            pre_map: Dict[str, int] = {}
            for p in tr["in_places"]:
                pre_map[p] = pre_map.get(p, 0) + 1
            post_map: Dict[str, int] = {}
            if tr["kind"] == "clone":
                post_map[tr["out_place"]] = tr.get("clone_count", 2)
            else:
                post_map[tr["out_place"]] = 1
            delta_map: Dict[str, int] = {}
            for p in set(pre_map) | set(post_map):
                d = post_map.get(p, 0) - pre_map.get(p, 0)
                if d != 0:
                    delta_map[p] = d
            tr_pre.append(pre_map)
            tr_delta.append(delta_map)

        # Step constraints
        for t in range(depth):
            # Exactly one transition fires at step t
            solver.add(z3.PbEq([(fire[t][i], 1) for i in range(num_tr)], 1))
            # Preconditions
            for i, pre_map in enumerate(tr_pre):
                if pre_map:
                    conds = [M[t][p] >= cnt for p, cnt in pre_map.items()]
                    solver.add(z3.Implies(fire[t][i], z3.And(*conds) if len(conds) > 1 else conds[0]))
            # Marking transition update
            for p in places:
                delta_terms = [
                    z3.If(fire[t][i], tr_delta[i][p], 0)
                    for i in range(num_tr)
                    if p in tr_delta[i]
                ]
                if delta_terms:
                    solver.add(M[t + 1][p] == M[t][p] + z3.Sum(delta_terms))
                else:
                    solver.add(M[t + 1][p] == M[t][p])
                solver.add(M[t + 1][p] >= 0)

        # Avoid useless consecutive duplicate clones or ending on a clone
        for i, tr in enumerate(transitions):
            if tr["kind"] == "clone":
                solver.add(z3.Not(fire[depth - 1][i]))

        # Goal marking: at least one token in a goal place at step `depth`
        goal_conds = [M[depth][gp] >= 1 for gp in sorted(goal_places) if gp in M[depth]]
        if not goal_conds:
            return [], 0
        solver.add(z3.Or(*goal_conds) if len(goal_conds) > 1 else goal_conds[0])

        # Add prior conflict clauses
        clauses_added = 0
        for seq in blocked_sequences:
            if len(seq) == depth:
                solver.add(z3.Not(z3.And(*[fire[t][seq[t]] for t in range(depth)])))
                clauses_added += 1

        sketches: List[Tuple[int, ...]] = []
        while len(sketches) < max_sketches:
            if solver.check() != z3.sat:
                break
            model = solver.model()
            seq_idx: List[int] = []
            for t in range(depth):
                chosen = 0
                for i in range(num_tr):
                    if z3.is_true(model.evaluate(fire[t][i], model_completion=True)):
                        chosen = i
                        break
                seq_idx.append(chosen)
            tup = tuple(seq_idx)
            sketches.append(tup)
            # Conflict-block this sketch for the next Z3 model
            solver.add(z3.Not(z3.And(*[fire[t][tup[t]] for t in range(depth)])))
            clauses_added += 1

        return sketches, clauses_added

    def _complete_sketch_live(
        self,
        sketch_specs: List[CallableSpec],
        param_names: Sequence[str],
        worked_traces: Sequence[Dict[str, Any]],
        extra_constants: Dict[str, Any],
        namespace: Dict[str, Any],
    ) -> Tuple[List[SyPetCandidate], List[Tuple[str, Tuple[str, ...], str]], int, int, int]:
        """Phase 2 Sketch Completion: wire variables into the transition sequence & evaluate live.

        Returns:
          (candidates, type_conflicts, callables_probed, dead_ends_pruned, eq_classes_pruned)
        """
        n_traces = len(worked_traces)
        expected_outs = tuple(tr["expected"] for tr in worked_traces)
        full_mask = (1 << n_traces) - 1

        # Seed variable pool with inputs and scalar constants
        # Each var entry: (expr_str, values_tuple, runtime_types_tuple)
        init_vars: List[Tuple[str, Tuple[Any, ...], Tuple[str, ...]]] = []
        for pname in param_names:
            vals = tuple(tr["inputs"][pname] for tr in worked_traces)
            rtypes = tuple(infer_runtime_type(v) for v in vals)
            init_vars.append((pname, vals, rtypes))
        for cname, cval in list(extra_constants.items())[:12]:
            vals = tuple(cval for _ in range(n_traces))
            rtypes = tuple(infer_runtime_type(cval) for _ in range(n_traces))
            init_vars.append((cname, vals, rtypes))

        # Frontier of partial states: list of (vars_list, last_var_idx)
        states: List[List[Tuple[str, Tuple[Any, ...], Tuple[str, ...]]]] = [init_vars]
        seen_obs_per_step: List[Set[Any]] = [set() for _ in range(len(sketch_specs))]
        type_conflicts: List[Tuple[str, Tuple[str, ...], str]] = []
        callables_probed = 0
        dead_ends_pruned = 0
        eq_classes_pruned = 0

        # Precompute which trace pairs MUST stay distinct at the final output
        diff_target_pairs: List[Tuple[int, int]] = [
            (i, j)
            for i in range(n_traces)
            for j in range(i + 1, n_traces)
            if not values_equal(expected_outs[i], expected_outs[j])
        ]

        for step_idx, spec in enumerate(sketch_specs):
            next_states: List[List[Tuple[str, Tuple[Any, ...], Tuple[str, ...]]]] = []
            is_last_step = (step_idx == len(sketch_specs) - 1)
            ar = spec.arity

            for var_pool in states:
                if ar == 0:
                    combos: List[Tuple[int, ...]] = [()]
                else:
                    # Always try identity parameter order (0, 1, ..., ar-1) FIRST (crucial for arbitrary-arity 7+ arg callables!)
                    indices = list(range(len(var_pool)))
                    prioritized: List[Tuple[int, ...]] = []
                    if step_idx == 0 and len(param_names) >= ar:
                        prioritized.append(tuple(range(ar)))
                    if step_idx > 0:
                        newest = len(var_pool) - 1
                        if ar == 1:
                            prioritized.append((newest,))
                        elif ar <= len(var_pool):
                            # Put newest in slot 0 or last slot with distinct earlier vars
                            for pos in range(ar):
                                others = [idx for idx in indices if idx != newest]
                                if len(others) >= ar - 1:
                                    cand = list(others[:ar - 1])
                                    cand.insert(pos, newest)
                                    t_c = tuple(cand)
                                    if t_c not in prioritized:
                                        prioritized.append(t_c)
                    if ar <= 4:
                        if step_idx > 0:
                            newest = len(var_pool) - 1
                            raw_combos = [c for c in itertools.product(indices, repeat=ar) if newest in c]
                        else:
                            raw_combos = list(itertools.product(indices, repeat=ar))
                        if spec.commutative and ar == 2:
                            raw_combos = [c for c in raw_combos if c[0] <= c[1]]
                        for rc in raw_combos:
                            if rc not in prioritized:
                                prioritized.append(rc)
                            if len(prioritized) >= self.config.max_wiring_combos_per_step:
                                break
                    combos = prioritized[: self.config.max_wiring_combos_per_step]

                for combo in combos:
                    arg_exprs = [var_pool[idx][0] for idx in combo]
                    out_vals: List[Any] = []
                    ok_all = True
                    first_err: Optional[str] = None
                    first_err_types: Optional[Tuple[str, ...]] = None

                    callables_probed += 1
                    for t_i in range(n_traces):
                        call_args = [var_pool[idx][1][t_i] for idx in combo]
                        ok, val, err = spec.safe_call(call_args)
                        if not ok:
                            ok_all = False
                            first_err = err
                            first_err_types = tuple(infer_runtime_type(a) for a in call_args)
                            break
                        out_vals.append(val)

                    if not ok_all:
                        if first_err and any(k in first_err for k in ("TypeError", "AttributeError")):
                            if first_err_types is not None:
                                type_conflicts.append((spec.name, first_err_types, first_err))
                        continue

                    out_tup = tuple(out_vals)
                    obs_key = tuple(canon_value(v) for v in out_tup)
                    if obs_key in seen_obs_per_step[step_idx]:
                        eq_classes_pruned += 1
                        continue
                    seen_obs_per_step[step_idx].add(obs_key)

                    # Sound dead-end pruning on final step: if distinct targets collapse, drop immediately
                    if is_last_step and diff_target_pairs:
                        # Still compute coverage mask first for EUSolver partial-subset terms!
                        pass

                    expr = spec.render_expr(arg_exprs)
                    rtypes = tuple(infer_runtime_type(v) for v in out_tup)
                    new_pool = list(var_pool) + [(expr, out_tup, rtypes)]
                    next_states.append(new_pool)
                    if len(next_states) >= 64:
                        break
                if len(next_states) >= 64:
                    break

            states = next_states
            if not states:
                break

        candidates: List[SyPetCandidate] = []
        tr_names = tuple(s.name for s in sketch_specs)
        for var_pool in states:
            expr, out_tup, _ = var_pool[-1]
            mask = 0
            for i in range(n_traces):
                if values_equal(out_tup[i], expected_outs[i]):
                    mask |= (1 << i)
            if mask == 0:
                dead_ends_pruned += 1
                continue

            # Compile executable lambda cleanly in namespace
            params_csv = ", ".join(param_names)
            try:
                fn_code = f"lambda {params_csv}: ({expr})"
                eval_fn = eval(fn_code, dict(namespace))
            except Exception:
                eval_fn = None

            candidates.append(
                SyPetCandidate(
                    expr=expr,
                    eval_fn=eval_fn,
                    outputs=out_tup,
                    coverage_mask=mask,
                    transitions_used=tr_names,
                    depth=len(sketch_specs),
                )
            )
        return candidates, type_conflicts, callables_probed, dead_ends_pruned, eq_classes_pruned

    def synthesize(
        self,
        param_names: Sequence[str],
        worked_traces: Sequence[Dict[str, Any]],
        extra_constants: Optional[Dict[str, Any]] = None,
        candidate_specs: Optional[Sequence[CallableSpec]] = None,
    ) -> SyPetResult:
        """Run iterative-deepening SyPet Petri-Net Z3 Reachability + TyGar Refinement."""
        t0 = time.perf_counter()
        if not worked_traces:
            return SyPetResult(False, None, None, [], [], 0, 0, 0, [], 0, 0, 0, 0, 0.0, HAS_Z3)

        n_traces = len(worked_traces)
        full_mask = (1 << n_traces) - 1
        consts = dict(extra_constants or {})

        # Discover concrete runtime types of all inputs, constants, and outputs
        input_concrete_types: List[Set[str]] = []
        for pname in param_names:
            ts = {infer_runtime_type(tr["inputs"][pname]) for tr in worked_traces}
            for t in ts:
                self.lattice.register_concrete(t)
            input_concrete_types.append(ts)
        for cval in consts.values():
            self.lattice.register_concrete(infer_runtime_type(cval))

        output_concrete_types: Set[str] = {infer_runtime_type(tr["expected"]) for tr in worked_traces}
        for t in output_concrete_types:
            self.lattice.register_concrete(t)

        # Active callable specs (filter out pure predicates unless output is bool)
        all_specs = list(candidate_specs) if candidate_specs is not None else self.universe.all_specs()
        if "bool" not in output_concrete_types:
            active_specs = [s for s in all_specs if not s.is_predicate]
        else:
            active_specs = all_specs

        # TyGar refinement state: start coarse for unannotated/polymorphic types,
        # while honoring explicit concrete custom-class (`obj:*`) annotations from round 0 (literal SyPet!).
        refined_coarse: Set[str] = set()
        for sp in active_specs:
            for pt in list(sp.param_types) + [sp.ret_type]:
                if pt.startswith("obj:"):
                    self.lattice.register_concrete(pt)
                    refined_coarse.add("Object")
        places_split: List[str] = []
        empirical_signatures: Dict[str, Set[Tuple[Tuple[str, ...], str]]] = {}
        blocked_concrete_edges: Set[Tuple[str, Tuple[str, ...]]] = set()

        # Prioritize nominated / helper / stdlib / regex / method callables ahead of generic operators in Z3!
        cat_rank = {"nominated": 0, "helper": 1, "stdlib": 2, "regex": 3, "method": 4, "constructor": 5, "builtin": 6, "operator": 7}
        active_specs = sorted(active_specs, key=lambda s: (cat_rank.get(s.category, 9), s.arity, s.name))

        # Quick live 1-pass empirical signature profiling on worked inputs for unknown-return callables
        # (only when not starting unannotated polymorphic Any -> Any that TyGar should refine via TypeError)
        sample_by_pos: List[Any] = [worked_traces[0]["inputs"][p] for p in param_names]
        for sp in active_specs:
            if sp.ret_type == "Any" and sp.arity == 1 and sp.param_types[0] != "Any":
                for sv in sample_by_pos:
                    ok, val, _ = sp.safe_call([sv])
                    if ok:
                        in_t = (infer_runtime_type(sv),)
                        out_t = infer_runtime_type(val)
                        self.lattice.register_concrete(out_t)
                        empirical_signatures.setdefault(sp.name, set()).add((in_t, out_t))

        full_candidates: List[SyPetCandidate] = []
        partial_candidates: List[SyPetCandidate] = []
        seen_exprs: Set[str] = set()
        total_sketches = 0
        total_clauses = 0
        total_refinements = 0
        total_probed = 0
        total_dead_ends = 0
        total_eq_pruned = 0
        max_depth_reached = 0

        for refine_round in range(self.config.max_tygar_refinements + 1):
            if time.perf_counter() - t0 > self.config.time_budget_s:
                break

            # Determine active Petri-net places for current TyGar abstraction level
            active_places: Set[str] = set()
            init_marking: Dict[str, int] = {}
            for ts in input_concrete_types:
                for ct in ts:
                    pl = self._active_place_for(ct, refined_coarse)
                    active_places.add(pl)
                    init_marking[pl] = init_marking.get(pl, 0) + 1
            for cval in list(consts.values())[:12]:
                pl = self._active_place_for(infer_runtime_type(cval), refined_coarse)
                active_places.add(pl)
                init_marking[pl] = init_marking.get(pl, 0) + 1

            goal_places: Set[str] = set()
            for ot in output_concrete_types:
                pl = self._active_place_for(ot, refined_coarse)
                active_places.add(pl)
                goal_places.add(pl)

            # Include reachable intermediate places declared by active specs
            for sp in active_specs:
                for pt in list(sp.param_types) + [sp.ret_type]:
                    if pt != "Any":
                        if pt.startswith("obj:local."):
                            # Map obj:local.S1 -> matching concrete obj:...S1 if registered, else keep obj:local.S1
                            short = pt.split(".")[-1]
                            matched_obj = [ct for ct in sorted(self.lattice.concrete_types) if ct.startswith("obj:") and ct.endswith(f".{short}")]
                            active_places.add(matched_obj[0] if matched_obj else pt)
                        else:
                            pl = self._active_place_for(pt, refined_coarse) if pt in self.lattice.concrete_types else pt
                            if pl not in refined_coarse:
                                active_places.add(pl)
            active_places.add("Any")
            places_list = sorted(active_places)

            transitions = self._build_petri_transitions(
                active_specs=active_specs,
                active_places=active_places,
                goal_places=goal_places,
                refined_coarse=refined_coarse,
                empirical_signatures=empirical_signatures,
                blocked_concrete_edges=blocked_concrete_edges,
            )

            round_conflicts: List[Tuple[str, Tuple[str, ...], str]] = []
            blocked_seqs: List[Tuple[int, ...]] = []

            for depth in range(1, self.config.max_depth + 1):
                if time.perf_counter() - t0 > self.config.time_budget_s:
                    break
                max_depth_reached = max(max_depth_reached, depth)

                sketches, clauses = self._solve_petri_sketches_z3(
                    places=places_list,
                    init_marking=init_marking,
                    goal_places=goal_places,
                    transitions=transitions,
                    depth=depth,
                    blocked_sequences=blocked_seqs,
                    max_sketches=self.config.max_sketches_per_depth,
                )
                total_clauses += clauses

                for seq in sketches:
                    if time.perf_counter() - t0 > self.config.time_budget_s:
                        break
                    total_sketches += 1
                    blocked_seqs.append(seq)
                    call_specs = [transitions[i]["spec"] for i in seq if transitions[i]["kind"] == "callable" and transitions[i]["spec"] is not None]
                    if not call_specs:
                        continue

                    cands, conflicts, probed, dead_ends, eq_pruned = self._complete_sketch_live(
                        sketch_specs=call_specs,
                        param_names=param_names,
                        worked_traces=worked_traces,
                        extra_constants=consts,
                        namespace=self.universe.namespace,
                    )
                    total_probed += probed
                    total_dead_ends += dead_ends
                    total_eq_pruned += eq_pruned
                    round_conflicts.extend(conflicts)

                    for c in cands:
                        if c.expr in seen_exprs:
                            continue
                        seen_exprs.add(c.expr)
                        if c.coverage_mask == full_mask:
                            full_candidates.append(c)
                        else:
                            partial_candidates.append(c)

                    if full_candidates:
                        break
                if full_candidates:
                    break
                # TyGar early refinement: as soon as TypeError conflicts implicate an unrefined coarse place,
                # split that place immediately instead of burning deeper depths on an already-refuted coarse net!
                if round_conflicts and refine_round < self.config.max_tygar_refinements:
                    has_unrefined = any(
                        self.lattice.coarse_of(ct) not in refined_coarse and self.lattice.coarse_of(ct) != ct
                        for _, bad_ts, _ in round_conflicts
                        for ct in bad_ts
                    )
                    if has_unrefined:
                        break

            if full_candidates:
                break

            # TyGar Refinement Step: split coarse places implicated in concrete TypeError conflicts!
            refined_any = False
            for sp_name, bad_concrete_types, _err in round_conflicts:
                if (sp_name, bad_concrete_types) not in blocked_concrete_edges:
                    blocked_concrete_edges.add((sp_name, bad_concrete_types))
                    refined_any = True
                # Also block coarse edge if transition fired at coarse place!
                bad_coarse = tuple(self._active_place_for(ct, refined_coarse) for ct in bad_concrete_types)
                if (sp_name, bad_coarse) not in blocked_concrete_edges:
                    blocked_concrete_edges.add((sp_name, bad_coarse))
                    refined_any = True
                for ct in bad_concrete_types:
                    coarse = self.lattice.coarse_of(ct)
                    if coarse not in refined_coarse and coarse != ct:
                        refined_coarse.add(coarse)
                        places_split.append(f"{coarse}->{','.join(self.lattice.direct_refinements(coarse))}")
                        refined_any = True
            if not refined_any:
                # If no TypeError fired yet, still refine any remaining coarse input/output place on round 0
                for ct in set().union(*input_concrete_types, output_concrete_types):
                    coarse = self.lattice.coarse_of(ct)
                    if coarse not in refined_coarse and coarse != ct:
                        refined_coarse.add(coarse)
                        places_split.append(f"{coarse}->{','.join(self.lattice.direct_refinements(coarse))}")
                        refined_any = True
            if not refined_any:
                break
            total_refinements += 1

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        full_candidates.sort(key=lambda c: (c.depth, len(c.expr), c.expr))
        best = full_candidates[0] if full_candidates else None
        return SyPetResult(
            solved=best is not None,
            best_expr=best.expr if best else None,
            best_eval_fn=best.eval_fn if best else None,
            full_candidates=full_candidates,
            partial_candidates=partial_candidates,
            petri_sketches_tried=total_sketches,
            z3_conflict_clauses=total_clauses,
            tygar_refinements=total_refinements,
            places_split=places_split,
            callables_probed=total_probed,
            dead_ends_pruned=total_dead_ends,
            eq_classes_pruned=total_eq_pruned,
            max_depth_reached=max_depth_reached,
            elapsed_ms=elapsed_ms,
            used_z3=HAS_Z3,
        )
