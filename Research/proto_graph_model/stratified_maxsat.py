"""Stratified MaxSAT belief revision over smooth stepping certainty stiffness weights (Z3)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from Research.proto_graph_model.active_rcg_circuit import (
        rung_band_from_certainty,
        stepping_certainty_continuum,
    )
except ImportError:
    from active_rcg_circuit import (  # type: ignore
        rung_band_from_certainty,
        stepping_certainty_continuum,
    )


@dataclass
class BeliefAtom:
    """A belief constraint tagged with continuous certainty u in [0, 1]."""

    belief_id: str
    formula: Any  # Z3 BoolRef
    certainty: float
    sacred: bool = False
    description: str = ""
    node_id: Optional[str] = None

    def __post_init__(self) -> None:
        self.certainty = max(0.0, min(1.0, float(self.certainty)))

    @property
    def is_hard(self) -> bool:
        return bool(self.sacred) or self.certainty >= 0.95

    @property
    def rung_band(self) -> int:
        return 0 if self.is_hard else rung_band_from_certainty(self.certainty)


@dataclass
class MaxSATRevisionResult:
    """Outcome of Stratified MaxSAT belief revision with minimal unsat-core explanations."""

    hard_consistent: bool
    surviving_belief_ids: List[str] = field(default_factory=list)
    retracted_belief_ids: List[str] = field(default_factory=list)
    retracted_node_ids: List[str] = field(default_factory=list)
    stiffness_weights: Dict[str, int] = field(default_factory=dict)
    total_penalty: int = 0
    unsat_cores: Dict[str, List[str]] = field(default_factory=dict)
    hard_unsat_core: List[str] = field(default_factory=list)
    model_assignments: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def continuous_stiffness_weight(
    u: float,
    alpha: float = 0.65,
    num_rungs: int = 4,
    base_scale: float = 10.0,
) -> int:
    """Map smooth stepping certainty f(u) to a strictly monotonic positive integer stiffness weight."""
    f_u = stepping_certainty_continuum(u, alpha=alpha, num_rungs=num_rungs)
    # Exponential scaling over f(u) guarantees higher-certainty bands strictly dominate
    # lower-certainty speculative clusters while remaining smooth and strictly increasing.
    return max(1, int(round(100.0 * (float(base_scale) ** (4.0 * f_u)))))


def _extract_minimal_unsat_core(
    z3_mod: Any,
    tracked_pairs: Sequence[Tuple[str, Any]],
    background_constraints: Sequence[Any] = (),
) -> List[str]:
    """Extract exact minimal unsat_core belief IDs via z3.Solver.assert_and_track."""
    solver = z3_mod.Solver()
    solver.set(unsat_core=True)
    for bg in background_constraints:
        solver.add(bg)
    tag_to_id: Dict[str, str] = {}
    for bid, formula in tracked_pairs:
        tag = z3_mod.Bool(f"__track__{bid}")
        tag_to_id[str(tag)] = bid
        solver.assert_and_track(formula, tag)
    if solver.check() == z3_mod.unsat:
        core = solver.unsat_core()
        return sorted(tag_to_id[str(c)] for c in core if str(c) in tag_to_id)
    return []


def solve_with_stratified_assumptions(
    beliefs: Sequence[BeliefAtom],
    background_constraints: Sequence[Any] = (),
    alpha: float = 0.65,
    num_rungs: int = 4,
) -> MaxSATRevisionResult:
    """Hard-pin Rung 0 observations and optimize smooth-continuum weighted soft beliefs via Z3."""
    import z3  # Imported lazily so host-side static imports never require local Z3.

    hard_beliefs = [b for b in beliefs if b.is_hard]
    soft_beliefs = [b for b in beliefs if not b.is_hard]

    # 1. Verify hard Rung-0 consistency first; extract hard unsat_core if inconsistent.
    hard_check = z3.Solver()
    for bg in background_constraints:
        hard_check.add(bg)
    for hb in hard_beliefs:
        hard_check.add(hb.formula)
    if hard_check.check() != z3.sat:
        hard_core = _extract_minimal_unsat_core(
            z3,
            [(hb.belief_id, hb.formula) for hb in hard_beliefs],
            background_constraints=background_constraints,
        )
        return MaxSATRevisionResult(
            hard_consistent=False,
            hard_unsat_core=hard_core,
        )

    # 2. Solve weighted MaxSAT via Z3 Optimize using continuous stiffness weights.
    opt = z3.Optimize()
    for bg in background_constraints:
        opt.add(bg)
    for hb in hard_beliefs:
        opt.add(hb.formula)

    weights: Dict[str, int] = {}
    soft_indicators: List[Tuple[BeliefAtom, Any, int]] = []
    for sb in soft_beliefs:
        w = continuous_stiffness_weight(sb.certainty, alpha=alpha, num_rungs=num_rungs)
        weights[sb.belief_id] = w
        ind = z3.Bool(f"__keep__{sb.belief_id}")
        opt.add(z3.Implies(ind, sb.formula))
        opt.add_soft(ind, weight=w, id="certainty_continuum")
        soft_indicators.append((sb, ind, w))

    status = opt.check()
    if status != z3.sat:
        return MaxSATRevisionResult(hard_consistent=False, stiffness_weights=weights)

    model = opt.model()
    surviving_ids: List[str] = [hb.belief_id for hb in hard_beliefs]
    retracted_ids: List[str] = []
    retracted_node_ids: List[str] = []
    total_penalty = 0

    for sb, ind, w in soft_indicators:
        kept_val = z3.is_true(model.evaluate(ind, model_completion=True))
        if kept_val:
            surviving_ids.append(sb.belief_id)
        else:
            retracted_ids.append(sb.belief_id)
            total_penalty += w
            if sb.node_id and sb.node_id not in retracted_node_ids:
                retracted_node_ids.append(sb.node_id)

    # 3. Extract minimal unsat_core conflict explanation for each retracted belief against survivors.
    belief_by_id = {b.belief_id: b for b in beliefs}
    surviving_pairs = [(bid, belief_by_id[bid].formula) for bid in surviving_ids]
    unsat_cores: Dict[str, List[str]] = {}
    for rbid in retracted_ids:
        rb = belief_by_id[rbid]
        core = _extract_minimal_unsat_core(
            z3,
            surviving_pairs + [(rb.belief_id, rb.formula)],
            background_constraints=background_constraints,
        )
        unsat_cores[rbid] = core

    model_assignments = {
        str(d.name()): str(model[d])
        for d in model.decls()
        if not str(d.name()).startswith("__keep__")
    }

    return MaxSATRevisionResult(
        hard_consistent=True,
        surviving_belief_ids=surviving_ids,
        retracted_belief_ids=retracted_ids,
        retracted_node_ids=retracted_node_ids,
        stiffness_weights=weights,
        total_penalty=total_penalty,
        unsat_cores=unsat_cores,
        model_assignments=model_assignments,
    )


def relax_rung2_structural_box(
    beliefs: Sequence[BeliefAtom],
    background_constraints: Sequence[Any] = (),
    relax_factor: float = 0.75,
) -> MaxSATRevisionResult:
    """Gently dampen Rung-2/3 structural assumptions along the smooth ramp and re-solve."""
    adjusted: List[BeliefAtom] = []
    for b in beliefs:
        if b.is_hard or b.rung_band <= 1:
            adjusted.append(b)
        else:
            adjusted.append(
                BeliefAtom(
                    belief_id=b.belief_id,
                    formula=b.formula,
                    certainty=max(0.05, round(b.certainty * float(relax_factor), 6)),
                    sacred=False,
                    description=b.description,
                    node_id=b.node_id,
                )
            )
    return solve_with_stratified_assumptions(adjusted, background_constraints=background_constraints)


def escalate_rung1_premise_reevaluation(
    beliefs: Sequence[BeliefAtom],
    background_constraints: Sequence[Any] = (),
) -> Dict[str, Any]:
    """Identify Rung-1 premises implicated in retracted cores when lower-rung relaxation fails."""
    res = solve_with_stratified_assumptions(beliefs, background_constraints=background_constraints)
    by_id = {b.belief_id: b for b in beliefs}
    implicated_rung1: List[str] = []
    for core in res.unsat_cores.values():
        for bid in core:
            b = by_id.get(bid)
            if b is not None and (not b.is_hard) and b.rung_band == 1 and bid not in implicated_rung1:
                implicated_rung1.append(bid)
    return {
        "revision_result": res.to_dict(),
        "implicated_rung1_belief_ids": implicated_rung1,
        "needs_rung1_reevaluation": bool(implicated_rung1),
    }
