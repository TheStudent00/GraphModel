"""1-to-1 Python translation of `edu/utexas/sypet/synthesis/sat4j/PetrinetEncoding.java` (1,244 lines, commit 82cbf47).

Preserves every upstream variable, constraint family, objective option, void-blocker relaxation,
Isil's theorem local maxToken bound, self-loop handling, frame axioms, domain heuristics,
model extraction (`saveModel`), and equivalence/sequence path blocking (`blockPath`).
"""

from __future__ import annotations

import itertools
from enum import Enum
from typing import TYPE_CHECKING, Dict, List, Optional, Set

from ...apt_pn import Flow, PetriNet, Place, Transition
from ..model.tuples import Pair, Trio
from .constraint import Constraint, ConstraintType, EncodingType
from .function_var import FunctionVar
from .place_var import PlaceVar
from .variable import Variable

if TYPE_CHECKING:
    from .solver import Solver


class Option(Enum):
    """Exact port of `PetrinetEncoding.Option`."""

    SAME_WEIGHT = "SAME_WEIGHT"
    YUEPENG_WEIGHT = "YUEPENG_WEIGHT"
    AT_LEAST_ONE = "AT_LEAST_ONE"
    NONE = "NONE"
    HARD_AT_LEAST_ONE = "HARD_AT_LEAST_ONE"


class PetrinetEncoding:
    """Exact port of `edu.utexas.sypet.synthesis.sat4j.PetrinetEncoding`."""

    Option = Option

    base_activity: int = 0
    max_activity: int = 100
    activity_decay: float = 0.95
    dynamic_activity: bool = False

    def __init__(
        self,
        p: PetriNet,
        init_place: List[Place],
        tgt: Place,
        allow_unused_inputs: bool = False,
    ) -> None:
        self.petrinet: PetriNet = p
        self.inits: List[Place] = list(init_place)
        self.goal: Place = tgt
        self.allow_unused_inputs: bool = bool(allow_unused_inputs)

        self.functionMap_vars: Dict[Pair[Transition, int], Variable] = {}
        self.placeMap_vars: Dict[Trio[Place, int, int], Variable] = {}

        self.problem_constraints: List[Constraint] = []
        self.conflict_constraints: List[Constraint] = []

        self.list_variables: List[Variable] = []
        self.list_fn_vars: List[FunctionVar] = []
        self.list_place_vars: List[PlaceVar] = []
        self.objective_function: Constraint = Constraint()
        self.objective_values: List[int] = []

        self.list_eq_fn_vars: List[FunctionVar] = []
        self.map_eq_fn_vars: Dict[Variable, FunctionVar] = {}
        self.map_eq_fn_activity: Dict[FunctionVar, int] = {}
        self.model_eq: List[FunctionVar] = []

        self.objective_id: int = 0
        self.index_var: int = 0
        self.maxTimeline: int = 0
        self.maxToken: int = 0

        self.clone_edges: List[str] = []
        self.clone_map: Dict[Place, int] = {}

        self.voidBlockerVariable: int = 0
        self.voidLimit: int = 0

        self.objectiveOption: Option = Option.AT_LEAST_ONE

    def setObjectiveOption(self, opt: Option) -> None:
        self.objectiveOption = opt

    def getObjectiveOption(self) -> Option:
        return self.objectiveOption

    def setBound(self, timeline: int, token_num: int) -> None:
        self.maxTimeline = int(timeline)
        self.maxToken = int(token_num)

    def build(self) -> None:
        self.createVariables()
        self.createConstraints()
        self.createObjectiveFunctions()

    def getClones(self) -> List[str]:
        return self.clone_edges

    def setClones(self, clones: Optional[List[str]]) -> None:
        self.clone_edges = list(clones) if clones is not None else []

    def getVoidBlocker(self) -> int:
        return self.voidBlockerVariable

    def setVoidBlocker(self, a: int) -> None:
        self.voidBlockerVariable = int(a)

    def getVoidLimit(self) -> int:
        return self.voidLimit

    def getTimeline(self) -> int:
        return self.maxTimeline

    def createVoidConstraint(self, k: int) -> Constraint:
        assert self.petrinet.containsNode("void")
        p = self.petrinet.getPlace("void")
        c = Constraint([], [], ConstraintType.LEQ, k, EncodingType.GOAL)
        for t in p.getPostset():
            pair = Pair(t, 0)
            if pair in self.functionMap_vars:
                fv = self.map_eq_fn_vars[self.functionMap_vars[pair]]
                c.addLiteral(fv, 1)

        void_blocker = PlaceVar(self.index_var, 0, p, k)
        self.index_var += 1
        self.list_variables.append(void_blocker)
        c.addLiteral(void_blocker, -(c.getSize() - k))

        self.voidBlockerVariable = self.index_var
        self.voidLimit = k

        self.problem_constraints.append(c)
        return c

    def createVariables(self) -> None:
        from ..path_finder import PathFinder

        # Create FunctionVar per transition (plus equivalence variable eq_fv).
        for t in self.petrinet.getTransitions():
            eq_fv = FunctionVar(self.index_var, -1, t)
            self.list_eq_fn_vars.append(eq_fv)
            self.list_variables.append(eq_fv)
            self.map_eq_fn_activity[eq_fv] = self.base_activity
            self.index_var += 1

            for tick in range(self.maxTimeline):
                fv = FunctionVar(self.index_var, tick, t)
                pair = Pair(t, tick)
                self.functionMap_vars[pair] = fv
                self.list_variables.append(fv)
                self.list_fn_vars.append(fv)
                self.map_eq_fn_vars[fv] = eq_fv
                self.index_var += 1

        # Create PlaceVar per place using Isil's theorem local maxToken bound.
        for p in self.petrinet.getPlaces():
            local_max = 0
            for outgoing in p.getPostsetEdges():
                w = outgoing.getWeight()
                if w > local_max:
                    local_max = w
            local_max += 2
            if local_max > self.maxToken:
                local_max = self.maxToken

            nb_clones = 0
            clone_ss = "sypet_clone_" + p.getId()
            for ss in self.clone_edges:
                if clone_ss == ss:
                    nb_clones += 1

            if nb_clones > 0:
                self.clone_map[p] = nb_clones

            if nb_clones + 2 > local_max:
                local_max = nb_clones + 2

            p.setMaxToken(local_max)

            if PathFinder.isHyper and (p not in self.inits):
                p.setMaxToken(2)

            for tick in range(self.maxTimeline):
                for token_num in range(p.getMaxToken()):
                    pv = PlaceVar(self.index_var, tick, p, token_num)
                    trio = Trio(p, tick, token_num)
                    self.placeMap_vars[trio] = pv
                    self.list_variables.append(pv)
                    self.list_place_vars.append(pv)
                    self.index_var += 1

    def createConstraints(self) -> None:
        # 1. Init marking at t_0.
        for p in self.petrinet.getPlaces():
            tick_start = 0
            for token_num in range(p.getMaxToken()):
                trio = Trio(p, tick_start, token_num)
                var = self.placeMap_vars[trio]
                constraint = [var]
                if p in self.inits:
                    init_token = 1 + self.clone_map.get(p, 0)
                    rhs = 1 if token_num == init_token else 0
                    self.problem_constraints.append(
                        Constraint(constraint, None, ConstraintType.EQ, rhs, EncodingType.INIT)
                    )
                else:
                    rhs = 1 if token_num == 0 else 0
                    self.problem_constraints.append(
                        Constraint(constraint, None, ConstraintType.EQ, rhs, EncodingType.INIT)
                    )

        # Goal marking at t_{maxTimeline - 1}.
        tick_stop = self.maxTimeline - 1
        for p in self.petrinet.getPlaces():
            if p.getId() == "void":
                continue
            if self.allow_unused_inputs:
                # Python optional/unused-parameter mode: require goal place to hold >= 1 token
                # without forcing unused parameter places to be drained to 0.
                if p == self.goal:
                    var0 = self.placeMap_vars[Trio(p, tick_stop, 0)]
                    self.problem_constraints.append(
                        Constraint([var0], None, ConstraintType.EQ, 0, EncodingType.GOAL)
                    )
                continue
            for token_num in range(p.getMaxToken()):
                trio = Trio(p, tick_stop, token_num)
                var = self.placeMap_vars[trio]
                constraint = [var]
                if p == self.goal:
                    rhs = 1 if token_num == 1 else 0
                else:
                    rhs = 1 if token_num == 0 else 0
                self.problem_constraints.append(
                    Constraint(constraint, None, ConstraintType.EQ, rhs, EncodingType.GOAL)
                )

        # Equivalence variables across timestamps: eq_fv <=> OR_tick fv(t, tick).
        for pos_eq, t in enumerate(self.petrinet.getTransitions()):
            eq_var = self.list_eq_fn_vars[pos_eq]
            constraint: List[Variable] = [eq_var]
            coefficients: List[int] = [-1]
            for tick in range(self.maxTimeline):
                fv = self.functionMap_vars[Pair(t, tick)]
                self.problem_constraints.append(
                    Constraint([fv, eq_var], [-1, 1], ConstraintType.GEQ, 0, EncodingType.INIT)
                )
                constraint.append(fv)
                coefficients.append(1)
            self.problem_constraints.append(
                Constraint(constraint, coefficients, ConstraintType.GEQ, 0, EncodingType.INIT)
            )

        # Fire at least one transition for each non-void input type (strict upstream mode).
        if not self.allow_unused_inputs:
            seen_inits: Set[Place] = set()
            for init_place in self.inits:
                if init_place.getId() == "void" or init_place in seen_inits:
                    continue
                seen_inits.add(init_place)
                constraint = []
                for t in init_place.getPostset():
                    for tick in range(self.maxTimeline):
                        constraint.append(self.functionMap_vars[Pair(t, tick)])
                self.problem_constraints.append(
                    Constraint(constraint, None, ConstraintType.GEQ, 1, EncodingType.INIT)
                )

        # Void constraints — increase max void-originating transitions on demand.
        if self.petrinet.containsNode("void"):
            self.createVoidConstraint(0)

        # Exactly one token count holds per place at every timestamp.
        for tick in range(self.maxTimeline):
            for p in self.petrinet.getPlaces():
                constraint = [
                    self.placeMap_vars[Trio(p, tick, token_num)]
                    for token_num in range(p.getMaxToken())
                ]
                self.problem_constraints.append(
                    Constraint(constraint, None, ConstraintType.EQ, 1, EncodingType.INIT)
                )

        # 2. Exactly one transition fires at each tick > 0 (0 transitions at tick 0).
        for tick in range(self.maxTimeline):
            constraint = [
                self.functionMap_vars[Pair(t, tick)] for t in self.petrinet.getTransitions()
            ]
            rhs = 0 if tick == 0 else 1
            self.problem_constraints.append(
                Constraint(constraint, None, ConstraintType.EQ, rhs, EncodingType.ONE_TRANSACTION)
            )

        # 3. Constraints for firing a transition.
        for t in self.petrinet.getTransitions():
            post_edges = list(t.getPostsetEdges())
            assert len(post_edges) == 1, f"Expected single post edge on {t}, got {post_edges}"
            post_edge = post_edges[0]
            post_weight = post_edge.getWeight()

            pre_edges = list(t.getPresetEdges())
            assert len(pre_edges) > 0, f"Transition {t} has empty preset"

            # 3a. Consume tokens from preset when t fires.
            for start_tick in range(self.maxTimeline - 1):
                next_tick = start_tick + 1
                fv = self.functionMap_vars[Pair(t, next_tick)]

                ranges_list: List[List[int]] = []
                map_index: Dict[int, Flow] = {}
                for idx, pre in enumerate(pre_edges):
                    min_token = pre.getWeight()
                    pre_place = pre.getPlace()
                    map_index[idx] = pre
                    ranges_list.append(list(range(min_token, pre_place.getMaxToken())))

                for product_item in itertools.product(*ranges_list):
                    base_constraint: List[Variable] = [fv]
                    base_coeffs: List[int] = [-1]
                    rhs = 0  # 1 - 1

                    for cursor, pos in enumerate(product_item):
                        pre = map_index[cursor]
                        pre_place = pre.getPlace()
                        pv_prev = self.placeMap_vars[Trio(pre_place, start_tick, pos)]
                        base_constraint.append(pv_prev)
                        base_coeffs.append(-1)
                        rhs -= 1

                    for cursor, pos in enumerate(product_item):
                        inner_constraint = list(base_constraint)
                        inner_coeffs = list(base_coeffs)
                        pre = map_index[cursor]
                        pre_place = pre.getPlace()
                        min_tokens = pre.getWeight()
                        assert pos >= min_tokens
                        post_tokens = pos - min_tokens
                        if self.hasLoop(pre, pre_place):
                            post_tokens = pos + (post_weight - min_tokens)
                        if post_tokens >= pre_place.getMaxToken():
                            continue
                        pv_post = self.placeMap_vars[Trio(pre_place, next_tick, post_tokens)]
                        inner_constraint.append(pv_post)
                        inner_coeffs.append(1)
                        self.problem_constraints.append(
                            Constraint(
                                inner_constraint,
                                inner_coeffs,
                                ConstraintType.GEQ,
                                rhs,
                                EncodingType.FIRE_TRANSACTION,
                            )
                        )

            # 3b. Produce tokens to postset when t fires.
            post_place = post_edge.getTarget()
            assert isinstance(post_place, Place)
            for start_tick in range(self.maxTimeline - 1):
                next_tick = start_tick + 1
                fv = self.functionMap_vars[Pair(t, next_tick)]

                ranges_list = []
                map_index = {}
                for idx, pre in enumerate(pre_edges):
                    min_token = pre.getWeight()
                    pre_place = pre.getPlace()
                    map_index[idx] = pre
                    ranges_list.append(list(range(min_token, pre_place.getMaxToken())))

                post_token_range = list(range(0, post_place.getMaxToken() - post_weight))
                ranges_list.append(post_token_range)
                map_index[len(pre_edges)] = post_edge

                for product_item in itertools.product(*ranges_list):
                    constraint = [fv]
                    coeffs = [-1]
                    rhs = 0
                    has_circle = False
                    for last_idx, pos in enumerate(product_item):
                        flow = map_index[last_idx]
                        pl = flow.getPlace()
                        if self.hasLoop(flow, pl):
                            has_circle = True
                            break
                        if last_idx == len(product_item) - 1:
                            pv_prev = self.placeMap_vars[Trio(pl, start_tick, pos)]
                            constraint.append(pv_prev)
                            coeffs.append(-1)
                            rhs -= 1
                            update_token = pos + post_weight
                            assert update_token < pl.getMaxToken()
                            pv_post = self.placeMap_vars[Trio(pl, next_tick, update_token)]
                            constraint.append(pv_post)
                            coeffs.append(1)
                            break
                        pv_prev = self.placeMap_vars[Trio(pl, start_tick, pos)]
                        constraint.append(pv_prev)
                        coeffs.append(-1)
                        rhs -= 1

                    if not has_circle:
                        self.problem_constraints.append(
                            Constraint(
                                constraint,
                                coeffs,
                                ConstraintType.GEQ,
                                rhs,
                                EncodingType.FIRE_TRANSACTION,
                            )
                        )

            # 3c. If preconditions do not hold, t cannot fire.
            for start_tick in range(self.maxTimeline - 1):
                next_tick = start_tick + 1
                fv = self.functionMap_vars[Pair(t, next_tick)]
                for pre in pre_edges:
                    min_token = pre.getWeight()
                    pre_place = pre.getPlace()
                    for token_num in range(min_token):
                        if token_num >= pre_place.getMaxToken():
                            continue
                        pv_curr = self.placeMap_vars[Trio(pre_place, start_tick, token_num)]
                        self.problem_constraints.append(
                            Constraint(
                                [fv, pv_curr],
                                [-1, -1],
                                ConstraintType.GEQ,
                                -1,
                                EncodingType.FIRE_TRANSACTION,
                            )
                        )

            # 3d. Do not fire t if postset would exceed maxToken - 1.
            tgt_place = next(iter(t.getPostset()))
            pre_weight_for_tgt = 0
            for pe in pre_edges:
                if pe.getPlace() == tgt_place:
                    pre_weight_for_tgt = pe.getWeight()
                    break
            net_gain = post_weight - pre_weight_for_tgt
            if net_gain > 0:
                for start_tick in range(self.maxTimeline - 1):
                    next_tick = start_tick + 1
                    fv = self.functionMap_vars[Pair(t, next_tick)]
                    low_bad = max(0, tgt_place.getMaxToken() - net_gain)
                    for bad_tok in range(low_bad, tgt_place.getMaxToken()):
                        pv_curr = self.placeMap_vars[Trio(tgt_place, start_tick, bad_tok)]
                        self.problem_constraints.append(
                            Constraint(
                                [fv, pv_curr],
                                [-1, -1],
                                ConstraintType.GEQ,
                                -1,
                                EncodingType.FIRE_TRANSACTION,
                            )
                        )

        # 4. Frame axioms per place: if no adjacent transition fires, token count stays identical.
        for p in self.petrinet.getPlaces():
            incoming_transitions = list(dict.fromkeys(list(p.getPreset()) + list(p.getPostset())))
            if not incoming_transitions:
                continue
            for token_num in range(p.getMaxToken()):
                for start_tick in range(self.maxTimeline - 1):
                    next_tick = start_tick + 1
                    constraint = []
                    coeffs = []
                    for inc in incoming_transitions:
                        constraint.append(self.functionMap_vars[Pair(inc, next_tick)])
                        coeffs.append(1)
                    pv_curr = self.placeMap_vars[Trio(p, start_tick, token_num)]
                    pv_next = self.placeMap_vars[Trio(p, next_tick, token_num)]
                    constraint.append(pv_curr)
                    coeffs.append(-1)
                    constraint.append(pv_next)
                    coeffs.append(1)
                    self.problem_constraints.append(
                        Constraint(
                            constraint,
                            coeffs,
                            ConstraintType.GEQ,
                            0,
                            EncodingType.FRAME_AXIOMS,
                        )
                    )

    def forceTransition(self, t: Transition) -> None:
        c = Constraint([], [], ConstraintType.EQ, 1, EncodingType.GOAL)
        fv = self.map_eq_fn_vars[self.functionMap_vars[Pair(t, 0)]]
        c.addLiteral(fv, 1)
        self.problem_constraints.append(c)

    def createObjectiveFunctions(self) -> None:
        self.objective_function.getCoefficients().clear()
        self.objective_function.getLiterals().clear()

        opt = self.objectiveOption
        c = Constraint([], [], ConstraintType.GEQ, 1, EncodingType.GOAL)

        for fv in self.list_eq_fn_vars:
            if fv not in self.map_eq_fn_activity:
                continue
            act = self.map_eq_fn_activity[fv]
            if act != 0:
                if opt == Option.SAME_WEIGHT:
                    self.objective_function.addLiteral(fv, -1)
                elif opt == Option.YUEPENG_WEIGHT:
                    self.objective_function.addLiteral(fv, act)
                elif opt in (Option.AT_LEAST_ONE, Option.HARD_AT_LEAST_ONE):
                    c.addLiteral(fv, 1)

        if opt in (Option.AT_LEAST_ONE, Option.SAME_WEIGHT):
            eq_obj = FunctionVar(self.index_var, -1, None)
            self.index_var += 1
            self.list_variables.append(eq_obj)
            c.addLiteral(eq_obj, 1)
            self.problem_constraints.append(c)
            self.objective_function.addLiteral(eq_obj, 100)

        if opt == Option.YUEPENG_WEIGHT:
            eq_obj = FunctionVar(self.index_var, -1, None)
            self.index_var += 1
            self.list_variables.append(eq_obj)
            c.addLiteral(eq_obj, 1)
            self.problem_constraints.append(c)
            self.objective_function.addLiteral(eq_obj, 1000)

        if opt == Option.HARD_AT_LEAST_ONE:
            self.problem_constraints.append(c)

        if opt != Option.NONE:
            if self.petrinet.containsPlace("void"):
                void_p = self.petrinet.getPlace("void")

                void_postset = Constraint([], [], ConstraintType.LEQ, 0, EncodingType.INIT)
                for t in void_p.getPostset():
                    pair = Pair(t, 0)
                    if pair not in self.functionMap_vars:
                        continue
                    fv = self.map_eq_fn_vars[self.functionMap_vars[pair]]
                    void_postset.addLiteral(fv, 1)
                if void_postset.getSize() > 0:
                    eq_vp = FunctionVar(self.index_var, -1, None)
                    self.index_var += 1
                    self.list_variables.append(eq_vp)
                    void_postset.addLiteral(eq_vp, -void_postset.getSize())
                    self.problem_constraints.append(void_postset)
                    self.objective_function.addLiteral(eq_vp, 1)

                void_preset = Constraint([], [], ConstraintType.LEQ, 0, EncodingType.INIT)
                for t in void_p.getPreset():
                    pair = Pair(t, 0)
                    if pair not in self.functionMap_vars:
                        continue
                    fv = self.map_eq_fn_vars[self.functionMap_vars[pair]]
                    void_preset.addLiteral(fv, 1)
                if void_preset.getSize() > 0:
                    eq_vpre = FunctionVar(self.index_var, -1, None)
                    self.index_var += 1
                    self.list_variables.append(eq_vpre)
                    void_preset.addLiteral(eq_vpre, -void_preset.getSize())
                    self.problem_constraints.append(void_preset)
                    self.objective_function.addLiteral(eq_vpre, 1)

            # Do not prefer clone transitions
            clone_ctr = Constraint([], [], ConstraintType.LEQ, 0, EncodingType.INIT)
            for t in self.petrinet.getTransitions():
                if t.getId().startswith("sypet_clone_"):
                    pair = Pair(t, 0)
                    fv = self.map_eq_fn_vars[self.functionMap_vars[pair]]
                    clone_ctr.addLiteral(fv, 1)
            if clone_ctr.getSize() > 0:
                eq_clone = FunctionVar(self.index_var, -1, None)
                self.index_var += 1
                self.list_variables.append(eq_clone)
                clone_ctr.addLiteral(eq_clone, -clone_ctr.getSize())
                self.problem_constraints.append(clone_ctr)
                self.objective_function.addLiteral(eq_clone, 1)

            self.domainHeuristics()

    def domainHeuristics(self) -> None:
        # Exact port of PetrinetEncoding.java lines 966-1042
        between_transitions = [
            tt for tt in self.petrinet.getTransitions() if "Between" in tt.getId()
        ]
        if between_transitions:
            dom = Constraint([], [], ConstraintType.GEQ, 1)
            for tt in between_transitions:
                vart = self.map_eq_fn_vars[self.functionMap_vars[Pair(tt, 0)]]
                dom.addLiteral(vart, 1)
            eqdom = FunctionVar(self.index_var, -1, None)
            self.index_var += 1
            self.list_variables.append(eqdom)
            dom.addLiteral(eqdom, dom.getSize())
            self.problem_constraints.append(dom)
            self.objective_function.addLiteral(eqdom, 10)

        for init_place in self.inits:
            if init_place.getId() in ("java.awt.geom.Point2D", "java.awt.Point"):
                getters: List[Variable] = []
                for t in init_place.getPostset():
                    if "getX" not in t.getId() and "getY" not in t.getId():
                        continue
                    getters.append(self.map_eq_fn_vars[self.functionMap_vars[Pair(t, 0)]])
                if getters:
                    eq_p2d = FunctionVar(self.index_var, -1, None)
                    self.index_var += 1
                    self.list_variables.append(eq_p2d)
                    ato = Constraint([], [], ConstraintType.GEQ, 1)
                    for i, gi in enumerate(getters):
                        ato.addLiteral(gi, 1)
                        for j, gj in enumerate(getters):
                            if i == j:
                                continue
                            req = Constraint([gi, gj, eq_p2d], [-1, 1, 1], ConstraintType.GEQ, 0)
                            self.problem_constraints.append(req)
                            leq = Constraint([gi, gj, eq_p2d], [1, -1, 1], ConstraintType.GEQ, 0)
                            self.problem_constraints.append(leq)
                    ato.addLiteral(eq_p2d, 1)
                    self.problem_constraints.append(ato)
                    self.objective_function.addLiteral(eq_p2d, 100)

    def getObjectiveValues(self) -> List[int]:
        return self.objective_values

    def setObjectiveId(self, objective_id: int) -> None:
        self.objective_id = int(objective_id)

    def getConflictConstraints(self) -> List[Constraint]:
        return self.conflict_constraints

    def nVars(self) -> int:
        return len(self.list_variables)

    def getVariables(self) -> List[Variable]:
        return self.list_variables

    def nConstraints(self) -> int:
        return len(self.problem_constraints)

    def getConstraints(self) -> List[Constraint]:
        return self.problem_constraints

    def getObjectiveFunctions(self) -> Constraint:
        return self.objective_function

    def getObjectiveId(self) -> int:
        return self.objective_id

    def hasLoop(self, e: Flow, p: Place) -> bool:
        t = e.getTransition()
        if len(t.getPostsetEdges()) < 1:
            return False
        assert len(t.getPostset()) == 1
        src_nodes = t.getPresetNodes()
        post_place = next(iter(t.getPostset()))
        return (p in src_nodes) and (p == post_place)

    def saveModel(self, solver: "Solver") -> List[str]:
        picked: List[FunctionVar] = []
        model = solver.getModel()
        for var in self.list_fn_vars:
            if var.getSolverId() < len(model) and model[var.getSolverId()]:
                picked.append(var)
        picked.sort(key=lambda s: s.time)
        self.model_eq = picked
        return [v.getTransition().getId() for v in picked if v.getTransition() is not None]

    def increaseActivity(self, fv: FunctionVar, value: int) -> None:
        assert fv in self.map_eq_fn_activity
        self.map_eq_fn_activity[fv] = int(value)

    def blockPath(self) -> Constraint:
        assert len(self.model_eq) > 0

        occ_eq: Dict[FunctionVar, int] = {}
        constraint: List[Variable] = []
        coefficients: List[int] = []

        for v in self.model_eq:
            eq_v = self.map_eq_fn_vars[v]
            occ_eq[eq_v] = occ_eq.get(eq_v, 0) + 1

        duplicate = False
        for key, count in occ_eq.items():
            constraint.append(key)
            coefficients.append(-count)
            if count > 1:
                duplicate = True

        if not duplicate:
            self.model_eq = []
            return Constraint(
                constraint,
                coefficients,
                ConstraintType.GEQ,
                -(len(constraint) - 1),
                EncodingType.GOAL,
            )

        constraint = list(self.model_eq)
        coefficients = [-1] * len(self.model_eq)
        self.model_eq = []
        return Constraint(
            constraint,
            coefficients,
            ConstraintType.GEQ,
            -(len(constraint) - 1),
            EncodingType.GOAL,
        )

    def print(self, s: Optional[str] = None, enctype: Optional[EncodingType] = None) -> None:
        if s is not None:
            print(s)
            for c in self.problem_constraints:
                if enctype is not None and c.getEncodingType() != enctype:
                    continue
                c.print()
            return
        print("#Variables:", self.nVars())
        print("#Constraints:", self.nConstraints())
        for c in self.problem_constraints:
            c.print()

    def printVariables(self) -> None:
        print("list_fn_vars:", len(self.list_fn_vars))
        for fv in self.list_fn_vars:
            print(fv)
        print("list_place_vars:", len(self.list_place_vars))
        for pv in self.list_place_vars:
            print(pv)

    def reset(self) -> None:
        self.problem_constraints.clear()
        self.conflict_constraints.clear()
        self.list_variables.clear()
        self.objective_values.clear()
        self.objective_id = 0

    def getPetriNet(self) -> PetriNet:
        return self.petrinet
