"""1-to-1 port of src/Types/Solver.hs (TyGuS/hoogle_plus commit 225a1d0)."""

from __future__ import annotations

from dataclasses import dataclass, field
from queue import Queue
from typing import Any, Dict, List, Optional, Set, Tuple

from .abstract import AScalar, ATypeVarT, AbstractSkeleton
from .common import GroupId, Id, VAR_NAME
from .encoder import FunctionCode
from .experiments import SearchParams, TimeStatistics, default_search_params, empty_time_stats
from .program import RProgram
from .type import SType

ROOT_NODE: AbstractSkeleton = AScalar(ATypeVarT(VAR_NAME))
PAIR_PROJ: str = "pair_match"

AbstractCover = Dict[AbstractSkeleton, Set[AbstractSkeleton]]


@dataclass
class SolverState:
    """Mutable TYGAR Petri-net solver state mirroring Types.Solver.SolverState."""
    search_params: SearchParams = field(default_factory=default_search_params)
    name_counter: Dict[Id, int] = field(default_factory=dict)
    type_assignment: Dict[Id, SType] = field(default_factory=dict)
    abstraction_cover: AbstractCover = field(default_factory=lambda: {ROOT_NODE: set()})
    is_checked: bool = True
    current_solutions: List[RProgram] = field(default_factory=list)
    current_loc: int = 1
    current_sigs: Dict[Id, AbstractSkeleton] = field(default_factory=dict)
    active_sigs: Set[Id] = field(default_factory=set)
    function_map: Dict[Id, FunctionCode] = field(default_factory=dict)
    target_type: AbstractSkeleton = ROOT_NODE
    source_types: List[AbstractSkeleton] = field(default_factory=list)
    must_firers: Dict[Id, List[Id]] = field(default_factory=dict)
    group_map: Dict[GroupId, Set[Id]] = field(default_factory=dict)
    group_representative: Dict[GroupId, Id] = field(default_factory=dict)
    type_to_group: Dict[FunctionCode, GroupId] = field(default_factory=dict)
    name_to_group: Dict[Id, GroupId] = field(default_factory=dict)
    type2transition: Dict[AbstractSkeleton, Set[Id]] = field(default_factory=dict)
    solver_stats: TimeStatistics = field(default_factory=empty_time_stats)
    split_types: Set[AbstractSkeleton] = field(default_factory=set)
    name_mapping: Dict[Id, Id] = field(default_factory=dict)
    instance_mapping: Dict[Tuple[Id, Tuple[AbstractSkeleton, ...]], Tuple[Id, AbstractSkeleton]] = field(
        default_factory=dict
    )
    instance_counts: Dict[Id, int] = field(default_factory=dict)
    to_remove: List[Id] = field(default_factory=list)
    use_count: Dict[Id, int] = field(default_factory=dict)
    message_chan: Optional[Queue] = None
    blacklist: Set[Id] = field(default_factory=set)


def empty_solver_state(message_chan: Optional[Queue] = None) -> SolverState:
    return SolverState(message_chan=message_chan if message_chan is not None else Queue())
