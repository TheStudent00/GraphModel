"""1-to-1 port of src/Types/Experiments.hs (TyGuS/hoogle_plus commit 225a1d0)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple, Union

from .filtering import FilterState
from .program import RProgram


class RefineStrategy(Enum):
    SYPET_CLONE = "SypetClone"  # first level abstraction, no refinement
    TYGAR0 = "TyGar0"           # start from _v, refinement
    TYGARQ = "TyGarQ"           # start from query types, refinement
    NOGAR = "NoGar"             # start from query types, no refinement
    NOGAR0 = "NoGar0"           # start from _v, no refinement


class CoalesceStrategy(Enum):
    FIRST = "First"
    LEAST_INSTANTIATED = "LeastInstantiated"
    MOST_INSTANTIATED = "MostInstantiated"


class TimeStatUpdate(Enum):
    CONSTRUCTION_TIME = "ConstructionTime"
    ENCODING_TIME = "EncodingTime"
    FORMER_TIME = "FormerTime"
    SOLVER_TIME = "SolverTime"
    REFINEMENT_TIME = "RefinementTime"
    TYPE_CHECK_TIME = "TypeCheckTime"
    TOTAL_SEARCH = "TotalSearch"


@dataclass
class SearchParams:
    max_application_depth: int = 6
    source_pos: str = "<no file name>"
    explorer_log_level: int = 0
    solution_cnt: int = 1
    use_ho: bool = True
    refine_strategy: RefineStrategy = RefineStrategy.TYGARQ
    stop_refine: bool = False
    threshold: int = 10
    incremental_solving: bool = False
    disable_demand: bool = False
    coalesce_types: bool = True
    coalesce_strategy: CoalesceStrategy = CoalesceStrategy.FIRST
    disable_relevancy: bool = False
    disable_copy: bool = False
    disable_black: bool = False
    disable_filter: bool = False
    timeout_s: Optional[float] = None
    max_pending_paths: int = 256


def default_search_params() -> SearchParams:
    return SearchParams()


@dataclass
class TimeStatistics:
    encoding_time: float = 0.0
    construction_time: float = 0.0
    solver_time: float = 0.0
    code_former_time: float = 0.0
    refine_time: float = 0.0
    type_checker_time: float = 0.0
    total_time: float = 0.0
    iterations: int = 0
    path_length: int = 0
    num_of_transitions: Dict[int, int] = field(default_factory=dict)
    num_of_places: Dict[int, int] = field(default_factory=dict)
    duplicate_symbols: List[Tuple[int, int, int]] = field(default_factory=list)


def empty_time_stats() -> TimeStatistics:
    return TimeStatistics()


class CloseStatusKind(Enum):
    CS_NORMAL = "CSNormal"
    CS_NO_SOLUTION = "CSNoSolution"
    CS_TIMEOUT = "CSTimeout"
    CS_ERROR = "CSError"


@dataclass(frozen=True)
class CloseStatus:
    kind: CloseStatusKind
    error: Optional[Exception] = None


@dataclass(frozen=True)
class MesgClose:
    status: CloseStatus


@dataclass
class MesgP:
    program: RProgram
    stats: TimeStatistics
    filter_state: Optional[FilterState] = None


@dataclass
class MesgS:
    stats: TimeStatistics


@dataclass(frozen=True)
class MesgLog:
    level: int
    tag: str
    message: str


Message = Union[MesgClose, MesgP, MesgS, MesgLog]
