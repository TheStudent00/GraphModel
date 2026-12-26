"""1-to-1 port of src/Types/Environment.hs (TyGuS/hoogle_plus commit 225a1d0)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

from .common import Id
from .type import RSchema, RType


@dataclass(frozen=True, order=True)
class DatatypeDef:
    type_params: Tuple[Id, ...] = ()
    pred_variances: Tuple[bool, ...] = ()
    constructors: Tuple[Id, ...] = ()


@dataclass
class Environment:
    """Typing environment mirroring Types.Environment.Environment."""
    symbols: Dict[Id, RSchema] = field(default_factory=dict)
    arguments: Dict[Id, RSchema] = field(default_factory=dict)
    type_classes: Dict[Id, Set[Id]] = field(default_factory=dict)
    bound_type_vars: List[Id] = field(default_factory=list)
    constants: Set[Id] = field(default_factory=set)
    datatypes: Dict[Id, DatatypeDef] = field(default_factory=dict)
    type_synonyms: Dict[Id, Tuple[List[Id], RType]] = field(default_factory=dict)
    unresolved_constants: Dict[Id, RSchema] = field(default_factory=dict)
    included_modules: Set[str] = field(default_factory=set)
    typ_class_instances: List[Tuple[str, str]] = field(default_factory=list)
    cond_typ_classes: List[Tuple[List[Tuple[str, List[Set[str]]]], Tuple[str, str]]] = field(default_factory=list)
    ho_candidates: List[Id] = field(default_factory=list)

    def clone(self) -> "Environment":
        return Environment(
            symbols=dict(self.symbols),
            arguments=dict(self.arguments),
            type_classes={k: set(v) for k, v in self.type_classes.items()},
            bound_type_vars=list(self.bound_type_vars),
            constants=set(self.constants),
            datatypes=dict(self.datatypes),
            type_synonyms=dict(self.type_synonyms),
            unresolved_constants=dict(self.unresolved_constants),
            included_modules=set(self.included_modules),
            typ_class_instances=list(self.typ_class_instances),
            cond_typ_classes=list(self.cond_typ_classes),
            ho_candidates=list(self.ho_candidates),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Environment):
            return NotImplemented
        return self.symbols == other.symbols


def empty_env() -> Environment:
    return Environment()
