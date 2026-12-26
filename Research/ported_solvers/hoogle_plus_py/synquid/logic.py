"""1-to-1 port of src/Synquid/Logic.hs (TyGuS/hoogle_plus commit 225a1d0)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

from ..types.common import Id

# --- Sorts ---
@dataclass(frozen=True, order=True)
class BoolS:
    pass


@dataclass(frozen=True, order=True)
class IntS:
    pass


@dataclass(frozen=True, order=True)
class VarS:
    name: Id


@dataclass(frozen=True, order=True)
class DataS:
    name: Id
    args: Tuple["Sort", ...] = ()


@dataclass(frozen=True, order=True)
class SetS:
    elem: "Sort"


@dataclass(frozen=True, order=True)
class AnyS:
    pass


Sort = Union[BoolS, IntS, VarS, DataS, SetS, AnyS]

BOOL_S = BoolS()
INT_S = IntS()
ANY_S = AnyS()

SortSubstitution = Dict[Id, Sort]


def type_vars_of_sort(s: Sort) -> Set[Id]:
    if isinstance(s, VarS):
        return {s.name}
    if isinstance(s, DataS):
        out: Set[Id] = set()
        for a in s.args:
            out |= type_vars_of_sort(a)
        return out
    if isinstance(s, SetS):
        return type_vars_of_sort(s.elem)
    return set()


def sort_substitute(subst: SortSubstitution, s: Sort) -> Sort:
    if isinstance(s, VarS):
        if s.name in subst:
            return sort_substitute(subst, subst[s.name])
        return s
    if isinstance(s, DataS):
        return DataS(s.name, tuple(sort_substitute(subst, a) for a in s.args))
    if isinstance(s, SetS):
        return SetS(sort_substitute(subst, s.elem))
    return s


def unify_sorts(bound_tvs: Set[Id], xs: Sequence[Sort], ys: Sequence[Sort]) -> Tuple[bool, Union[SortSubstitution, Tuple[Sort, Sort]]]:
    subst: SortSubstitution = {}
    q_x = list(xs)
    q_y = list(ys)
    while q_x and q_y:
        x = q_x.pop(0)
        y = q_y.pop(0)
        if x == y:
            continue
        if isinstance(x, SetS) and isinstance(y, SetS):
            q_x.insert(0, x.elem)
            q_y.insert(0, y.elem)
            continue
        if isinstance(x, DataS) and isinstance(y, DataS):
            if x.name == y.name and len(x.args) == len(y.args):
                q_x = list(x.args) + q_x
                q_y = list(y.args) + q_y
                continue
            return False, (DataS(x.name, ()), DataS(y.name, ()))
        if isinstance(x, AnyS) or isinstance(y, AnyS):
            continue
        if isinstance(x, VarS) and x.name not in bound_tvs:
            if x.name in subst:
                q_x.insert(0, subst[x.name])
                q_y.insert(0, y)
                continue
            if x.name in type_vars_of_sort(y):
                return False, (x, y)
            subst[x.name] = y
            continue
        if isinstance(y, VarS) and y.name not in bound_tvs:
            q_x.insert(0, y)
            q_y.insert(0, x)
            continue
        return False, (x, y)
    if q_x or q_y:
        return False, (ANY_S, ANY_S)
    return True, subst


@dataclass(frozen=True, order=True)
class PredSig:
    pred_sig_name: Id
    pred_sig_arg_sorts: Tuple[Sort, ...]
    pred_sig_res_sort: Sort


class UnOp(Enum):
    NEG = "Neg"
    NOT = "Not"


class BinOp(Enum):
    TIMES = "Times"
    PLUS = "Plus"
    MINUS = "Minus"
    EQ = "Eq"
    NEQ = "Neq"
    LT = "Lt"
    LE = "Le"
    GT = "Gt"
    GE = "Ge"
    AND = "And"
    OR = "Or"
    IMPLIES = "Implies"
    IFF = "Iff"
    UNION = "Union"
    INTERSECT = "Intersect"
    DIFF = "Diff"
    MEMBER = "Member"
    SUBSET = "Subset"


@dataclass(frozen=True, order=True)
class BoolLit:
    value: bool


@dataclass(frozen=True, order=True)
class IntLit:
    value: int


@dataclass(frozen=True, order=True)
class SetLit:
    sort: Sort
    elems: Tuple["Formula", ...]


@dataclass(frozen=True, order=True)
class Var:
    sort: Sort
    name: Id


@dataclass(frozen=True, order=True)
class Unknown:
    subst: Tuple[Tuple[Id, "Formula"], ...]
    name: Id


@dataclass(frozen=True, order=True)
class Unary:
    op: UnOp
    expr: "Formula"


@dataclass(frozen=True, order=True)
class Binary:
    op: BinOp
    left: "Formula"
    right: "Formula"


@dataclass(frozen=True, order=True)
class Ite:
    cond: "Formula"
    then_e: "Formula"
    else_e: "Formula"


@dataclass(frozen=True, order=True)
class Pred:
    sort: Sort
    name: Id
    args: Tuple["Formula", ...]


@dataclass(frozen=True, order=True)
class Cons:
    sort: Sort
    name: Id
    args: Tuple["Formula", ...]


@dataclass(frozen=True, order=True)
class All:
    var: "Formula"
    body: "Formula"


Formula = Union[BoolLit, IntLit, SetLit, Var, Unknown, Unary, Binary, Ite, Pred, Cons, All]
Substitution = Dict[Id, Formula]

DONT_CARE: str = "_"
VALUE_VAR_NAME: str = "_v"
FTRUE: Formula = BoolLit(True)
FFALSE: Formula = BoolLit(False)


def and_clean(f1: Formula, f2: Formula) -> Formula:
    if f1 == FTRUE:
        return f2
    if f2 == FTRUE:
        return f1
    if f1 == FFALSE or f2 == FFALSE:
        return FFALSE
    if f1 == f2:
        return f1
    return Binary(BinOp.AND, f1, f2)


def sort_substitute_fml(subst: SortSubstitution, fml: Formula) -> Formula:
    if isinstance(fml, Var):
        return Var(sort_substitute(subst, fml.sort), fml.name)
    if isinstance(fml, SetLit):
        return SetLit(sort_substitute(subst, fml.sort), tuple(sort_substitute_fml(subst, e) for e in fml.elems))
    if isinstance(fml, Unary):
        return Unary(fml.op, sort_substitute_fml(subst, fml.expr))
    if isinstance(fml, Binary):
        return Binary(fml.op, sort_substitute_fml(subst, fml.left), sort_substitute_fml(subst, fml.right))
    if isinstance(fml, Ite):
        return Ite(
            sort_substitute_fml(subst, fml.cond),
            sort_substitute_fml(subst, fml.then_e),
            sort_substitute_fml(subst, fml.else_e),
        )
    if isinstance(fml, Pred):
        return Pred(sort_substitute(subst, fml.sort), fml.name, tuple(sort_substitute_fml(subst, a) for a in fml.args))
    if isinstance(fml, Cons):
        return Cons(sort_substitute(subst, fml.sort), fml.name, tuple(sort_substitute_fml(subst, a) for a in fml.args))
    if isinstance(fml, All):
        return All(sort_substitute_fml(subst, fml.var), sort_substitute_fml(subst, fml.body))
    return fml


def substitute_fml(subst: Substitution, fml: Formula) -> Formula:
    if isinstance(fml, Var):
        return subst.get(fml.name, fml)
    if isinstance(fml, Unary):
        return Unary(fml.op, substitute_fml(subst, fml.expr))
    if isinstance(fml, Binary):
        return Binary(fml.op, substitute_fml(subst, fml.left), substitute_fml(subst, fml.right))
    if isinstance(fml, Ite):
        return Ite(
            substitute_fml(subst, fml.cond),
            substitute_fml(subst, fml.then_e),
            substitute_fml(subst, fml.else_e),
        )
    if isinstance(fml, Pred):
        return Pred(fml.sort, fml.name, tuple(substitute_fml(subst, a) for a in fml.args))
    if isinstance(fml, Cons):
        return Cons(fml.sort, fml.name, tuple(substitute_fml(subst, a) for a in fml.args))
    if isinstance(fml, SetLit):
        return SetLit(fml.sort, tuple(substitute_fml(subst, e) for e in fml.elems))
    return fml
