"""1-to-1 port of src/Database/Util.hs (TyGuS/hoogle_plus commit 225a1d0)."""

from __future__ import annotations

from typing import List, Sequence, TypeVar

from ..synquid.logic import FTRUE
from ..types.program import ConstructorSig, DataDecl, FuncDecl
from ..types.type import DatatypeT, FunctionT, Monotype, RType, ScalarT, TypeVarT

T = TypeVar("T")

TYCLASS_PREFIX: str = "@@hplusTC@@"
TYCLASS_INSTANCE_PREFIX: str = "@@hplusTCInstance@@"
TYCLASS_ARG_BASE: str = "tcarg"
HO_POSTFIX: str = "'ho'"


def list_intersect(xs: Sequence[T], ys: Sequence[T]) -> List[T]:
    ys_set = set(ys)
    return [x for x in xs if x in ys_set]


def list_subtract(xs: Sequence[T], ys: Sequence[T]) -> List[T]:
    ys_set = set(ys)
    return [x for x in xs if x not in ys_set]


def mk_ty_var(name: str) -> RType:
    return ScalarT(TypeVarT((), name), FTRUE)


INT_TYPE: RType = ScalarT(DatatypeT("Int", (), ()), FTRUE)
BOOL_TYPE: RType = ScalarT(DatatypeT("Bool", (), ()), FTRUE)
CHAR_TYPE: RType = ScalarT(DatatypeT("Char", (), ()), FTRUE)
FLOAT_TYPE: RType = ScalarT(DatatypeT("Float", (), ()), FTRUE)
DOUBLE_TYPE: RType = ScalarT(DatatypeT("Double", (), ()), FTRUE)
UNIT_TYPE: RType = ScalarT(DatatypeT("Unit", (), ()), FTRUE)


def default_funcs() -> List[FuncDecl]:
    pair_ab = ScalarT(DatatypeT("Pair", (mk_ty_var("a"), mk_ty_var("b")), ()), FTRUE)
    return [
        FuncDecl("fst", Monotype(FunctionT("p", pair_ab, mk_ty_var("a")))),
        FuncDecl("snd", Monotype(FunctionT("p", pair_ab, mk_ty_var("b")))),
    ]


def default_dts() -> List[DataDecl]:
    list_a = ScalarT(DatatypeT("List", (mk_ty_var("a"),), ()), FTRUE)
    pair_ab = ScalarT(DatatypeT("Pair", (mk_ty_var("a"), mk_ty_var("b")), ()), FTRUE)
    return [
        DataDecl(
            "List",
            ("a",),
            (),
            (
                ConstructorSig("Nil", list_a),
                ConstructorSig("Cons", FunctionT("x", mk_ty_var("a"), FunctionT("xs", list_a, list_a))),
            ),
        ),
        DataDecl(
            "Pair",
            ("a", "b"),
            (),
            (ConstructorSig("Pair", FunctionT("x", mk_ty_var("a"), FunctionT("y", mk_ty_var("b"), pair_ab))),),
        ),
        DataDecl("Fun", ("a", "b"), (), ()),
        DataDecl("Unit", (), (), ()),
        DataDecl("Int", (), (), ()),
        DataDecl("Bool", (), (), ()),
        DataDecl("Char", (), (), ()),
        DataDecl("Float", (), (), ()),
        DataDecl("Double", (), (), ()),
    ]
