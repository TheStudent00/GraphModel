"""1-to-1 port of core formatting helpers from src/Synquid/Pretty.hs (commit 225a1d0)."""

from __future__ import annotations

from typing import Any

from ..types.abstract import ABottom, ADatatypeT, AFunctionT, AScalar, ATypeVarT, AbstractSkeleton
from ..types.encoder import FunctionCode
from ..types.program import PApp, PErr, PFun, PHole, PIf, PLet, PSymbol, Program
from ..types.type import AnyT, BoolT, BotT, DatatypeT, ForallP, ForallT, FunctionT, IntT, Monotype, ScalarT, TypeVarT


def pretty_type(t: Any) -> str:
    if isinstance(t, Monotype):
        return pretty_type(t.type)
    if isinstance(t, ForallT):
        return f"forall {t.var} . {pretty_type(t.body)}"
    if isinstance(t, ForallP):
        return pretty_type(t.body)
    if isinstance(t, ScalarT):
        b = t.base_type
        if isinstance(b, IntT):
            return "Int"
        if isinstance(b, BoolT):
            return "Bool"
        if isinstance(b, TypeVarT):
            return b.name
        if isinstance(b, DatatypeT):
            if not b.type_args:
                return b.name
            inner = " ".join(
                f"({pretty_type(a)})" if isinstance(a, (FunctionT, ScalarT)) and isinstance(getattr(a, "base_type", None), DatatypeT) and getattr(a.base_type, "type_args", ()) else pretty_type(a)
                for a in b.type_args
            )
            return f"{b.name} {inner}"
    if isinstance(t, FunctionT):
        lhs = f"({pretty_type(t.arg_type)})" if isinstance(t.arg_type, FunctionT) else pretty_type(t.arg_type)
        return f"{lhs} -> {pretty_type(t.res_type)}"
    if isinstance(t, AnyT):
        return "?"
    if isinstance(t, BotT):
        return "⊥"
    if isinstance(t, (AScalar, AFunctionT)) or t is ABottom:
        return str(t)
    return str(t)


def pretty_program(p: Program) -> str:
    c = p.content
    if isinstance(c, PSymbol):
        return c.name
    if isinstance(c, PApp):
        parts = [c.fun]
        for a in c.args:
            s = pretty_program(a)
            if isinstance(a.content, (PApp, PFun, PIf, PLet)):
                parts.append(f"({s})")
            else:
                parts.append(s)
        return " ".join(parts)
    if isinstance(c, PFun):
        return f"\\{c.arg} -> {pretty_program(c.body)}"
    if isinstance(c, PIf):
        return f"if {pretty_program(c.cond)} then {pretty_program(c.then_branch)} else {pretty_program(c.else_branch)}"
    if isinstance(c, PLet):
        return f"let {c.var} = {pretty_program(c.defn)} in {pretty_program(c.body)}"
    if c is PHole:
        return "??"
    if c is PErr:
        return "error"
    return str(c)


def pretty_function_code(fc: FunctionCode) -> str:
    params = ", ".join(str(p) for p in fc.fun_params)
    rets = ", ".join(str(r) for r in fc.fun_return)
    return f"{fc.fun_name}: ({params}) -> ({rets})"
