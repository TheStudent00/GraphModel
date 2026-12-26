"""1-to-1 port of src/Synquid/Program.hs (TyGuS/hoogle_plus commit 225a1d0)."""

from __future__ import annotations

from typing import Dict, List, Optional, Set

from ..types.common import Id
from ..types.environment import DatatypeDef, Environment
from ..types.program import (
    Case,
    PApp,
    PErr,
    PFix,
    PFun,
    PHole,
    PIf,
    PLet,
    PMatch,
    PSymbol,
    Program,
    RProgram,
    UProgram,
)
from ..types.type import ANY_T, Monotype, RSchema, RType, TypeSubstitution
from .logic import DONT_CARE, FTRUE
from .type import schema_substitute, vart


def untyped(c) -> UProgram:
    return Program(c, ANY_T)


U_HOLE: UProgram = untyped(PHole)


def is_hole(p: Program) -> bool:
    return p.content is PHole


def erase_types(p: RProgram) -> UProgram:
    return p.fmap(lambda _: ANY_T)


def symbol_name(p: Program) -> Id:
    if isinstance(p.content, PSymbol):
        return p.content.name
    raise TypeError(f"symbol_name: expected PSymbol, got {p.content!r}")


def symbol_list(p: Program) -> List[Id]:
    c = p.content
    if isinstance(c, PSymbol):
        return [c.name]
    if isinstance(c, PApp):
        out = [c.fun]
        for a in c.args:
            out.extend(symbol_list(a))
        return out
    return []


def symbols_of(p: Program) -> Set[Id]:
    c = p.content
    if isinstance(c, PSymbol):
        return {c.name}
    if isinstance(c, PApp):
        out = {c.fun}
        for a in c.args:
            out |= symbols_of(a)
        return out
    if isinstance(c, PFun):
        return symbols_of(c.body)
    if isinstance(c, PIf):
        return symbols_of(c.cond) | symbols_of(c.then_branch) | symbols_of(c.else_branch)
    if isinstance(c, PMatch):
        out = symbols_of(c.scrutinee)
        for cs in c.cases:
            out |= symbols_of(cs.expr)
        return out
    if isinstance(c, PFix):
        return symbols_of(c.body)
    if isinstance(c, PLet):
        return symbols_of(c.defn) | symbols_of(c.body)
    return set()


def has_hole(p: Program) -> bool:
    c = p.content
    if c is PHole:
        return True
    if isinstance(c, PApp):
        return any(has_hole(a) for a in c.args)
    return False


ERROR_PROGRAM: RProgram = Program(PErr, vart(DONT_CARE, FTRUE))


def is_error(p: Program) -> bool:
    return p.content is PErr


def all_symbols(env: Environment) -> Dict[Id, RSchema]:
    return env.symbols


def lookup_symbol(name: Id, arity_hint: int, env: Environment) -> Optional[RSchema]:
    return env.symbols.get(name)


def is_bound(env: Environment, tv: Id) -> bool:
    return tv in env.bound_type_vars


def add_argument(name: Id, t: RType, env: Environment) -> Environment:
    env2 = env.clone()
    env2.arguments[name] = Monotype(t)
    return env2


def add_variable(name: Id, t: RType, env: Environment) -> Environment:
    return add_poly_variable(name, Monotype(t), env)


def add_poly_variable(name: Id, sch: RSchema, env: Environment) -> Environment:
    env2 = env.clone()
    env2.symbols[name] = sch
    return env2


def add_constant(name: Id, t: RType, env: Environment) -> Environment:
    return add_poly_constant(name, Monotype(t), env)


def add_poly_constant(name: Id, sch: RSchema, env: Environment) -> Environment:
    env2 = add_poly_variable(name, sch, env)
    env2.constants.add(name)
    return env2


def remove_variable(name: Id, env: Environment) -> Environment:
    if name not in env.symbols:
        return env
    env2 = env.clone()
    env2.symbols.pop(name, None)
    env2.constants.discard(name)
    return env2


def add_datatype(name: Id, dt: DatatypeDef, env: Environment) -> Environment:
    env2 = env.clone()
    env2.datatypes[name] = dt
    return env2


def add_type_var(a: Id, env: Environment) -> Environment:
    env2 = env.clone()
    env2.bound_type_vars = [a] + list(env2.bound_type_vars)
    return env2


def type_substitute_env(tass: TypeSubstitution, env: Environment) -> Environment:
    env2 = env.clone()
    env2.symbols = {k: schema_substitute(tass, v) for k, v in env.symbols.items()}
    return env2
