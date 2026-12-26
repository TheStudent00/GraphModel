"""1-to-1 port of src/HooglePlus/Utils.hs (TyGuS/hoogle_plus commit 225a1d0)."""

from __future__ import annotations

import re
from typing import List, Sequence, Tuple

from ..database.util import TYCLASS_ARG_BASE, TYCLASS_INSTANCE_PREFIX, TYCLASS_PREFIX
from ..synquid.pretty import pretty_program, pretty_type
from ..synquid.program import add_argument, add_type_var, add_variable
from ..synquid.type import is_function_type, to_monotype
from ..types.common import Id
from ..types.environment import Environment
from ..types.program import Goal, UProgram
from ..types.type import DatatypeT, ForallT, FunctionT, Monotype, RSchema, RType, ScalarT, TypeVarT


def mk_function_sig_str(args: Sequence[RType]) -> str:
    """1-to-1 port of HooglePlus.Utils.mkFunctionSigStr."""
    constraints: List[str] = []
    base_sigs: List[str] = []
    for ty in reversed(args):
        if (
            isinstance(ty, ScalarT)
            and isinstance(ty.base_type, DatatypeT)
            and ty.base_type.name.startswith(TYCLASS_PREFIX)
            and len(ty.base_type.type_args) == 1
            and isinstance(ty.base_type.type_args[0], ScalarT)
            and isinstance(ty.base_type.type_args[0].base_type, TypeVarT)
        ):
            class_name = re.sub(rf"^{re.escape(TYCLASS_PREFIX)}([a-zA-Z]*).*", r"\1", ty.base_type.name)
            tv_name = ty.base_type.type_args[0].base_type.name
            constraints.insert(0, f"{class_name} {tv_name}")
        else:
            s = pretty_type(ty)
            if is_function_type(ty) or not (s.startswith("(") and s.endswith(")")):
                s = f"({s})"
            base_sigs.insert(0, s)

    sig_body = " -> ".join(base_sigs)
    if not constraints:
        return sig_body
    return f"({', '.join(constraints)}) => {sig_body}"


def _remove_all(pattern: str, text: str) -> str:
    rx = re.compile(pattern)
    cur = text
    while rx.search(cur):
        cur = rx.sub("", cur)
    return " ".join(cur.split())


def remove_typeclass_args(text: str) -> str:
    return _remove_all(rf"{re.escape(TYCLASS_ARG_BASE)}[0-9]+", text)


def remove_typeclass_instances(text: str) -> str:
    return _remove_all(rf"{re.escape(TYCLASS_INSTANCE_PREFIX)}[0-9]*[a-zA-Z]*", text)


def remove_typeclasses(text: str) -> str:
    """1-to-1 port of HooglePlus.Utils.removeTypeclasses."""
    step1 = remove_typeclass_instances(text)
    step2 = remove_typeclass_args(step1)
    return _remove_all(r"\(\s*\)", step2)


def to_haskell_solution(body_str: str) -> str:
    one_line = " ".join(body_str.splitlines())
    return remove_typeclasses(one_line)


def mk_lambda_str(args: Sequence[str], body: UProgram) -> str:
    """1-to-1 port of HooglePlus.Utils.mkLambdaStr."""
    rest = to_haskell_solution(pretty_program(body))
    for arg in reversed(args):
        if not arg.startswith(TYCLASS_ARG_BASE):
            rest = f"(\\{arg} -> {rest})"
    return " ".join(rest.split())


def extract_solution(
    env: Environment, goal_type: RType, prog: UProgram
) -> Tuple[List[str], str, str, List[Tuple[Id, RSchema]]]:
    """1-to-1 port of HooglePlus.Utils.extractSolution."""
    modules = ["Prelude"] + sorted(env.included_modules)
    arg_list = list(env.arguments.items())
    arg_names = [k for k, _ in arg_list]
    mono_goals = [to_monotype(v) for _, v in arg_list]
    func_sig = mk_function_sig_str(mono_goals + [goal_type])
    body = mk_lambda_str(arg_names, prog)
    return modules, func_sig, body, arg_list


def update_env_with_bound_ty_vars(sch: RSchema, env: Environment) -> Tuple[Environment, RType]:
    cur_env = env
    cur_sch = sch
    while isinstance(cur_sch, ForallT):
        cur_env = add_type_var(cur_sch.var, cur_env)
        cur_sch = cur_sch.body
    assert isinstance(cur_sch, Monotype)
    return cur_env, cur_sch.type


def update_env_with_spec_args(ty: RType, env: Environment) -> Tuple[Environment, RType]:
    cur_env = env
    cur_ty = ty
    while isinstance(cur_ty, FunctionT):
        cur_env = add_variable(cur_ty.arg_name, cur_ty.arg_type, add_argument(cur_ty.arg_name, cur_ty.arg_type, cur_env))
        cur_ty = cur_ty.res_type
    return cur_env, cur_ty


def preprocess_env_from_goal(goal: Goal) -> Tuple[Environment, RType]:
    env2, monospec = update_env_with_bound_ty_vars(goal.g_spec, goal.g_environment)
    return update_env_with_spec_args(monospec, env2)
