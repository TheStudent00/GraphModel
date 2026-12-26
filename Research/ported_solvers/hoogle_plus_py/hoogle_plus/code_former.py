"""1-to-1 port of src/HooglePlus/CodeFormer.hs + toSynquidProgram from Database/Convert.hs (commit 225a1d0)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set

from ..types.abstract import AbstractSkeleton
from ..types.common import Id
from ..types.encoder import FunctionCode
from ..types.program import PApp, PSymbol, Program, UProgram
from ..types.type import ANY_T

Code = str
CodePieces = Set[Code]


@dataclass
class FormerState:
    typed_terms: Dict[AbstractSkeleton, CodePieces] = field(default_factory=dict)
    all_signatures: List[FunctionCode] = field(default_factory=list)


def with_paren(c: Code) -> Code:
    return f"({c})"


def apply_function(
    st: FormerState,
    func: FunctionCode,
    required_vars: Optional[Set[str]] = None,
    enforce_final_relevancy: bool = False,
) -> CodePieces:
    """1-to-1 port of HooglePlus.CodeFormer.applyFunction with sound final-step relevancy pruning."""
    fname = func.fun_name
    req_set = required_vars or set()

    def _tokens_of(expr: str) -> Set[str]:
        return {tok for tok in re.split(r"[ ()]+", expr) if tok in req_set}

    def _generate_args(
        code_so_far: List[tuple[str, frozenset[str]]],
        params: Sequence[AbstractSkeleton],
    ) -> List[str]:
        if not params:
            return [c for c, _ in code_so_far]
        t_arg = params[0]
        rem_after = len(params) - 1
        arg_terms = sorted(st.typed_terms.get(t_arg, set()))
        if not arg_terms:
            return []
        arg_vars = [(a, frozenset(_tokens_of(a))) for a in arg_terms]
        max_cov_after = 0
        if enforce_final_relevancy and req_set and rem_after > 0:
            for p_rem in params[1:]:
                p_terms = st.typed_terms.get(p_rem, set())
                max_cov_after += max((len(_tokens_of(t)) for t in p_terms), default=0)

        partial: List[tuple[str, frozenset[str]]] = []
        for f, covered in code_so_far:
            for a, avars in arg_vars:
                new_cov = covered | avars
                if enforce_final_relevancy and req_set:
                    still_missing = len(req_set) - len(new_cov)
                    if still_missing > max_cov_after:
                        continue
                partial.append((f"{f} {a}", new_cov))
        if not partial:
            return []
        return _generate_args(partial, params[1:])

    args = _generate_args([("", frozenset())], func.fun_params)
    res: CodePieces = {with_paren(f"{fname}{a}") for a in args}
    ret_ty = func.fun_return[0]
    st.typed_terms.setdefault(ret_ty, set()).update(res)
    return res


def generate_program(
    st: FormerState,
    signatures: Sequence[FunctionCode],
    inputs: Sequence[AbstractSkeleton],
    arg_names: Sequence[Id],
    rets: Sequence[AbstractSkeleton],
    disrel: bool,
) -> CodePieces:
    """1-to-1 port of HooglePlus.CodeFormer.generateProgram."""
    st.all_signatures = list(signatures)
    for inp, arg_name in zip(inputs, arg_names):
        st.typed_terms.setdefault(inp, set()).add(arg_name)
    req_args = set(arg_names) if not disrel else set()
    for idx, sig in enumerate(signatures):
        is_last = idx == len(signatures) - 1
        apply_function(st, sig, required_vars=req_args, enforce_final_relevancy=(is_last and not disrel))

    union_pieces: CodePieces = set()
    for ret in rets:
        union_pieces.update(st.typed_terms.get(ret, set()))

    func_names = [s.fun_name for s in signatures]
    required = func_names + ([] if disrel else list(arg_names))

    def _include_all_symbols(code: str) -> bool:
        tokens = [tok for tok in re.split(r"[ ()]+", code) if tok]
        remaining = list(tokens)
        for req in required:
            if req in remaining:
                remaining.remove(req)
            else:
                return False
        return True

    return {c for c in union_pieces if _include_all_symbols(c)}


def parse_code_to_program(code: str) -> UProgram:
    """Parse parenthesized prefix application emitted by `generate_program` into UProgram.

    Mirrors `parseExp` + `Database.Convert.toSynquidProgram` (lines 541-557).
    """
    tokens = re.findall(r"\(|\)|[^\s()]+", code.strip())
    pos = 0

    def _parse() -> UProgram:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError(f"Unexpected end of code: {code!r}")
        tok = tokens[pos]
        if tok == "(":
            pos += 1
            items: List[UProgram] = []
            while pos < len(tokens) and tokens[pos] != ")":
                items.append(_parse())
            if pos >= len(tokens) or tokens[pos] != ")":
                raise ValueError(f"Unclosed '(' in code: {code!r}")
            pos += 1
            if not items:
                raise ValueError(f"Empty '()' in code: {code!r}")
            if len(items) == 1:
                return items[0]
            head = items[0]
            args = items[1:]
            if isinstance(head.content, PSymbol):
                return Program(PApp(head.content.name, tuple(args)), ANY_T)
            if isinstance(head.content, PApp):
                return Program(PApp(head.content.fun, head.content.args + tuple(args)), ANY_T)
            raise ValueError(f"Unrecognized function head in code: {head!r}")
        pos += 1
        return Program(PSymbol(tok), ANY_T)

    return _parse()
