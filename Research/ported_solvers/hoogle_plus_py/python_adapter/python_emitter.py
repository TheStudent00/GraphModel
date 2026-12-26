"""Python code emitter translating Hoogle+ RProgram terms into executable Python AST/callables."""

from __future__ import annotations

import ast
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..types.program import PApp, PFun, PIf, PLet, PSymbol, Program


def emit_python_expr(prog: Program, symbol_templates: Optional[Dict[str, str]] = None) -> str:
    """Convert a Hoogle+ Program (PSymbol / PApp / PFun) into a valid Python expression string."""
    templates = symbol_templates or {}
    c = prog.content
    if isinstance(c, PSymbol):
        if c.name in templates:
            return templates[c.name]
        return c.name

    if isinstance(c, PApp):
        rendered_args = [emit_python_expr(a, templates) for a in c.args]
        if c.fun == "fst" and len(rendered_args) == 1:
            return f"({rendered_args[0]})[0]"
        if c.fun == "snd" and len(rendered_args) == 1:
            return f"({rendered_args[0]})[1]"
        if c.fun == "Pair" and len(rendered_args) == 2:
            return f"({rendered_args[0]}, {rendered_args[1]})"
        if c.fun == "Cons" and len(rendered_args) == 2:
            return f"([{rendered_args[0]}] + list({rendered_args[1]}))"
        if c.fun == "Nil" and len(rendered_args) == 0:
            return "[]"
        if c.fun in templates:
            tmpl = templates[c.fun]
            if "{0}" in tmpl or "{" in tmpl:
                return tmpl.format(*rendered_args)
            return f"{tmpl}({', '.join(rendered_args)})"
        return f"{c.fun}({', '.join(rendered_args)})"

    if isinstance(c, PFun):
        return f"(lambda {c.arg}: {emit_python_expr(c.body, templates)})"

    if isinstance(c, PIf):
        return (
            f"({emit_python_expr(c.then_branch, templates)} "
            f"if {emit_python_expr(c.cond, templates)} "
            f"else {emit_python_expr(c.else_branch, templates)})"
        )

    if isinstance(c, PLet):
        return f"(lambda {c.var}: {emit_python_expr(c.body, templates)})({emit_python_expr(c.defn, templates)})"

    raise ValueError(f"emit_python_expr: unhandled node {c!r}")


def emit_python_function(
    fn_name: str,
    param_names: Sequence[str],
    prog: Program,
    symbol_templates: Optional[Dict[str, str]] = None,
) -> str:
    """Wrap an emitted Python expression in `def <fn_name>(...): return ...` and AST-verify it."""
    expr_src = emit_python_expr(prog, symbol_templates=symbol_templates)
    raw = f"def {fn_name}({', '.join(param_names)}):\n    return {expr_src}\n"
    tree = ast.parse(raw)
    return ast.unparse(tree)


def compile_program_to_callable(
    fn_name: str,
    param_names: Sequence[str],
    prog: Program,
    exec_namespace: Dict[str, Any],
    symbol_templates: Optional[Dict[str, str]] = None,
) -> Tuple[str, Optional[Callable[..., Any]]]:
    """Compile a Hoogle+ Program into a live Python callable inside `exec_namespace`."""
    try:
        src = emit_python_function(fn_name, param_names, prog, symbol_templates=symbol_templates)
        ns = dict(exec_namespace)
        exec(compile(ast.parse(src), "<hoogle_plus_py>", "exec"), ns)
        fn = ns.get(fn_name)
        return src, (fn if callable(fn) else None)
    except Exception:
        return "", None
