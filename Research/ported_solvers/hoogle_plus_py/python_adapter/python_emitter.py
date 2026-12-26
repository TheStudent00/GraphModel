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
        if c.fun == "Tuple0" and len(rendered_args) == 0:
            return "()"
        if c.fun.startswith("Tuple") and c.fun[5:].isdigit() and len(rendered_args) == int(c.fun[5:]):
            if len(rendered_args) == 1:
                return f"({rendered_args[0]},)"
            return f"({', '.join(rendered_args)})"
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


def _sanitize_signature_header(
    fn_name: str,
    param_names: Sequence[str],
    signature_line: Optional[str] = None,
    exec_namespace: Optional[Dict[str, Any]] = None,
) -> str:
    """Build a safe `def <fn_name>(...):` header preserving defaults and keyword-only `*`."""
    if signature_line:
        sig_clean = signature_line.strip()
        if not sig_clean.endswith(":"):
            sig_clean = sig_clean + ":"
        try:
            tree = ast.parse(f"{sig_clean}\n    pass\n")
            fn_def = tree.body[0]
            if isinstance(fn_def, ast.FunctionDef):
                # Strip annotations (may reference unimported typing aliases) and test defaults in exec_namespace
                fn_def.name = fn_name
                fn_def.returns = None
                for a in (
                    list(fn_def.args.posonlyargs)
                    + list(fn_def.args.args)
                    + list(fn_def.args.kwonlyargs)
                    + ([fn_def.args.vararg] if fn_def.args.vararg else [])
                    + ([fn_def.args.kwarg] if fn_def.args.kwarg else [])
                ):
                    a.annotation = None
                ns = dict(exec_namespace or {})
                for idx, d in enumerate(list(fn_def.args.defaults)):
                    try:
                        eval(compile(ast.Expression(d), "<sig_default>", "eval"), ns)
                    except Exception:
                        fn_def.args.defaults[idx] = ast.Constant(value=None)
                for idx, d in enumerate(list(fn_def.args.kw_defaults)):
                    if d is not None:
                        try:
                            eval(compile(ast.Expression(d), "<sig_kw_default>", "eval"), ns)
                        except Exception:
                            fn_def.args.kw_defaults[idx] = ast.Constant(value=None)
                header_src = ast.unparse(fn_def).splitlines()[0]
                return header_src
        except Exception:
            pass
    return f"def {fn_name}({', '.join(param_names)}):"


def emit_python_function(
    fn_name: str,
    param_names: Sequence[str],
    prog: Program,
    symbol_templates: Optional[Dict[str, str]] = None,
    signature_line: Optional[str] = None,
    exec_namespace: Optional[Dict[str, Any]] = None,
) -> str:
    """Wrap an emitted Python expression in `def <fn_name>(...): return ...` and AST-verify it."""
    expr_src = emit_python_expr(prog, symbol_templates=symbol_templates)
    header = _sanitize_signature_header(
        fn_name, param_names, signature_line=signature_line, exec_namespace=exec_namespace
    )
    raw = f"{header}\n    return {expr_src}\n"
    tree = ast.parse(raw)
    return ast.unparse(tree)


def compile_program_to_callable(
    fn_name: str,
    param_names: Sequence[str],
    prog: Program,
    exec_namespace: Dict[str, Any],
    symbol_templates: Optional[Dict[str, str]] = None,
    signature_line: Optional[str] = None,
) -> Tuple[str, Optional[Callable[..., Any]]]:
    """Compile a Hoogle+ Program into a live Python callable inside `exec_namespace`."""
    try:
        src = emit_python_function(
            fn_name,
            param_names,
            prog,
            symbol_templates=symbol_templates,
            signature_line=signature_line,
            exec_namespace=exec_namespace,
        )
        ns = dict(exec_namespace)
        exec(compile(ast.parse(src), "<hoogle_plus_py>", "exec"), ns)
        fn = ns.get(fn_name)
        return src, (fn if callable(fn) else None)
    except Exception:
        return "", None
