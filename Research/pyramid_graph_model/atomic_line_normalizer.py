"""Hard-coded deterministic AST atomic-line normalizer (zero LLM calls).

Transforms compact Python expressions (nested calls, chained inline ternaries,
short-circuit compound boolean guards, and compound ``while`` conditions) into
1-operation-per-line atomic statements with 100% behavioral equivalence and
strict idempotence: ``normalize_to_atomic_lines(normalize_to_atomic_lines(s))
== normalize_to_atomic_lines(s)``.
"""

from __future__ import annotations

import ast
from typing import Dict, List, Optional, Sequence, Set, Tuple

_NESTING_EXPR_TYPES = (
    ast.Call,
    ast.IfExp,
    ast.BinOp,
    ast.Compare,
    ast.Subscript,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Tuple,
    ast.List,
    ast.Dict,
    ast.Set,
    ast.JoinedStr,
)
_LAZY_SCOPE_TYPES = (
    ast.Lambda,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)


def _contains_any_node(node: ast.AST, node_types: Tuple[type, ...]) -> bool:
    """Return True if *node* or any inner AST node (outside lazy scopes) matches *node_types*."""
    if isinstance(node, node_types):
        return True
    if isinstance(node, _LAZY_SCOPE_TYPES):
        return False
    for sub in ast.iter_child_nodes(node):
        if _contains_any_node(sub, node_types):
            return True
    return False


def _count_nested_calls_in_expr(node: ast.AST) -> int:
    """Count ``ast.Call`` nodes inside *node* enclosed by another expression operator or call."""
    count = 0

    def _visit_expr(sub_node: ast.AST, has_enclosing_expr: bool) -> None:
        nonlocal count
        if isinstance(sub_node, _LAZY_SCOPE_TYPES):
            return
        if isinstance(sub_node, ast.Call):
            if has_enclosing_expr:
                count += 1
            _visit_expr(sub_node.func, True)
            for arg in sub_node.args:
                if isinstance(arg, ast.Starred):
                    _visit_expr(arg.value, True)
                else:
                    _visit_expr(arg, True)
            for kw in sub_node.keywords:
                _visit_expr(kw.value, True)
            return
        next_enclosing = has_enclosing_expr or isinstance(sub_node, _NESTING_EXPR_TYPES)
        for sub in ast.iter_child_nodes(sub_node):
            if isinstance(sub, ast.expr):
                _visit_expr(sub, next_enclosing)
            elif isinstance(sub, ast.slice if hasattr(ast, "slice") else ()) or isinstance(sub, ast.FormattedValue):
                _visit_expr(sub.value if isinstance(sub, ast.FormattedValue) else sub, next_enclosing)

    _visit_expr(node, False)
    return count


def count_nested_calls_in_expressions(code_str: str) -> int:
    """Count ``ast.Call`` nodes enclosed by another expression operator or call."""
    text = str(code_str or "")
    if not text.strip():
        return 0
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return 0

    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.stmt):
            for sub in ast.iter_child_nodes(node):
                if isinstance(sub, ast.expr):
                    count += _count_nested_calls_in_expr(sub)
    return count


def _boolop_clause_count(expr: ast.expr) -> int:
    if isinstance(expr, ast.BoolOp):
        return sum(_boolop_clause_count(v) for v in expr.values)
    return 1


def _should_decompose_boolop(expr: ast.BoolOp) -> bool:
    """Return True when a ``BoolOp`` must be decomposed under targeted mode."""
    if len(expr.values) >= 3 or _boolop_clause_count(expr) >= 3:
        return True
    if _count_nested_calls_in_expr(expr) > 0:
        return True
    if _contains_any_node(expr, (ast.IfExp,)):
        return True
    return any(_contains_any_node(v, (ast.BoolOp,)) for v in expr.values)


def _has_complex_boolop(node: ast.AST) -> bool:
    if isinstance(node, _LAZY_SCOPE_TYPES):
        return False
    if isinstance(node, ast.BoolOp) and _should_decompose_boolop(node):
        return True
    return any(_has_complex_boolop(sub) for sub in ast.iter_child_nodes(node))


def _should_decompose_while_test(test_node: ast.expr) -> bool:
    """Return True when a ``while`` test must be decomposed under targeted mode."""
    return (
        _count_nested_calls_in_expr(test_node) > 0
        or _contains_any_node(test_node, (ast.IfExp,))
        or _has_complex_boolop(test_node)
    )


class _ScopeNameAllocator:
    """Deterministic per-scope fresh temporary name allocator."""

    def __init__(self, used_names: Set[str]) -> None:
        self.used_names: Set[str] = set(used_names)
        self._counters: Dict[str, int] = {}

    def fresh(self, prefix: str) -> str:
        idx = self._counters.get(prefix, 0) + 1
        while True:
            cand = f"{prefix}_{idx}"
            if cand not in self.used_names:
                self.used_names.add(cand)
                self._counters[prefix] = idx
                return cand
            idx += 1


def _collect_scope_names(node: ast.AST) -> Set[str]:
    """Collect every identifier bound or referenced anywhere within *node*."""
    names: Set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            names.add(sub.id)
        elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(sub.name)
        elif isinstance(sub, ast.arg):
            names.add(sub.arg)
        elif isinstance(sub, ast.ExceptHandler) and sub.name:
            names.add(sub.name)
        elif isinstance(sub, ast.alias):
            names.add(sub.asname or sub.name.split(".")[0])
        elif isinstance(sub, (ast.Global, ast.Nonlocal)):
            names.update(sub.names)
    return names


def _is_docstring_stmt(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _unfold_expr(
    expr: ast.expr,
    out_stmts: List[ast.stmt],
    alloc: _ScopeNameAllocator,
    *,
    allow_top_call: bool = False,
    targeted: bool = False,
) -> ast.expr:
    """Unfold nested calls, inline ``IfExp``, and value ``BoolOp`` into *out_stmts*."""
    if isinstance(expr, _LAZY_SCOPE_TYPES):
        return expr

    if isinstance(expr, ast.IfExp):
        test_expr = _unfold_expr(expr.test, out_stmts, alloc, allow_top_call=False, targeted=targeted)
        tmp_name = alloc.fresh("_step")
        body_stmts: List[ast.stmt] = []
        body_val = _unfold_expr(expr.body, body_stmts, alloc, allow_top_call=True, targeted=targeted)
        body_stmts.append(ast.Assign(targets=[ast.Name(id=tmp_name, ctx=ast.Store())], value=body_val))
        orelse_stmts: List[ast.stmt] = []
        orelse_val = _unfold_expr(expr.orelse, orelse_stmts, alloc, allow_top_call=True, targeted=targeted)
        orelse_stmts.append(ast.Assign(targets=[ast.Name(id=tmp_name, ctx=ast.Store())], value=orelse_val))
        raw_if = ast.If(test=test_expr, body=body_stmts, orelse=orelse_stmts)
        out_stmts.extend(_normalize_if_node(raw_if, alloc, pre_normalized_branches=True, targeted=targeted))
        return ast.Name(id=tmp_name, ctx=ast.Load())

    if isinstance(expr, ast.BoolOp):
        if targeted and not _should_decompose_boolop(expr):
            return expr
        tmp_name = alloc.fresh("_step")
        first_val = _unfold_expr(expr.values[0], out_stmts, alloc, allow_top_call=True, targeted=targeted)
        out_stmts.append(ast.Assign(targets=[ast.Name(id=tmp_name, ctx=ast.Store())], value=first_val))
        for val in expr.values[1:]:
            sub_stmts: List[ast.stmt] = []
            next_val = _unfold_expr(val, sub_stmts, alloc, allow_top_call=True, targeted=targeted)
            sub_stmts.append(ast.Assign(targets=[ast.Name(id=tmp_name, ctx=ast.Store())], value=next_val))
            guard: ast.expr = ast.Name(id=tmp_name, ctx=ast.Load())
            if isinstance(expr.op, ast.Or):
                guard = ast.UnaryOp(op=ast.Not(), operand=guard)
            out_stmts.append(ast.If(test=guard, body=sub_stmts, orelse=[]))
        return ast.Name(id=tmp_name, ctx=ast.Load())

    if isinstance(expr, ast.Call):
        new_func = _unfold_expr(expr.func, out_stmts, alloc, allow_top_call=False, targeted=targeted)
        new_args: List[ast.expr] = []
        for arg in expr.args:
            if isinstance(arg, ast.Starred):
                new_args.append(
                    ast.Starred(
                        value=_unfold_expr(arg.value, out_stmts, alloc, allow_top_call=False, targeted=targeted),
                        ctx=arg.ctx,
                    )
                )
            else:
                new_args.append(_unfold_expr(arg, out_stmts, alloc, allow_top_call=False, targeted=targeted))
        new_keywords: List[ast.keyword] = []
        for kw in expr.keywords:
            new_keywords.append(
                ast.keyword(
                    arg=kw.arg,
                    value=_unfold_expr(kw.value, out_stmts, alloc, allow_top_call=False, targeted=targeted),
                )
            )
        rebuilt = ast.Call(func=new_func, args=new_args, keywords=new_keywords)
        if allow_top_call:
            return rebuilt
        tmp_name = alloc.fresh("_step")
        out_stmts.append(ast.Assign(targets=[ast.Name(id=tmp_name, ctx=ast.Store())], value=rebuilt))
        return ast.Name(id=tmp_name, ctx=ast.Load())

    if isinstance(expr, ast.BinOp):
        return ast.BinOp(
            left=_unfold_expr(expr.left, out_stmts, alloc, allow_top_call=False, targeted=targeted),
            op=expr.op,
            right=_unfold_expr(expr.right, out_stmts, alloc, allow_top_call=False, targeted=targeted),
        )
    if isinstance(expr, ast.UnaryOp):
        return ast.UnaryOp(
            op=expr.op,
            operand=_unfold_expr(expr.operand, out_stmts, alloc, allow_top_call=False, targeted=targeted),
        )
    if isinstance(expr, ast.Compare):
        new_left = _unfold_expr(expr.left, out_stmts, alloc, allow_top_call=False, targeted=targeted)
        if len(expr.comparators) == 1:
            new_comps = [_unfold_expr(expr.comparators[0], out_stmts, alloc, allow_top_call=False, targeted=targeted)]
        else:
            new_comps = [
                c
                if _contains_any_node(c, (ast.Call, ast.IfExp, ast.BoolOp))
                else _unfold_expr(c, out_stmts, alloc, allow_top_call=False, targeted=targeted)
                for c in expr.comparators
            ]
        return ast.Compare(left=new_left, ops=list(expr.ops), comparators=new_comps)
    if isinstance(expr, ast.Subscript):
        return ast.Subscript(
            value=_unfold_expr(expr.value, out_stmts, alloc, allow_top_call=False, targeted=targeted),
            slice=_unfold_expr(expr.slice, out_stmts, alloc, allow_top_call=False, targeted=targeted),
            ctx=expr.ctx,
        )
    if isinstance(expr, ast.Slice):
        return ast.Slice(
            lower=_unfold_expr(expr.lower, out_stmts, alloc, targeted=targeted) if expr.lower is not None else None,
            upper=_unfold_expr(expr.upper, out_stmts, alloc, targeted=targeted) if expr.upper is not None else None,
            step=_unfold_expr(expr.step, out_stmts, alloc, targeted=targeted) if expr.step is not None else None,
        )
    if isinstance(expr, ast.Attribute):
        return ast.Attribute(
            value=_unfold_expr(expr.value, out_stmts, alloc, allow_top_call=False, targeted=targeted),
            attr=expr.attr,
            ctx=expr.ctx,
        )
    if isinstance(expr, ast.Tuple):
        return ast.Tuple(
            elts=[_unfold_expr(e, out_stmts, alloc, allow_top_call=False, targeted=targeted) for e in expr.elts],
            ctx=expr.ctx,
        )
    if isinstance(expr, ast.List):
        return ast.List(
            elts=[_unfold_expr(e, out_stmts, alloc, allow_top_call=False, targeted=targeted) for e in expr.elts],
            ctx=expr.ctx,
        )
    if isinstance(expr, ast.Set):
        return ast.Set(
            elts=[_unfold_expr(e, out_stmts, alloc, allow_top_call=False, targeted=targeted) for e in expr.elts]
        )
    if isinstance(expr, ast.Dict):
        return ast.Dict(
            keys=[
                (_unfold_expr(k, out_stmts, alloc, targeted=targeted) if k is not None else None) for k in expr.keys
            ],
            values=[_unfold_expr(v, out_stmts, alloc, targeted=targeted) for v in expr.values],
        )
    if isinstance(expr, ast.JoinedStr):
        new_vals: List[ast.expr] = []
        for v in expr.values:
            if isinstance(v, ast.FormattedValue):
                new_vals.append(
                    ast.FormattedValue(
                        value=_unfold_expr(v.value, out_stmts, alloc, allow_top_call=False, targeted=targeted),
                        conversion=v.conversion,
                        format_spec=(
                            _unfold_expr(v.format_spec, out_stmts, alloc, targeted=targeted)
                            if v.format_spec is not None
                            else None
                        ),
                    )
                )
            else:
                new_vals.append(v)
        return ast.JoinedStr(values=new_vals)
    if isinstance(expr, ast.Await):
        return ast.Await(
            value=_unfold_expr(expr.value, out_stmts, alloc, allow_top_call=allow_top_call, targeted=targeted)
        )
    if isinstance(expr, ast.Yield):
        return ast.Yield(
            value=_unfold_expr(expr.value, out_stmts, alloc, targeted=targeted) if expr.value is not None else None
        )
    if isinstance(expr, ast.YieldFrom):
        return ast.YieldFrom(value=_unfold_expr(expr.value, out_stmts, alloc, targeted=targeted))
    if isinstance(expr, ast.Starred):
        return ast.Starred(value=_unfold_expr(expr.value, out_stmts, alloc, targeted=targeted), ctx=expr.ctx)
    return expr


def _eval_bool_condition_into(
    test_node: ast.expr,
    cond_name: str,
    out_stmts: List[ast.stmt],
    alloc: _ScopeNameAllocator,
    *,
    targeted: bool = False,
) -> None:
    """Emit short-circuit atomic statements evaluating truthiness of *test_node* into *cond_name*."""
    if isinstance(test_node, ast.BoolOp):
        _eval_bool_condition_into(test_node.values[0], cond_name, out_stmts, alloc, targeted=targeted)
        for next_clause in test_node.values[1:]:
            inner_stmts: List[ast.stmt] = []
            _eval_bool_condition_into(next_clause, cond_name, inner_stmts, alloc, targeted=targeted)
            guard: ast.expr = ast.Name(id=cond_name, ctx=ast.Load())
            if isinstance(test_node.op, ast.Or):
                guard = ast.UnaryOp(op=ast.Not(), operand=guard)
            out_stmts.append(ast.If(test=guard, body=inner_stmts, orelse=[]))
        return

    clause_expr = _unfold_expr(test_node, out_stmts, alloc, allow_top_call=False, targeted=targeted)
    bool_call = ast.Call(func=ast.Name(id="bool", ctx=ast.Load()), args=[clause_expr], keywords=[])
    out_stmts.append(ast.Assign(targets=[ast.Name(id=cond_name, ctx=ast.Store())], value=bool_call))


def _normalize_if_node(
    stmt: ast.If,
    alloc: _ScopeNameAllocator,
    *,
    pre_normalized_branches: bool = False,
    targeted: bool = False,
) -> List[ast.stmt]:
    """Normalize an ``ast.If`` statement while preserving exact short-circuit semantics."""
    norm_body = (
        list(stmt.body)
        if pre_normalized_branches
        else _normalize_suite(stmt.body, alloc, allow_docstring=False, targeted=targeted)
    )
    norm_orelse = (
        list(stmt.orelse)
        if pre_normalized_branches
        else _normalize_suite(stmt.orelse, alloc, allow_docstring=False, targeted=targeted)
    )

    if isinstance(stmt.test, ast.BoolOp):
        if targeted and not _should_decompose_boolop(stmt.test):
            return [ast.If(test=stmt.test, body=norm_body, orelse=norm_orelse)]
        out: List[ast.stmt] = []
        cond_name = alloc.fresh("_cond")
        _eval_bool_condition_into(stmt.test, cond_name, out, alloc, targeted=targeted)
        out.append(ast.If(test=ast.Name(id=cond_name, ctx=ast.Load()), body=norm_body, orelse=norm_orelse))
        return out

    if targeted and isinstance(stmt.test, ast.Call):
        out = []
        new_test = _unfold_expr(stmt.test, out, alloc, allow_top_call=True, targeted=True)
        out.append(ast.If(test=new_test, body=norm_body, orelse=norm_orelse))
        return out

    if _contains_any_node(stmt.test, (ast.Call, ast.IfExp, ast.BoolOp)):
        out = []
        new_test = _unfold_expr(stmt.test, out, alloc, allow_top_call=False, targeted=targeted)
        out.append(ast.If(test=new_test, body=norm_body, orelse=norm_orelse))
        return out

    return [ast.If(test=stmt.test, body=norm_body, orelse=norm_orelse)]


def _normalize_target_expr(
    target: ast.expr,
    out_stmts: List[ast.stmt],
    alloc: _ScopeNameAllocator,
    *,
    targeted: bool = False,
) -> ast.expr:
    if isinstance(target, ast.Name):
        return target
    if isinstance(target, ast.Subscript):
        return ast.Subscript(
            value=_unfold_expr(target.value, out_stmts, alloc, allow_top_call=False, targeted=targeted),
            slice=_unfold_expr(target.slice, out_stmts, alloc, allow_top_call=False, targeted=targeted),
            ctx=target.ctx,
        )
    if isinstance(target, ast.Attribute):
        return ast.Attribute(
            value=_unfold_expr(target.value, out_stmts, alloc, allow_top_call=False, targeted=targeted),
            attr=target.attr,
            ctx=target.ctx,
        )
    if isinstance(target, (ast.Tuple, ast.List)):
        cls = ast.Tuple if isinstance(target, ast.Tuple) else ast.List
        return cls(
            elts=[_normalize_target_expr(e, out_stmts, alloc, targeted=targeted) for e in target.elts],
            ctx=target.ctx,
        )
    if isinstance(target, ast.Starred):
        return ast.Starred(
            value=_normalize_target_expr(target.value, out_stmts, alloc, targeted=targeted),
            ctx=target.ctx,
        )
    return target


def _normalize_stmt(stmt: ast.stmt, alloc: _ScopeNameAllocator, *, targeted: bool = False) -> List[ast.stmt]:
    """Normalize a single statement into a sequence of atomic AST statements."""
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
        fn_alloc = _ScopeNameAllocator(alloc.used_names | _collect_scope_names(stmt))
        new_body = _normalize_suite(stmt.body, fn_alloc, allow_docstring=True, targeted=targeted)
        stmt_copy = type(stmt)(
            name=stmt.name,
            args=stmt.args,
            body=new_body,
            decorator_list=list(stmt.decorator_list),
            returns=stmt.returns,
            type_comment=stmt.type_comment,
            type_params=getattr(stmt, "type_params", []),
        )
        return [stmt_copy]

    if isinstance(stmt, ast.ClassDef):
        cls_alloc = _ScopeNameAllocator(alloc.used_names | _collect_scope_names(stmt))
        new_body = _normalize_suite(stmt.body, cls_alloc, allow_docstring=True, targeted=targeted)
        return [
            ast.ClassDef(
                name=stmt.name,
                bases=list(stmt.bases),
                keywords=list(stmt.keywords),
                body=new_body,
                decorator_list=list(stmt.decorator_list),
                type_params=getattr(stmt, "type_params", []),
            )
        ]

    if isinstance(stmt, ast.If):
        return _normalize_if_node(stmt, alloc, targeted=targeted)

    if isinstance(stmt, ast.While):
        norm_body = _normalize_suite(stmt.body, alloc, allow_docstring=False, targeted=targeted)
        norm_orelse = _normalize_suite(stmt.orelse, alloc, allow_docstring=False, targeted=targeted)
        should_decompose = (
            _should_decompose_while_test(stmt.test)
            if targeted
            else _contains_any_node(stmt.test, (ast.BoolOp, ast.Call, ast.IfExp))
        )
        if not norm_orelse and should_decompose:
            wcond = alloc.fresh("_wcond")
            loop_prefix: List[ast.stmt] = []
            _eval_bool_condition_into(stmt.test, wcond, loop_prefix, alloc, targeted=targeted)
            loop_prefix.append(
                ast.If(
                    test=ast.UnaryOp(op=ast.Not(), operand=ast.Name(id=wcond, ctx=ast.Load())),
                    body=[ast.Break()],
                    orelse=[],
                )
            )
            return [ast.While(test=ast.Constant(value=True), body=loop_prefix + norm_body, orelse=[])]
        return [ast.While(test=stmt.test, body=norm_body, orelse=norm_orelse)]

    if isinstance(stmt, (ast.For, ast.AsyncFor)):
        out: List[ast.stmt] = []
        new_iter = _unfold_expr(stmt.iter, out, alloc, allow_top_call=True, targeted=targeted)
        norm_body = _normalize_suite(stmt.body, alloc, allow_docstring=False, targeted=targeted)
        norm_orelse = _normalize_suite(stmt.orelse, alloc, allow_docstring=False, targeted=targeted)
        out.append(
            type(stmt)(
                target=stmt.target,
                iter=new_iter,
                body=norm_body,
                orelse=norm_orelse,
                type_comment=stmt.type_comment,
            )
        )
        return out

    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        out = []
        new_items: List[ast.withitem] = []
        for item in stmt.items:
            new_items.append(
                ast.withitem(
                    context_expr=_unfold_expr(item.context_expr, out, alloc, allow_top_call=True, targeted=targeted),
                    optional_vars=item.optional_vars,
                )
            )
        norm_body = _normalize_suite(stmt.body, alloc, allow_docstring=False, targeted=targeted)
        out.append(type(stmt)(items=new_items, body=norm_body, type_comment=stmt.type_comment))
        return out

    if isinstance(stmt, ast.Try):
        return [
            ast.Try(
                body=_normalize_suite(stmt.body, alloc, allow_docstring=False, targeted=targeted),
                handlers=[
                    ast.ExceptHandler(
                        type=h.type,
                        name=h.name,
                        body=_normalize_suite(h.body, alloc, allow_docstring=False, targeted=targeted),
                    )
                    for h in stmt.handlers
                ],
                orelse=_normalize_suite(stmt.orelse, alloc, allow_docstring=False, targeted=targeted),
                finalbody=_normalize_suite(stmt.finalbody, alloc, allow_docstring=False, targeted=targeted),
            )
        ]

    if isinstance(stmt, ast.Assign):
        out = []
        if targeted:
            allow_call = not any(
                _contains_any_node(t, (ast.Call, ast.IfExp, ast.BoolOp)) for t in stmt.targets
            )
        else:
            allow_call = len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)
        new_val = _unfold_expr(stmt.value, out, alloc, allow_top_call=allow_call, targeted=targeted)
        new_targets = [_normalize_target_expr(t, out, alloc, targeted=targeted) for t in stmt.targets]
        out.append(ast.Assign(targets=new_targets, value=new_val, type_comment=stmt.type_comment))
        return out

    if isinstance(stmt, ast.AnnAssign):
        out = []
        allow_call = (
            not _contains_any_node(stmt.target, (ast.Call, ast.IfExp, ast.BoolOp))
            if targeted
            else isinstance(stmt.target, ast.Name)
        )
        new_val = (
            _unfold_expr(stmt.value, out, alloc, allow_top_call=allow_call, targeted=targeted)
            if stmt.value is not None
            else None
        )
        new_target = _normalize_target_expr(stmt.target, out, alloc, targeted=targeted)
        out.append(
            ast.AnnAssign(
                target=new_target,
                annotation=stmt.annotation,
                value=new_val,
                simple=stmt.simple,
            )
        )
        return out

    if isinstance(stmt, ast.AugAssign):
        out = []
        allow_call = (
            not _contains_any_node(stmt.target, (ast.Call, ast.IfExp, ast.BoolOp))
            if targeted
            else False
        )
        new_val = _unfold_expr(stmt.value, out, alloc, allow_top_call=allow_call, targeted=targeted)
        new_target = _normalize_target_expr(stmt.target, out, alloc, targeted=targeted)
        out.append(ast.AugAssign(target=new_target, op=stmt.op, value=new_val))
        return out

    if isinstance(stmt, ast.Expr):
        if _is_docstring_stmt(stmt):
            return [stmt]
        out = []
        new_val = _unfold_expr(stmt.value, out, alloc, allow_top_call=True, targeted=targeted)
        out.append(ast.Expr(value=new_val))
        return out

    if isinstance(stmt, ast.Return):
        if stmt.value is None:
            return [stmt]
        out = []
        new_val = _unfold_expr(stmt.value, out, alloc, allow_top_call=True, targeted=targeted)
        out.append(ast.Return(value=new_val))
        return out

    if isinstance(stmt, ast.Raise):
        out = []
        new_exc = (
            _unfold_expr(stmt.exc, out, alloc, allow_top_call=True, targeted=targeted)
            if stmt.exc is not None
            else None
        )
        new_cause = (
            _unfold_expr(stmt.cause, out, alloc, allow_top_call=True, targeted=targeted)
            if stmt.cause is not None
            else None
        )
        out.append(ast.Raise(exc=new_exc, cause=new_cause))
        return out

    if isinstance(stmt, ast.Assert):
        out = []
        new_test = _unfold_expr(stmt.test, out, alloc, allow_top_call=targeted, targeted=targeted)
        out.append(ast.Assert(test=new_test, msg=stmt.msg))
        return out

    return [stmt]


def _normalize_suite(
    stmts: Sequence[ast.stmt],
    alloc: _ScopeNameAllocator,
    *,
    allow_docstring: bool,
    targeted: bool = False,
) -> List[ast.stmt]:
    out: List[ast.stmt] = []
    for idx, stmt in enumerate(stmts):
        if allow_docstring and idx == 0 and _is_docstring_stmt(stmt):
            out.append(stmt)
            continue
        out.extend(_normalize_stmt(stmt, alloc, targeted=targeted))
    return out


def normalize_to_atomic_lines(code_str: str, *, mode: str = "strict") -> str:
    """Normalize Python code into atomic 1-operation-per-line AST form.

    Modes:
    - ``"off"``: return *code_str* unchanged.
    - ``"strict"``: full ANF normalization (default, backward-compatible).
    - ``"targeted"``: atomic-line policy (0 nested calls, 0 inline ``IfExp``)
      without introducing temp-variable ladders for clean simple statements.

    Guarantees behavioral equivalence and idempotence. If *code_str* is empty
    or fails to parse, returns *code_str* unchanged.
    """
    mode_norm = str(mode or "strict").strip().lower()
    if mode_norm == "off":
        return code_str
    if mode_norm not in ("strict", "targeted"):
        raise ValueError(f"Unsupported atomic line normalizer mode: {mode!r}")
    targeted = mode_norm == "targeted"

    raw = str(code_str or "")
    if not raw.strip():
        return raw
    try:
        tree = ast.parse(raw)
    except SyntaxError:
        return raw

    module_alloc = _ScopeNameAllocator(_collect_scope_names(tree))
    new_body = _normalize_suite(tree.body, module_alloc, allow_docstring=True, targeted=targeted)
    new_tree = ast.Module(body=new_body, type_ignores=list(getattr(tree, "type_ignores", [])))
    if ast.dump(tree) == ast.dump(new_tree):
        return raw if raw.endswith("\n") else (raw + "\n")
    ast.fix_missing_locations(new_tree)
    formatted = ast.unparse(new_tree).rstrip() + "\n"
    ast.parse(formatted)
    return formatted


__all__ = [
    "count_nested_calls_in_expressions",
    "normalize_to_atomic_lines",
]
