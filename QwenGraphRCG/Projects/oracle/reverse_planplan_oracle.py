#!/usr/bin/env python3
"""Laboratory.data_synthesizer — Reverse-PlanPlan Oracle.

Parses any passing Python module + its test script via `ast`, masks
implementation bodies into an exact stub contract (preserving class/function
signatures and docstrings), preserves the real unit test as `fixed_test`,
and emits an oracle task JSON record.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path


def _format_args(args: ast.arguments) -> str:
    parts: list[str] = []
    pos_only = getattr(args, "posonlyargs", [])
    normal = list(args.args)
    all_pos = pos_only + normal
    num_pos = len(all_pos)
    defaults = list(args.defaults)
    default_offset = num_pos - len(defaults)

    for idx, arg in enumerate(all_pos):
        s = arg.arg
        if arg.annotation is not None:
            s += f": {ast.unparse(arg.annotation)}"
        if idx >= default_offset:
            s += f" = {ast.unparse(defaults[idx - default_offset])}"
        parts.append(s)
        if pos_only and idx == len(pos_only) - 1:
            parts.append("/")

    if args.vararg is not None:
        va = f"*{args.vararg.arg}"
        if args.vararg.annotation is not None:
            va += f": {ast.unparse(args.vararg.annotation)}"
        parts.append(va)
    elif args.kwonlyargs:
        parts.append("*")

    for kw, kw_def in zip(args.kwonlyargs, args.kw_defaults):
        s = kw.arg
        if kw.annotation is not None:
            s += f": {ast.unparse(kw.annotation)}"
        if kw_def is not None:
            s += f" = {ast.unparse(kw_def)}"
        parts.append(s)

    if args.kwarg is not None:
        kwa = f"**{args.kwarg.arg}"
        if args.kwarg.annotation is not None:
            kwa += f": {ast.unparse(args.kwarg.annotation)}"
        parts.append(kwa)
    return ", ".join(parts)


def _format_func_stub(fn: ast.FunctionDef | ast.AsyncFunctionDef, indent: str = "") -> str:
    prefix = "async def " if isinstance(fn, ast.AsyncFunctionDef) else "def "
    decs = [f"{indent}@{ast.unparse(d)}" for d in fn.decorator_list]
    ret = f" -> {ast.unparse(fn.returns)}" if fn.returns is not None else ""
    sig = f"{indent}{prefix}{fn.name}({_format_args(fn.args)}){ret}:"
    doc = ast.get_docstring(fn)
    tq = '"' * 3
    body_lines = [f"{indent}    {tq}{doc}{tq}"] if doc else []
    body_lines.append(f"{indent}    ...")
    return "\n".join(decs + [sig] + body_lines)


def synthesize_oracle_record(module_path: str | Path, test_path: str | Path, node_id: str = "oracle.task") -> dict:
    mod_p = Path(module_path)
    test_p = Path(test_path)
    mod_src = mod_p.read_text(encoding="utf-8")
    test_src = test_p.read_text(encoding="utf-8")
    tree = ast.parse(mod_src, filename=str(mod_p))

    stub_blocks: list[str] = []
    symbols: list[str] = []
    masked_bodies = 0
    tq = '"' * 3

    mod_doc = ast.get_docstring(tree)
    if mod_doc:
        stub_blocks.append(f"{tq}{mod_doc}{tq}")

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            stub_blocks.append(ast.unparse(node))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            symbols.append(node.name)
            masked_bodies += 1
            stub_blocks.append(_format_func_stub(node))
        elif isinstance(node, ast.ClassDef):
            symbols.append(node.name)
            bases = f"({', '.join(ast.unparse(b) for b in node.bases)})" if node.bases else ""
            decs = [f"@{ast.unparse(d)}" for d in node.decorator_list]
            cls_lines = decs + [f"class {node.name}{bases}:"]
            cls_doc = ast.get_docstring(node)
            if cls_doc:
                cls_lines.append(f"    {tq}{cls_doc}{tq}")
            methods = [n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            if not methods:
                cls_lines.append("    ...")
            else:
                for m in methods:
                    symbols.append(f"{node.name}.{m.name}")
                    masked_bodies += 1
                    cls_lines.append(_format_func_stub(m, indent="    "))
            stub_blocks.append("\n".join(cls_lines))

    stub_contract = "\n\n".join(stub_blocks) + "\n"
    return {
        "node_id": node_id,
        "module_path": str(mod_p),
        "test_path": str(test_p),
        "module_sha256": hashlib.sha256(mod_src.encode("utf-8")).hexdigest(),
        "symbols": symbols,
        "masked_body_count": masked_bodies,
        "stub_contract": stub_contract,
        "fixed_test": test_src,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Reverse-PlanPlan Oracle synthesizer")
    ap.add_argument("--module", required=True, help="Path to passing Python module")
    ap.add_argument("--test", required=True, help="Path to deterministic unit test script")
    ap.add_argument("--node-id", default="oracle.task", help="Target PlanPlan node id")
    ap.add_argument("--out", default="", help="Optional output JSON file")
    args = ap.parse_args()

    record = synthesize_oracle_record(args.module, args.test, node_id=args.node_id)
    out_text = json.dumps(record, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(out_text, encoding="utf-8")
    else:
        print(out_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
