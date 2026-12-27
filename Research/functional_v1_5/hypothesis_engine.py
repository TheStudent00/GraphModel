"""LLM Step A (RCG solve), Step B (structured hypotheses), and probe-gated semantic reframing."""

from __future__ import annotations

import ast
import copy
import difflib
import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


def loop_sketch_fingerprint(sketch: Dict[str, Any]) -> str:
    """Stable canonical fingerprint for deduplicating active and falsified loop sketches."""
    key_obj = {
        "iterator_expr": str(sketch.get("iterator_expr") or "").strip(),
        "loop_var": str(sketch.get("loop_var") or "").strip(),
        "accumulator_init": str(sketch.get("accumulator_init") or "").strip(),
        "combine_expr": str(sketch.get("combine_expr") or "").strip(),
    }
    raw = json.dumps(key_obj, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def sanitize_loop_sketches(
    raw_sketches: Any,
    param_names: Sequence[str],
    *,
    falsified_ids: Sequence[str] = (),
    falsified_fps: Sequence[str] = (),
    max_sketches: int = 2,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    """Validate and normalize at most `max_sketches` LLM loop sketches, skipping falsified ones."""
    if not isinstance(raw_sketches, (list, tuple)):
        return [], []
    bad_ids: Set[str] = {str(x).strip() for x in falsified_ids if str(x).strip()}
    bad_fps: Set[str] = {str(x).strip() for x in falsified_fps if str(x).strip()}
    seen_fps: Set[str] = set()
    accepted: List[Dict[str, Any]] = []
    skipped: List[Dict[str, str]] = []

    for idx, item in enumerate(raw_sketches):
        if len(accepted) >= max_sketches:
            break
        if not isinstance(item, dict):
            skipped.append({"sketch_id": f"idx_{idx}", "reason": "not_a_dict"})
            continue
        iterator_expr = str(item.get("iterator_expr") or "").strip()
        loop_var = str(item.get("loop_var") or "x").strip() or "x"
        acc_init = str(item.get("accumulator_init") if item.get("accumulator_init") is not None else "[]").strip() or "[]"
        combine_expr = str(item.get("combine_expr") or "").strip()
        hole_desc = str(item.get("hole_description") or "").strip()
        template_code = str(item.get("template_code") or "").strip()

        if not iterator_expr:
            skipped.append({"sketch_id": str(item.get("sketch_id") or f"idx_{idx}"), "reason": "empty_iterator_expr"})
            continue
        try:
            ast.parse(iterator_expr, mode="eval")
        except SyntaxError:
            skipped.append({"sketch_id": str(item.get("sketch_id") or f"idx_{idx}"), "reason": "invalid_iterator_syntax"})
            continue
        try:
            ast.parse(acc_init, mode="eval")
        except SyntaxError:
            acc_init = "[]"
        try:
            ast.parse(f"for {loop_var} in {iterator_expr}:\n    pass")
        except SyntaxError:
            skipped.append({"sketch_id": str(item.get("sketch_id") or f"idx_{idx}"), "reason": "invalid_loop_var_syntax"})
            continue

        norm = {
            "iterator_expr": iterator_expr,
            "loop_var": loop_var,
            "accumulator_init": acc_init,
            "combine_expr": combine_expr,
            "hole_description": hole_desc,
            "template_code": template_code,
        }
        fp = loop_sketch_fingerprint(norm)
        sketch_id = str(item.get("sketch_id") or f"ls_{fp}").strip() or f"ls_{fp}"
        norm["sketch_id"] = sketch_id
        norm["fingerprint"] = fp
        norm["param_names"] = list(param_names)

        if sketch_id in bad_ids or fp in bad_fps:
            skipped.append({"sketch_id": sketch_id, "reason": "previously_falsified"})
            continue
        if fp in seen_fps:
            skipped.append({"sketch_id": sketch_id, "reason": "duplicate"})
            continue
        seen_fps.add(fp)
        accepted.append(norm)

    return accepted, skipped


def _parse_sig_details(sig: str, param_names: Sequence[str]) -> Dict[str, Any]:
    """Parse positional args, keyword-only args, and safe literal defaults from a Python signature."""
    pos_args: List[str] = []
    kwonly_args: List[str] = []
    defaults: Dict[str, Any] = {}
    kw_defaults: Dict[str, Any] = {}
    try:
        tree = ast.parse(f"{sig}\n    pass")
        fn = tree.body[0]
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            pos_args = [a.arg for a in fn.args.args]
            kwonly_args = [a.arg for a in fn.args.kwonlyargs]
            n_def = len(fn.args.defaults)
            if n_def:
                for pname, dnode in zip(pos_args[-n_def:], fn.args.defaults):
                    try:
                        defaults[pname] = ast.literal_eval(dnode)
                    except Exception:
                        pass
            for karg, dnode in zip(fn.args.kwonlyargs, fn.args.kw_defaults):
                if dnode is not None:
                    try:
                        kw_defaults[karg.arg] = ast.literal_eval(dnode)
                    except Exception:
                        pass
    except SyntaxError:
        pos_args = list(param_names)
    all_params = pos_args + kwonly_args
    if not all_params:
        all_params = list(param_names)
        pos_args = list(param_names)
    return {
        "pos_args": pos_args,
        "kwonly_args": kwonly_args,
        "all_params": all_params,
        "defaults": defaults,
        "kw_defaults": kw_defaults,
    }


def _extract_python_code(raw_text: str, fn_name: str) -> str:
    """Extract clean syntax-valid Python code defining `fn_name` from an LLM reply."""
    txt = str(raw_text or "").strip()
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    candidates = list(reversed(blocks)) + [txt]
    for cand in candidates:
        c = cand.strip()
        if not c:
            continue
        try:
            tree = ast.parse(c)
            if any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == fn_name for n in tree.body):
                return c
        except SyntaxError:
            continue
    # Fallback: try slicing from `def <fn_name>`
    m = re.search(rf"(?:^|\n)((?:from\s+.*\n|import\s+.*\n)*def\s+{re.escape(fn_name)}\b.*)", txt, flags=re.DOTALL)
    if m:
        snippet = m.group(1).strip()
        lines = snippet.splitlines()
        while lines:
            try:
                ast.parse("\n".join(lines))
                return "\n".join(lines)
            except SyntaxError:
                lines.pop()
    return txt


def _ast_similarity(code_a: str, code_b: str) -> float:
    """Structural AST dump similarity in [0.0, 1.0]."""
    if not code_a.strip() or not code_b.strip():
        return 0.0
    try:
        da = ast.dump(ast.parse(code_a), include_attributes=False)
        db = ast.dump(ast.parse(code_b), include_attributes=False)
        return round(difflib.SequenceMatcher(None, da, db).ratio(), 4)
    except SyntaxError:
        return round(difflib.SequenceMatcher(None, code_a.strip(), code_b.strip()).ratio(), 4)


def _perturb_output_value(val: Any) -> Any:
    """Construct a same-shape contradicting output to test evidence sensitivity."""
    if isinstance(val, bool):
        return not val
    if isinstance(val, int):
        return -(val * 3 + 7)
    if isinstance(val, float):
        return round(-(val * 2.0 + 1.25), 6)
    if isinstance(val, str):
        return f"ALT::{val[::-1]}"
    if isinstance(val, bytes):
        return b"ALT::" + val[::-1]
    if isinstance(val, list):
        return list(reversed([_perturb_output_value(x) for x in val[:4]])) + ["__ALT__"]
    if isinstance(val, tuple):
        if val and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val):
            return tuple(round(float(x) * -2.0 + 1.5, 6) for x in val)
        return ("__ALT__",) + tuple(reversed(val))
    if isinstance(val, dict):
        return {"__alt__": len(val)}
    return "__ALT__"


def build_docstring_preserving_reframe(
    fn_name: str,
    signature: str,
    docstring: str,
    param_names: Sequence[str],
    examples: Sequence[Dict[str, Any]],
    *,
    package: str = "",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Reframe evocative trigger identifiers & domain words while PRESERVING every behavioral docstring rule."""
    sig_info = _parse_sig_details(signature, param_names)
    pos_args = sig_info["pos_args"]
    kwonly_args = sig_info["kwonly_args"]
    all_params = sig_info["all_params"]

    reframed_fn = "transform_record"
    orig_to_new = {p: f"arg_{i}" for i, p in enumerate(all_params)}
    new_to_orig = {v: k for k, v in orig_to_new.items()}

    # Build exact signature preserving keyword-only `*` and literal defaults
    pos_parts: List[str] = []
    for p in pos_args:
        np = orig_to_new[p]
        if p in sig_info["defaults"]:
            pos_parts.append(f"{np}={sig_info['defaults'][p]!r}")
        else:
            pos_parts.append(np)
    kw_parts: List[str] = []
    for p in kwonly_args:
        np = orig_to_new[p]
        if p in sig_info["kw_defaults"]:
            kw_parts.append(f"{np}={sig_info['kw_defaults'][p]!r}")
        else:
            kw_parts.append(np)
    sig_items = list(pos_parts)
    if kw_parts:
        sig_items.append("*")
        sig_items.extend(kw_parts)
    reframed_sig = f"def {reframed_fn}({', '.join(sig_items)}):"

    # Rewrite trigger domain/package/function/param nouns INSIDE the docstring while keeping EVERY rule intact!
    reframed_doc = str(docstring or "")
    # Replace function name and package name first
    if fn_name:
        reframed_doc = re.sub(rf"\b{re.escape(fn_name)}\b", reframed_fn, reframed_doc)
    if package and package.lower() not in ("stdlib", "unknown"):
        reframed_doc = re.sub(rf"\b{re.escape(package)}\b", "module_x", reframed_doc, flags=re.IGNORECASE)
    # Neutralize common high-gravity pretraining attractor phrases while keeping exact semantics
    phrase_swaps = [
        (r"\bcache\s+key\b", "output tuple"),
        (r"\bmemoize\b", "pack"),
        (r"\bfunction\s+arguments\b", "input elements"),
        (r"\bkeyword\s+arguments\b", "named entries"),
        (r"\bpositional\s+or\s+keyword\s+args\b", "positional indices or map keys"),
        (r"\bRGB\b", "triple_a"),
        (r"\bYIQ\b", "triple_b"),
        (r"\bRFC\s*2231\b", "wire_fmt"),
    ]
    for pat, repl in phrase_swaps:
        reframed_doc = re.sub(pat, repl, reframed_doc, flags=re.IGNORECASE)
    # Replace parameter identifiers carefully (longest first to avoid partial collisions)
    for orig_p in sorted(orig_to_new.keys(), key=len, reverse=True):
        reframed_doc = re.sub(rf"\b{re.escape(orig_p)}\b", orig_to_new[orig_p], reframed_doc)

    reframed_doc = (
        reframed_doc.strip()
        + "\nIMPORTANT: Follow the exact observed structural mapping in the verified examples below — "
        "do NOT assume any external library convention that contradicts the verified examples."
    )

    reframed_examples: List[Dict[str, Any]] = []
    for ex in examples:
        ins = ex.get("inputs") or {}
        reframed_examples.append(
            {
                "inputs": {orig_to_new.get(k, k): copy.deepcopy(v) for k, v in ins.items()},
                "output": copy.deepcopy(ex.get("output")),
            }
        )

    reframed_spec = {
        "fn_name": reframed_fn,
        "signature": reframed_sig,
        "docstring": reframed_doc,
        "param_names": [orig_to_new[p] for p in all_params],
        "examples": reframed_examples,
    }
    meta = {
        "orig_fn_name": fn_name,
        "orig_signature": signature,
        "reframed_fn_name": reframed_fn,
        "reframed_signature": reframed_sig,
        "orig_to_new": orig_to_new,
        "new_to_orig": new_to_orig,
        "sig_info": sig_info,
    }
    return reframed_spec, meta


class _RestoreReframedAST(ast.NodeTransformer):
    def __init__(self, meta: Dict[str, Any]) -> None:
        self.meta = meta
        self.reframed_fn = str(meta["reframed_fn_name"])
        self.orig_fn = str(meta["orig_fn_name"])
        self.new_to_orig: Dict[str, str] = dict(meta["new_to_orig"])

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        if node.name == self.reframed_fn:
            node.name = self.orig_fn
            for arg in node.args.args:
                if arg.arg in self.new_to_orig:
                    arg.arg = self.new_to_orig[arg.arg]
            for arg in node.args.kwonlyargs:
                if arg.arg in self.new_to_orig:
                    arg.arg = self.new_to_orig[arg.arg]
            if node.args.vararg and node.args.vararg.arg in self.new_to_orig:
                node.args.vararg.arg = self.new_to_orig[node.args.vararg.arg]
            if node.args.kwarg and node.args.kwarg.arg in self.new_to_orig:
                node.args.kwarg.arg = self.new_to_orig[node.args.kwarg.arg]
        self.generic_visit(node)
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id == self.reframed_fn:
            node.id = self.orig_fn
        elif node.id in self.new_to_orig:
            node.id = self.new_to_orig[node.id]
        return node


def ensure_required_one_hop_imports(
    code: str,
    available_import_lines: Sequence[str] = (),
) -> str:
    """Deterministically prepend missing 1-hop imports for any undefined Name referenced in `code`."""
    if not code or not code.strip() or not available_import_lines:
        return code
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code

    import builtins as _builtins_mod
    import importlib as _importlib_mod

    builtin_names = set(dir(_builtins_mod))

    # Collect every name bound anywhere at module level or inside functions (params, assigns, imports, defs, loops, excepts)
    defined_names: set[str] = set(builtin_names)
    loaded_names: List[str] = []
    seen_loaded: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                defined_names.add(alias.asname or alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    defined_names.add(alias.asname or alias.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defined_names.add(node.name)
            for arg in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
                defined_names.add(arg.arg)
            if node.args.vararg:
                defined_names.add(node.args.vararg.arg)
            if node.args.kwarg:
                defined_names.add(node.args.kwarg.arg)
        elif isinstance(node, ast.ClassDef):
            defined_names.add(node.name)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            defined_names.add(node.name)
        elif isinstance(node, ast.Lambda):
            for arg in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
                defined_names.add(arg.arg)
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                defined_names.add(node.id)
            elif isinstance(node.ctx, ast.Load) and node.id not in seen_loaded:
                seen_loaded.add(node.id)
                loaded_names.append(node.id)

    missing = [nm for nm in loaded_names if nm not in defined_names]
    if not missing:
        return code

    # Index available 1-hop import lines by exported symbol name + imported module names
    symbol_to_line: Dict[str, str] = {}
    imported_modules: List[str] = []
    _UNSAFE_MODS = frozenset({"subprocess", "shutil", "ctypes", "multiprocessing", "socket", "signal"})
    for raw_line in available_import_lines:
        line = str(raw_line or "").strip()
        if not line:
            continue
        try:
            itree = ast.parse(line)
        except SyntaxError:
            continue
        for stmt in itree.body:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    top = alias.name.split(".", 1)[0]
                    if top in _UNSAFE_MODS:
                        continue
                    asname = alias.asname or top
                    symbol_to_line.setdefault(asname, f"import {alias.name}" + (f" as {alias.asname}" if alias.asname else ""))
                    if alias.name not in imported_modules:
                        imported_modules.append(alias.name)
            elif isinstance(stmt, ast.ImportFrom):
                if stmt.level and stmt.level > 0:
                    continue
                mod_nm = stmt.module or ""
                if not mod_nm or mod_nm.split(".", 1)[0] in _UNSAFE_MODS:
                    continue
                if mod_nm not in imported_modules:
                    imported_modules.append(mod_nm)
                for alias in stmt.names:
                    if alias.name == "*":
                        continue
                    asname = alias.asname or alias.name
                    imp_s = f"from {mod_nm} import {alias.name}" + (f" as {alias.asname}" if alias.asname else "")
                    symbol_to_line.setdefault(asname, imp_s)

    prepend_lines: List[str] = []
    for nm in missing:
        if nm in symbol_to_line:
            line = symbol_to_line[nm]
            if line not in prepend_lines:
                prepend_lines.append(line)
            continue
        # Fallback: check if `nm` is an attribute of any safe 1-hop imported module (e.g. `import calendar` -> `from calendar import timegm`)
        for mod_nm in imported_modules:
            try:
                mod = _importlib_mod.import_module(mod_nm)
                if hasattr(mod, nm):
                    line = f"from {mod_nm} import {nm}"
                    if line not in prepend_lines:
                        prepend_lines.append(line)
                    break
            except Exception:
                continue

    if not prepend_lines:
        return code

    # Insert cleanly AFTER any `from __future__ import ...` statements
    lines = code.splitlines()
    insert_idx = 0
    for idx, ln in enumerate(lines):
        stripped = ln.strip()
        if stripped.startswith("from __future__ import ") or stripped == "" or stripped.startswith("#"):
            insert_idx = idx + 1
        else:
            break
    new_lines = lines[:insert_idx] + prepend_lines + lines[insert_idx:]
    restored = "\n".join(new_lines)
    try:
        ast.parse(restored)
        return restored
    except SyntaxError:
        return code


def restore_reframed_code(
    code: str,
    meta: Dict[str, Any],
    *,
    available_import_lines: Sequence[str] = (),
) -> str:
    """Deterministically restore original function/param names via AST and preserve required 1-hop imports."""
    if not code or not code.strip():
        return code
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    new_tree = _RestoreReframedAST(meta).visit(tree)
    ast.fix_missing_locations(new_tree)
    restored = ast.unparse(new_tree)
    if available_import_lines:
        restored = ensure_required_one_hop_imports(restored, available_import_lines)
    return restored


def run_evidence_sensitivity_probe(
    backend: Any,
    *,
    fn_name: str,
    signature: str,
    docstring: str,
    examples: Sequence[Dict[str, Any]],
    kv_plan: Optional[Dict[str, Any]] = None,
    native_gain: bool = False,
) -> Dict[str, Any]:
    """2-pass evidence-sensitivity probe: detect active attractor lock when contradicting examples fail to move output."""
    if not examples:
        return {"attractor_locked": False, "ast_similarity": 0.0, "reason": "no_examples"}

    sample = list(examples[:4])
    true_lines = "\n".join(f"  {e['inputs']!r} -> {e['output']!r}" for e in sample)
    alt_lines = "\n".join(f"  {e['inputs']!r} -> {_perturb_output_value(e['output'])!r}" for e in sample)

    def _ask(ex_block: str) -> str:
        prompt = (
            f"Implement `{signature}` matching these EXACT verified input-output examples:\n"
            f"Spec: {docstring[:600]}\n"
            f"Examples:\n{ex_block}\n"
            "Output ONLY valid Python code defining the function."
        )
        gkw: Dict[str, Any] = {
            "system": "You are a precise Python synthesis engine. Follow the exact input-output examples. Output ONLY Python code.",
            "latent_ids": list((kv_plan or {}).get("ordered_latent_ids") or []),
            "prompt": prompt,
            "max_tokens": 700,
            "ast_grammar_mode": True,
            "required_symbols": [fn_name],
        }
        if native_gain and kv_plan and kv_plan.get("per_handle_gains"):
            gkw["latent_gains"] = kv_plan["per_handle_gains"]
        res = backend.generate(**gkw)
        return _extract_python_code(str(res.get("code") or res.get("text") or ""), fn_name)

    code_true = _ask(true_lines)
    code_alt = _ask(alt_lines)
    sim = _ast_similarity(code_true, code_alt)
    locked = bool(sim >= 0.96 and bool(code_true.strip()))
    return {
        "attractor_locked": locked,
        "ast_similarity": sim,
        "code_true_preview": code_true[:220],
        "code_alt_preview": code_alt[:220],
    }


class LLMHypothesisEngine:
    """LLM Step A (RCG solve) + Step B (structured 4-lever hypotheses) over GatedColabLatentClient."""

    def __init__(self, backend: Any) -> None:
        self.backend = backend

    def attempt_solve(
        self,
        *,
        fn_name: str,
        signature: str,
        docstring: str,
        rcg_brief: str,
        kv_plan: Optional[Dict[str, Any]] = None,
        native_gain: bool = False,
        extra_instruction: str = "",
    ) -> Dict[str, Any]:
        """Step A: Ask LLM to synthesize complete general Python function from live RCG state."""
        prompt = (
            f"Target signature:\n{signature}\n\n"
            f"Specification:\n{docstring[:1400]}\n\n"
            f"{rcg_brief}\n\n"
            "Write a clean, general Python implementation satisfying ALL Rung 0 verified examples and the specification.\n"
            "Rules:\n"
            "- Include any needed standard library imports at the top of the snippet.\n"
            "- Never hardcode lookup tables for specific inputs; write genuine general logic.\n"
            "- Respect every Rung 1 Negative-Constraint Co-Node and build on verified partial sub-solutions when helpful.\n"
            + (f"- {extra_instruction}\n" if extra_instruction else "")
            + "Output ONLY valid Python code."
        )
        gkw: Dict[str, Any] = {
            "system": "You are a rigorous Python program synthesis assistant. Output ONLY valid, general Python code.",
            "latent_ids": list((kv_plan or {}).get("ordered_latent_ids") or []),
            "prompt": prompt,
            "max_tokens": 1400,
            "ast_grammar_mode": True,
            "required_symbols": [fn_name],
        }
        if native_gain and kv_plan and kv_plan.get("per_handle_gains"):
            gkw["latent_gains"] = kv_plan["per_handle_gains"]
        res = self.backend.generate(**gkw)
        code = _extract_python_code(str(res.get("code") or res.get("text") or ""), fn_name)
        return {
            "code": code,
            "gen_cache_hit": bool(res.get("gen_cache_hit")),
            "ast_valid": bool(res.get("ast_valid", True)),
        }

    def emit_hypotheses(
        self,
        *,
        fn_name: str,
        signature: str,
        param_names: Sequence[str],
        docstring: str,
        rcg_brief: str,
        last_code: str,
        kv_plan: Optional[Dict[str, Any]] = None,
        native_gain: bool = False,
        falsified_sketch_ids: Sequence[str] = (),
        falsified_sketch_fps: Sequence[str] = (),
        falsified_sketches: Sequence[Dict[str, Any]] = (),
    ) -> Dict[str, Any]:
        """Step B: Emit structured hypotheses (branch_partitions, seam_splits, nominated_callables, loop_sketches)."""
        refuted_block = ""
        refuted_lines: List[str] = []
        seen_ref_ids: Set[str] = set()
        for item in falsified_sketches:
            if not isinstance(item, dict):
                continue
            payload = item.get("payload") if isinstance(item.get("payload"), dict) else item
            sid = str(payload.get("sketch_id") or item.get("sketch_id") or "").strip()
            it_expr = str(payload.get("iterator_expr") or "").strip()
            comb = str(payload.get("combine_expr") or "").strip()
            detail = str(item.get("detail") or payload.get("reason") or "refuted").strip()
            key = sid or f"{it_expr}|{comb}"
            if key in seen_ref_ids:
                continue
            seen_ref_ids.add(key)
            refuted_lines.append(f"  - {sid or 'sketch'}: iterator={it_expr!r}, combine={comb!r} ({detail[:120]})")
        for sid in falsified_sketch_ids:
            sid_s = str(sid or "").strip()
            if sid_s and sid_s not in seen_ref_ids:
                seen_ref_ids.add(sid_s)
                refuted_lines.append(f"  - {sid_s} (mechanically refuted)")
        if refuted_lines:
            refuted_block = (
                "\nPreviously REFUTED `loop_sketches` (DO NOT REPEAT any of these):\n"
                + "\n".join(refuted_lines[-6:])
                + "\nBecause those earlier loop outlines failed mechanically, propose 1 to 2 GENUINELY DIFFERENT "
                "`loop_sketches` (using a different iterator, accumulator, separator/combine expression, or inner-body structure) "
                "if this function iterates over a collection — do NOT return an empty `loop_sketches` list just because an earlier outline failed.\n"
            )

        prompt = (
            f"We need mechanical solvers (SyPet, Hoogle+/TyGar, Z3/MFS, EUSolver, LoopSynthesizer) to help solve `{signature}`.\n"
            f"Parameters: {list(param_names)}\n"
            f"Spec:\n{docstring[:1000]}\n\n"
            f"{rcg_brief}\n\n"
            + (f"Latest incomplete draft:\n```python\n{last_code[:900]}\n```\n\n" if last_code.strip() else "")
            + refuted_block
            + "Emit compact structured hypotheses so the mechanical solvers can isolate rare branches, focus API search, decompose seams, and fill loop bodies:\n"
            "1. `branch_partitions`: 2 to 6 valid Python boolean expressions ONLY over the parameters "
            f"{list(param_names)} (plus stdlib like math.isnan/isinstance) that separate distinct behavioral cases "
            "(for example, negative vs non-negative, None/empty vs non-empty, isinstance checks, or flag checks).\n"
            "2. `nominated_callables`: 3 to 12 exact Python builtin/stdlib/1-hop callable names relevant to this function "
            "(for example, 'math.isnan', 'isinstance', 'list', 'tuple', 'type').\n"
            "3. `seam_splits`: 1 to 3 concise sub-step descriptions breaking the function into tiny verifiable steps.\n"
            "4. `loop_sketches`: OPTIONAL list of 0 to 2 concise loop skeletons ONLY if the function iterates over a collection/sequence "
            "(otherwise []). Each entry must be a JSON object with keys: "
            "`sketch_id`, `iterator_expr` (valid Python expression over parameters, e.g. `cols` or `zip(a, b)`), "
            "`loop_var` (e.g. `item` or `a, b`), `accumulator_init` (e.g. `[]` or `0`), "
            "`combine_expr` (how per-item results combine, e.g. `(' ' * spacing).join(acc)` or `acc.append(HOLE)`), "
            "`hole_description` (what the single per-item expression HOLE computes), and optional `template_code` containing `HOLE`.\n"
            "5. `hypothesis_note`: one sentence diagnosing the remaining failure mode.\n\n"
            'Output ONLY valid JSON: {"branch_partitions": [...], "nominated_callables": [...], "seam_splits": [...], "loop_sketches": [...], "hypothesis_note": "..."}'
        )
        gkw: Dict[str, Any] = {
            "system": "Output ONLY valid JSON matching the requested schema.",
            "latent_ids": list((kv_plan or {}).get("ordered_latent_ids") or []),
            "prompt": prompt,
            "max_tokens": 750,
        }
        if native_gain and kv_plan and kv_plan.get("per_handle_gains"):
            gkw["latent_gains"] = kv_plan["per_handle_gains"]
        raw = str(self.backend.generate(**gkw).get("text") or "").strip()
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        try:
            obj = json.loads(m.group(0) if m else raw)
            if isinstance(obj, dict):
                raw_seams = list(obj.get("seam_splits") or [])
                raw_sketches = list(obj.get("loop_sketches") or [])
                clean_seams: List[Any] = []
                for item in raw_seams:
                    if isinstance(item, dict) and (item.get("iterator_expr") or item.get("template_code")):
                        raw_sketches.append(item)
                    else:
                        clean_seams.append(item)
                sketches, skipped_sketches = sanitize_loop_sketches(
                    raw_sketches,
                    param_names,
                    falsified_ids=falsified_sketch_ids,
                    falsified_fps=falsified_sketch_fps,
                    max_sketches=2,
                )
                return {
                    "branch_partitions": [str(x) for x in (obj.get("branch_partitions") or []) if isinstance(x, str)],
                    "nominated_callables": [str(x) for x in (obj.get("nominated_callables") or []) if isinstance(x, str)],
                    "seam_splits": clean_seams,
                    "loop_sketches": sketches,
                    "skipped_loop_sketches": skipped_sketches,
                    "hypothesis_note": str(obj.get("hypothesis_note") or "").strip(),
                    "parse_ok": True,
                }
        except Exception:
            pass
        return {
            "branch_partitions": [],
            "nominated_callables": [],
            "seam_splits": [],
            "loop_sketches": [],
            "skipped_loop_sketches": [],
            "hypothesis_note": "json_parse_fallback",
            "parse_ok": False,
        }
