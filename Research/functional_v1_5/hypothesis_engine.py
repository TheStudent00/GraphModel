"""LLM Step A (RCG solve), Step B (structured hypotheses), and probe-gated semantic reframing."""

from __future__ import annotations

import ast
import copy
import difflib
import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple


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


def restore_reframed_code(code: str, meta: Dict[str, Any]) -> str:
    """Deterministically restore original function and parameter names via AST transformation."""
    if not code or not code.strip():
        return code
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    new_tree = _RestoreReframedAST(meta).visit(tree)
    ast.fix_missing_locations(new_tree)
    return ast.unparse(new_tree)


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
    ) -> Dict[str, Any]:
        """Step B: Emit structured hypotheses (branch_partitions, seam_splits, nominated_callables) for mechanical solvers."""
        prompt = (
            f"We need mechanical solvers (SyPet, Hoogle+/TyGar, Z3/MFS, EUSolver) to help solve `{signature}`.\n"
            f"Parameters: {list(param_names)}\n"
            f"Spec:\n{docstring[:1000]}\n\n"
            f"{rcg_brief}\n\n"
            + (f"Latest incomplete draft:\n```python\n{last_code[:900]}\n```\n\n" if last_code.strip() else "")
            + "Emit compact structured hypotheses so the mechanical solvers can isolate rare branches, focus API search, and decompose seams:\n"
            "1. `branch_partitions`: 2 to 6 valid Python boolean expressions ONLY over the parameters "
            f"{list(param_names)} (plus stdlib like math.isnan/isinstance) that separate distinct behavioral cases "
            "(for example, negative vs non-negative, None/empty vs non-empty, isinstance checks, or flag checks).\n"
            "2. `nominated_callables`: 3 to 12 exact Python builtin/stdlib/1-hop callable names relevant to this function "
            "(for example, 'math.isnan', 'isinstance', 'list', 'tuple', 'type').\n"
            "3. `seam_splits`: 1 to 3 concise sub-step descriptions breaking the function into tiny verifiable steps.\n"
            "4. `hypothesis_note`: one sentence diagnosing the remaining failure mode.\n\n"
            'Output ONLY valid JSON: {"branch_partitions": [...], "nominated_callables": [...], "seam_splits": [...], "hypothesis_note": "..."}'
        )
        gkw: Dict[str, Any] = {
            "system": "Output ONLY valid JSON matching the requested schema.",
            "latent_ids": list((kv_plan or {}).get("ordered_latent_ids") or []),
            "prompt": prompt,
            "max_tokens": 600,
        }
        if native_gain and kv_plan and kv_plan.get("per_handle_gains"):
            gkw["latent_gains"] = kv_plan["per_handle_gains"]
        raw = str(self.backend.generate(**gkw).get("text") or "").strip()
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        try:
            obj = json.loads(m.group(0) if m else raw)
            if isinstance(obj, dict):
                return {
                    "branch_partitions": [str(x) for x in (obj.get("branch_partitions") or []) if isinstance(x, str)],
                    "nominated_callables": [str(x) for x in (obj.get("nominated_callables") or []) if isinstance(x, str)],
                    "seam_splits": list(obj.get("seam_splits") or []),
                    "hypothesis_note": str(obj.get("hypothesis_note") or "").strip(),
                    "parse_ok": True,
                }
        except Exception:
            pass
        return {
            "branch_partitions": [],
            "nominated_callables": [],
            "seam_splits": [],
            "hypothesis_note": "json_parse_fallback",
            "parse_ok": False,
        }
