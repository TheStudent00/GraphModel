"""Turn-Level Execution & Error Shield for Functional v1.5.2.

Protects every LLM Step A turn so shallow runtime crashes (`ImportError`, `ModuleNotFoundError`,
`NameError`, `SyntaxError`, `TypeError`, `AttributeError`, `UnboundLocalError`) are caught,
deterministically patched or micro-repaired within the turn, pinned as Rung 1 `crash_signature`
Negative-Constraint Co-Nodes, and prevented by a monotonic guard from ever overwriting a
non-crashing / higher-scoring baseline draft.
"""

from __future__ import annotations

import ast
import importlib
import re
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .hypothesis_engine import _extract_python_code, ensure_required_one_hop_imports

SHALLOW_CRASH_TYPES: Tuple[str, ...] = (
    "ImportError",
    "ModuleNotFoundError",
    "NameError",
    "SyntaxError",
    "TypeError",
    "AttributeError",
    "UnboundLocalError",
)

_UNSAFE_OR_HEAVY_STDLIB = frozenset(
    {
        "antigravity",
        "this",
        "tkinter",
        "turtle",
        "turtledemo",
        "curses",
        "idlelib",
        "test",
        "venv",
        "ensurepip",
        "subprocess",
        "shutil",
        "ctypes",
        "multiprocessing",
        "socket",
        "signal",
        "pty",
        "tty",
        "rlcompleter",
        "pdb",
        "doctest",
        "pydoc",
        "unittest",
        "webbrowser",
        "ftplib",
        "smtplib",
        "imaplib",
        "poplib",
        "telnetlib",
        "wsgiref",
        "xmlrpc",
        "http",
        "distutils",
        "lib2to3",
        "concurrent",
        "asyncio",
        "threading",
        "ssl",
        "webbrowser",
        "pip",
        "__main__",
    }
)

# High-signal pure-utility stdlib modules scanned eagerly (plus dynamic fallback over sys.stdlib_module_names)
_CORE_STDLIB_MODULES: Tuple[str, ...] = (
    "calendar",
    "time",
    "datetime",
    "email.utils",
    "email.header",
    "math",
    "cmath",
    "statistics",
    "decimal",
    "fractions",
    "itertools",
    "functools",
    "operator",
    "collections",
    "heapq",
    "bisect",
    "re",
    "string",
    "textwrap",
    "unicodedata",
    "difflib",
    "fnmatch",
    "struct",
    "base64",
    "binascii",
    "hashlib",
    "hmac",
    "codecs",
    "json",
    "csv",
    "urllib.parse",
    "html",
    "ipaddress",
    "pathlib",
    "posixpath",
    "ntpath",
    "os.path",
    "pwd",
    "grp",
    "netrc",
    "shlex",
    "copy",
    "enum",
    "dataclasses",
    "typing",
    "inspect",
    "types",
    "numbers",
    "random",
    "secrets",
    "uuid",
    "zlib",
    "gzip",
    "bz2",
    "lzma",
    "io",
    "warnings",
    "contextlib",
    "pprint",
    "ast",
    "keyword",
    "errno",
    "stat",
    "locale",
    "array",
    "colorsys",
    "sys",
    "os",
)

_STDLIB_SYMBOL_INDEX_CACHE: Optional[Dict[str, List[str]]] = None


def build_stdlib_symbol_index() -> Dict[str, List[str]]:
    """Build a deterministic `symbol -> [module_names]` index over safe stdlib modules.

    Prefers the canonical defining module (`obj.__module__ == mod_name`) first so e.g.
    `timegm` maps cleanly to `calendar` and `parsedate_tz` maps cleanly to `email.utils`.
    """
    global _STDLIB_SYMBOL_INDEX_CACHE
    if _STDLIB_SYMBOL_INDEX_CACHE is not None:
        return _STDLIB_SYMBOL_INDEX_CACHE

    primary: Dict[str, List[str]] = {}
    secondary: Dict[str, List[str]] = {}
    for mod_name in _CORE_STDLIB_MODULES:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        exported = getattr(mod, "__all__", None)
        names = list(exported) if isinstance(exported, (list, tuple, set)) else [
            a for a in dir(mod) if not a.startswith("_")
        ]
        for attr in names:
            if not isinstance(attr, str) or attr.startswith("_"):
                continue
            try:
                val = getattr(mod, attr)
            except Exception:
                continue
            def_mod = str(getattr(val, "__module__", "") or "")
            if def_mod == mod_name or (mod_name == "os.path" and def_mod in ("posixpath", "ntpath", "genericpath")):
                bucket = primary.setdefault(attr, [])
                if mod_name not in bucket:
                    bucket.append(mod_name)
            else:
                bucket = secondary.setdefault(attr, [])
                if mod_name not in bucket:
                    bucket.append(mod_name)

    merged: Dict[str, List[str]] = {}
    for sym in set(primary.keys()) | set(secondary.keys()):
        mods = list(primary.get(sym, []))
        for m in secondary.get(sym, []):
            if m not in mods:
                mods.append(m)
        merged[sym] = mods

    _STDLIB_SYMBOL_INDEX_CACHE = merged
    return merged


def _extract_exc_type(error_str: str) -> str:
    s = str(error_str or "").strip()
    if not s:
        return ""
    m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:", s)
    if m:
        return m.group(1)
    for et in SHALLOW_CRASH_TYPES:
        if et in s:
            return et
    return ""


def inspect_verification_crashes(vdoc: Dict[str, Any]) -> Dict[str, Any]:
    """Inspect a verification result dict for shallow runtime or compile/import crashes."""
    pool_passed = int(vdoc.get("pool_passed", 0))
    pool_total = max(0, int(vdoc.get("pool_total", 0)))
    compile_ok = bool(vdoc.get("compile_ok", True))
    top_err = str(vdoc.get("top_level_error") or vdoc.get("error") or "").strip()
    failing = list(vdoc.get("failing_samples") or [])
    raw_errs = list(vdoc.get("failure_errors") or [])

    err_counts: Dict[str, int] = {}
    sample_by_err: Dict[str, Dict[str, Any]] = {}

    for e in raw_errs:
        es = str(e or "").strip()
        if es:
            err_counts[es] = err_counts.get(es, 0) + 1
    for fs in failing:
        es = str(fs.get("error") or "").strip()
        if es:
            if not raw_errs:
                err_counts[es] = err_counts.get(es, 0) + 1
            sample_by_err.setdefault(es, fs)

    top_exc = _extract_exc_type(top_err)
    is_compile_crash = (not compile_ok) or (top_exc in ("ImportError", "ModuleNotFoundError", "SyntaxError", "NameError"))

    if is_compile_crash and top_err:
        dominant_error = top_err
        dominant_exc_type = top_exc or "ImportError"
        crash_rate = 1.0
        shallow_errors = [top_err] + [e for e in err_counts if e != top_err and _extract_exc_type(e) in SHALLOW_CRASH_TYPES]
    else:
        shallow_counts = {
            e: cnt for e, cnt in err_counts.items() if _extract_exc_type(e) in SHALLOW_CRASH_TYPES
        }
        if top_err and top_exc in SHALLOW_CRASH_TYPES and top_err not in shallow_counts:
            shallow_counts[top_err] = max(1, pool_total - pool_passed)

        if shallow_counts:
            dominant_error = max(shallow_counts.items(), key=lambda kv: (kv[1], -len(kv[0])))[0]
            dominant_exc_type = _extract_exc_type(dominant_error)
            shallow_errors = [k for k, _ in sorted(shallow_counts.items(), key=lambda kv: -kv[1])]
        else:
            dominant_error = top_err
            dominant_exc_type = top_exc
            shallow_errors = []

        if "crash_rate" in vdoc and vdoc["crash_rate"] is not None:
            crash_rate = float(vdoc["crash_rate"])
        elif "crash_count" in vdoc and pool_total > 0:
            crash_rate = float(int(vdoc["crash_count"])) / float(pool_total)
        elif failing:
            n_fail_err = sum(1 for fs in failing if _extract_exc_type(str(fs.get("error") or "")) in SHALLOW_CRASH_TYPES)
            fail_frac = float(max(0, pool_total - pool_passed)) / float(max(1, pool_total)) if pool_total else 1.0
            crash_rate = (float(n_fail_err) / float(len(failing))) * fail_frac
        else:
            crash_rate = 1.0 if (is_compile_crash or (top_exc in SHALLOW_CRASH_TYPES and pool_passed == 0)) else 0.0

    needs_shield = bool(
        is_compile_crash
        or (
            dominant_exc_type in SHALLOW_CRASH_TYPES
            and (crash_rate >= 0.50 or (pool_total > 0 and pool_passed == 0))
        )
    )
    return {
        "is_compile_crash": is_compile_crash,
        "crash_rate": round(max(0.0, min(1.0, crash_rate)), 4),
        "dominant_error": dominant_error,
        "dominant_exc_type": dominant_exc_type,
        "shallow_errors": shallow_errors[:5],
        "sample_failure": sample_by_err.get(dominant_error) or (failing[0] if failing else None),
        "needs_shield": needs_shield,
    }


def _find_symbol_source(
    symbol: str,
    *,
    wrong_module: str = "",
    one_hop_import_lines: Sequence[str] = (),
    tight_one_hop_symbols: Optional[Dict[str, Any]] = None,
    rel_file: str = "",
    fn_name: str = "",
) -> Tuple[Optional[str], str]:
    """Resolve `symbol` to an import line (or inline definition) using 1-hop context + dynamic stdlib index.

    Returns `(import_or_def_line, human_hint)`. Never leaks target `fn_name`.
    """
    sym = str(symbol or "").strip()
    if not sym or not sym.isidentifier() or (fn_name and sym == fn_name):
        return None, ""

    # 1. Check 1-hop file import lines first (exact symbol or attribute of imported module)
    imported_mods: List[str] = []
    for raw_line in one_hop_import_lines:
        line = str(raw_line or "").strip()
        if not line:
            continue
        try:
            itree = ast.parse(line)
        except SyntaxError:
            continue
        for stmt in itree.body:
            if isinstance(stmt, ast.ImportFrom) and not stmt.level and stmt.module:
                top = stmt.module.split(".", 1)[0]
                if top in _UNSAFE_OR_HEAVY_STDLIB:
                    continue
                if stmt.module not in imported_mods and stmt.module != wrong_module:
                    imported_mods.append(stmt.module)
                for alias in stmt.names:
                    if alias.name == "*":
                        continue
                    asname = alias.asname or alias.name
                    if asname == sym and stmt.module != wrong_module:
                        imp_s = f"from {stmt.module} import {alias.name}" + (f" as {alias.asname}" if alias.asname else "")
                        return imp_s, f"Symbol `{sym}` is imported in 1-hop context via `{imp_s}`."
            elif isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    top = alias.name.split(".", 1)[0]
                    if top in _UNSAFE_OR_HEAVY_STDLIB:
                        continue
                    asname = alias.asname or top
                    if asname == sym and alias.name != wrong_module:
                        imp_s = f"import {alias.name}" + (f" as {alias.asname}" if alias.asname else "")
                        return imp_s, f"Module `{sym}` is available via `{imp_s}`."
                    if alias.name not in imported_mods and alias.name != wrong_module:
                        imported_mods.append(alias.name)

    for mod_nm in imported_mods:
        try:
            mod = importlib.import_module(mod_nm)
            if hasattr(mod, sym):
                imp_s = f"from {mod_nm} import {sym}"
                return imp_s, f"Symbol `{sym}` is exported by 1-hop module `{mod_nm}` (`{imp_s}`)."
        except Exception:
            continue

    # 2. Check tight 1-hop neighborhood constants/regexes/callables (safe, excluding target fn_name)
    if isinstance(tight_one_hop_symbols, dict) and sym in tight_one_hop_symbols:
        info = tight_one_hop_symbols[sym] or {}
        kind = str(info.get("kind") or "")
        if kind == "regex_pattern" and "pattern" in info:
            flags = int(info.get("flags", 0))
            def_line = f"import re\n{sym} = re.compile({info['pattern']!r}, flags={flags})"
            return def_line, f"1-hop regex constant `{sym}` is defined as `re.compile({info['pattern']!r}, flags={flags})`."
        if kind in ("constant", "collection_constant") and "repr" in info:
            try:
                ast.literal_eval(str(info["repr"]))
                def_line = f"{sym} = {info['repr']}"
                return def_line, f"1-hop constant `{sym}` has value `{info['repr']}`."
            except Exception:
                pass
        if rel_file:
            mod_guess = rel_file.replace("/", ".").removesuffix(".py").removesuffix(".__init__")
            if mod_guess and mod_guess.split(".", 1)[0] not in _UNSAFE_OR_HEAVY_STDLIB:
                imp_s = f"from {mod_guess} import {sym}"
                return imp_s, f"1-hop helper `{sym}` lives in `{mod_guess}` (`{imp_s}`)."

    # 3. Check if `sym` itself is a safe stdlib module name (for NameError on module like `math` or `calendar`)
    stdlib_names = getattr(sys, "stdlib_module_names", frozenset())
    if sym in stdlib_names and sym not in _UNSAFE_OR_HEAVY_STDLIB and sym != wrong_module:
        try:
            importlib.import_module(sym)
            imp_s = f"import {sym}"
            return imp_s, f"`{sym}` is a standard-library module (`{imp_s}`)."
        except Exception:
            pass

    # 4. Dynamic stdlib symbol index (`calendar.timegm`, `email.utils.parsedate_tz`, `itertools.zip_longest`, etc.)
    # Never shadow Python builtins (e.g. `str` must never resolve to `from locale import str`!)
    import builtins as _builtins
    if sym in dir(_builtins):
        return None, ""
    idx = build_stdlib_symbol_index()
    for mod_nm in idx.get(sym, []):
        if mod_nm != wrong_module:
            imp_s = f"from {mod_nm} import {sym}"
            return imp_s, f"`{sym}` lives in standard-library module `{mod_nm}` (use `{imp_s}`)."

    # 5. Last-resort dynamic scan of remaining safe top-level stdlib modules (pure-name lookup)
    for mod_nm in sorted(stdlib_names):
        if mod_nm.startswith("_") or mod_nm in _UNSAFE_OR_HEAVY_STDLIB or mod_nm in _CORE_STDLIB_MODULES or mod_nm == wrong_module:
            continue
        try:
            mod = importlib.import_module(mod_nm)
            if hasattr(mod, sym):
                val = getattr(mod, sym)
                if getattr(val, "__module__", "") == mod_nm:
                    imp_s = f"from {mod_nm} import {sym}"
                    return imp_s, f"`{sym}` lives in standard-library module `{mod_nm}` (use `{imp_s}`)."
        except Exception:
            continue

    return None, ""


def _insert_lines_after_future(code: str, new_lines: Sequence[str]) -> str:
    lines = code.splitlines()
    insert_idx = 0
    for idx, ln in enumerate(lines):
        stripped = ln.strip()
        if stripped.startswith("from __future__ import ") or stripped == "" or stripped.startswith("#"):
            insert_idx = idx + 1
        else:
            break
    merged = lines[:insert_idx] + list(new_lines) + lines[insert_idx:]
    return "\n".join(merged) + ("\n" if code.endswith("\n") else "")


def deterministic_resolve_and_patch_symbols(
    code: str,
    crash_info: Dict[str, Any],
    *,
    one_hop_import_lines: Sequence[str] = (),
    tight_one_hop_symbols: Optional[Dict[str, Any]] = None,
    package: str = "",
    rel_file: str = "",
    fn_name: str = "",
) -> Dict[str, Any]:
    """Deterministically patch shallow `ImportError`/`NameError`/`AttributeError(module)` via AST.

    General and zero-hardcoding: resolves mis-imported or missing symbols from 1-hop context and
    Python's stdlib symbol index (`calendar.timegm`, `itertools.zip_longest`, etc.).
    """
    err = str(crash_info.get("dominant_error") or "").strip()
    if not code or not code.strip() or not err:
        return {"patched": False, "code": code, "patch_summary": "", "hint_for_llm": ""}

    # Case 1: ImportError: cannot import name '<sym>' from '<wrong_mod>'
    m_imp = re.search(r"cannot import name ['\"]([^'\"]+)['\"] from ['\"]([^'\"]+)['\"]", err)
    if m_imp:
        sym, wrong_mod = m_imp.group(1), m_imp.group(2)
        resolved_line, hint = _find_symbol_source(
            sym,
            wrong_module=wrong_mod,
            one_hop_import_lines=one_hop_import_lines,
            tight_one_hop_symbols=tight_one_hop_symbols,
            rel_file=rel_file,
            fn_name=fn_name,
        )
        if not resolved_line:
            return {"patched": False, "code": code, "patch_summary": "", "hint_for_llm": hint}
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return {"patched": False, "code": code, "patch_summary": "", "hint_for_llm": hint}

        saved_asname: Optional[str] = None
        removed = False

        class _RemoveBadImport(ast.NodeTransformer):
            def visit_ImportFrom(self, node: ast.ImportFrom) -> Optional[ast.AST]:
                nonlocal saved_asname, removed
                if (node.module or "") == wrong_mod:
                    kept: List[ast.alias] = []
                    for a in node.names:
                        if a.name == sym:
                            saved_asname = a.asname
                            removed = True
                        else:
                            kept.append(a)
                    if not kept:
                        return None
                    node.names = kept
                return node

        new_tree = _RemoveBadImport().visit(tree)
        if removed:
            ast.fix_missing_locations(new_tree)
            body_code = ast.unparse(new_tree)
            if saved_asname and resolved_line.startswith("from ") and " as " not in resolved_line:
                resolved_line = f"{resolved_line} as {saved_asname}"
            patched = _insert_lines_after_future(body_code, resolved_line.splitlines())
            try:
                ast.parse(patched)
                return {
                    "patched": True,
                    "code": patched,
                    "patch_summary": f"Replaced bad import `from {wrong_mod} import {sym}` with `{resolved_line}`.",
                    "hint_for_llm": hint,
                }
            except SyntaxError:
                pass
        return {"patched": False, "code": code, "patch_summary": "", "hint_for_llm": hint}

    # Case 2: NameError: name '<sym>' is not defined
    m_name = re.search(r"name ['\"]([^'\"]+)['\"] is not defined", err)
    if m_name:
        sym = m_name.group(1)
        # First try existing 1-hop auto-import helper
        if one_hop_import_lines:
            cand_1hop = ensure_required_one_hop_imports(code, one_hop_import_lines)
            if cand_1hop != code:
                return {
                    "patched": True,
                    "code": cand_1hop,
                    "patch_summary": f"Prepended missing 1-hop import for `{sym}`.",
                    "hint_for_llm": f"Missing symbol `{sym}` resolved from 1-hop imports.",
                }
        resolved_line, hint = _find_symbol_source(
            sym,
            one_hop_import_lines=one_hop_import_lines,
            tight_one_hop_symbols=tight_one_hop_symbols,
            rel_file=rel_file,
            fn_name=fn_name,
        )
        if resolved_line:
            patched = _insert_lines_after_future(code, resolved_line.splitlines())
            try:
                ast.parse(patched)
                return {
                    "patched": True,
                    "code": patched,
                    "patch_summary": f"Added missing definition/import `{resolved_line}` for NameError `{sym}`.",
                    "hint_for_llm": hint,
                }
            except SyntaxError:
                pass
        return {"patched": False, "code": code, "patch_summary": "", "hint_for_llm": hint}

    # Case 3: AttributeError: module '<wrong_mod>' has no attribute '<sym>'
    m_attr = re.search(r"module ['\"]([^'\"]+)['\"] has no attribute ['\"]([^'\"]+)['\"]", err)
    if m_attr:
        wrong_mod, sym = m_attr.group(1), m_attr.group(2)
        resolved_line, hint = _find_symbol_source(
            sym,
            wrong_module=wrong_mod,
            one_hop_import_lines=one_hop_import_lines,
            tight_one_hop_symbols=tight_one_hop_symbols,
            rel_file=rel_file,
            fn_name=fn_name,
        )
        if resolved_line:
            try:
                tree = ast.parse(code)
            except SyntaxError:
                return {"patched": False, "code": code, "patch_summary": "", "hint_for_llm": hint}

            rewrote = False

            class _RewriteModAttr(ast.NodeTransformer):
                def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
                    nonlocal rewrote
                    if isinstance(node.value, ast.Name) and node.value.id == wrong_mod and node.attr == sym:
                        rewrote = True
                        return ast.copy_location(ast.Name(id=sym, ctx=node.ctx), node)
                    return self.generic_visit(node)

            new_tree = _RewriteModAttr().visit(tree)
            if rewrote:
                ast.fix_missing_locations(new_tree)
                patched = _insert_lines_after_future(ast.unparse(new_tree), resolved_line.splitlines())
                try:
                    ast.parse(patched)
                    return {
                        "patched": True,
                        "code": patched,
                        "patch_summary": f"Rewrote `{wrong_mod}.{sym}` -> `{sym}` via `{resolved_line}`.",
                        "hint_for_llm": hint,
                    }
                except SyntaxError:
                    pass
        return {"patched": False, "code": code, "patch_summary": "", "hint_for_llm": hint}

    return {"patched": False, "code": code, "patch_summary": "", "hint_for_llm": ""}


def should_accept_candidate(
    new_vdoc: Dict[str, Any],
    new_crash_info: Dict[str, Any],
    *,
    best_pool_passed: int,
    best_bal: float,
    best_crash_rate: float,
    best_is_compile_crash: bool,
) -> bool:
    """Monotonic non-regression guard: a crashing draft can NEVER overwrite a non-crashing baseline."""
    new_pp = int(new_vdoc.get("pool_passed", 0))
    new_bal = float(new_vdoc.get("balanced_pool_score", 0.0))
    new_cr = float(new_crash_info.get("crash_rate", 0.0))
    new_cc = bool(new_crash_info.get("is_compile_crash", False))

    # First candidate ever recorded
    if best_pool_passed < 0:
        return True

    # Never let a compile/import crash overwrite a compiling candidate
    if new_cc and not best_is_compile_crash:
        return False
    if not new_cc and best_is_compile_crash:
        return True

    # Never let a crashing draft overwrite a working non-crashing draft unless it strictly beats balanced score
    if best_crash_rate == 0.0 and best_pool_passed > 0 and new_cr > 0.0 and new_bal <= best_bal:
        return False

    # Prefer strictly higher balanced score, then strictly higher raw passes, then strictly lower crash rate
    if new_bal > best_bal:
        return True
    if new_bal == best_bal and new_pp > best_pool_passed:
        return True
    if new_bal == best_bal and new_pp == best_pool_passed and new_cr < best_crash_rate:
        return True
    return False


def record_crash_signature_constraint(
    board: Any,
    crash_info: Dict[str, Any],
    *,
    cycle: int,
    source: str,
) -> Optional[str]:
    """Pin a Rung 1 `crash_signature` Negative-Constraint Co-Node onto `board`."""
    dom_err = str(crash_info.get("dominant_error") or "").strip()
    exc_type = str(crash_info.get("dominant_exc_type") or "").strip()
    if not dom_err or exc_type not in SHALLOW_CRASH_TYPES:
        return None
    cr_pct = round(100.0 * float(crash_info.get("crash_rate", 0.0)), 1)
    detail = (
        f"Crash signature `{dom_err}` ({cr_pct}% of working pool) — "
        "fix the root cause and NEVER repeat this crash."
    )
    board.export_negative_constraint(
        "crash_signature",
        source,
        cycle,
        detail,
        {
            "exc_type": exc_type,
            "error": dom_err,
            "crash_rate": float(crash_info.get("crash_rate", 0.0)),
        },
    )
    return dom_err


def _number_lines(code: str) -> str:
    return "\n".join(f"{idx:3d}: {ln}" for idx, ln in enumerate(code.splitlines(), 1))


def extract_one_hop_callee_signatures(
    tight_one_hop_symbols: Optional[Dict[str, Any]] = None,
    one_hop_context: str = "",
    *,
    fn_name: str = "",
    max_sigs: int = 12,
) -> List[str]:
    """Extract concise 1-hop helper signatures (excluding target `fn_name`) for micro-repair prompts."""
    sigs: List[str] = []
    seen_names: set = set()

    def _add_sig(name: str, sig_text: str) -> None:
        nm = str(name or "").strip()
        st = str(sig_text or "").strip()
        if not nm or not st or nm == fn_name or nm in seen_names:
            return
        seen_names.add(nm)
        sigs.append(st)

    # 1. Parse explicit `def` signatures from 1-hop context AST (exact parameter order!)
    if one_hop_context and one_hop_context.strip():
        try:
            tree = ast.parse(one_hop_context)
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if node.name == fn_name:
                        continue
                    try:
                        arg_s = ast.unparse(node.args)
                    except Exception:
                        arg_s = ", ".join(a.arg for a in node.args.args)
                    ret_s = ""
                    if node.returns is not None:
                        try:
                            ret_s = f" -> {ast.unparse(node.returns)}"
                        except Exception:
                            ret_s = ""
                    _add_sig(node.name, f"def {node.name}({arg_s}){ret_s}")
        except SyntaxError:
            for m in re.finditer(r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)", one_hop_context, flags=re.MULTILINE):
                nm, params = m.group(1), " ".join(m.group(2).split())
                _add_sig(nm, f"def {nm}({params})")

    # 2. Supplement with any callable signatures present in tight_one_hop_symbols
    if isinstance(tight_one_hop_symbols, dict):
        for sym, info in sorted(tight_one_hop_symbols.items()):
            if sym == fn_name or not isinstance(info, dict):
                continue
            sig_val = str(info.get("signature") or "").strip()
            if sig_val:
                if not sig_val.startswith("def ") and not sig_val.startswith("class "):
                    sig_val = f"def {sym}{sig_val}" if sig_val.startswith("(") else f"{sym}: {sig_val}"
                _add_sig(sym, sig_val)
            elif info.get("kind") in ("function", "callable", "method") and isinstance(info.get("params"), list):
                params_s = ", ".join(str(p) for p in info["params"])
                _add_sig(sym, f"def {sym}({params_s})")

    return sigs[:max_sigs]


def _build_micro_repair_prompt(
    *,
    signature: str,
    best_code: str,
    best_crash: Dict[str, Any],
    llm_hint: str = "",
    one_hop_sigs: Sequence[str] = (),
) -> str:
    """Build a surgical traceback micro-repair prompt including concise 1-hop callee signatures."""
    sample = best_crash.get("sample_failure") or {}
    sample_block = ""
    if sample:
        sample_block = (
            f"Failing input: {sample.get('inputs')!r}\n"
            f"Expected output: {sample.get('expected')!r}\n"
        )
    sigs_block = ""
    if one_hop_sigs:
        sigs_block = "Available 1-hop helper signatures (check parameter order carefully!):\n" + "\n".join(
            f"  - {s}" for s in one_hop_sigs
        ) + "\n"
    return (
        f"Your Python draft for `{signature}` crashed with a shallow runtime error.\n"
        f"Exception: {best_crash['dominant_error']}\n"
        + sample_block
        + (f"Deterministic symbol hint: {llm_hint}\n" if llm_hint else "")
        + sigs_block
        + f"\nCurrent draft (with line numbers):\n```python\n{_number_lines(best_code)[:1800]}\n```\n\n"
        "Fix ONLY the crash cleanly (keep the function name, signature, and general logic intact; "
        "include all needed imports). Output ONLY valid Python code."
    )


def run_step_a_error_shield(
    *,
    code: str,
    vdoc: Dict[str, Any],
    fn_name: str,
    signature: str,
    board: Any,
    backend: Any,
    verify_fn: Callable[[str, str], Dict[str, Any]],
    cycle: int,
    source_tag: str = "llm_step_a",
    one_hop_import_lines: Sequence[str] = (),
    tight_one_hop_symbols: Optional[Dict[str, Any]] = None,
    one_hop_context: str = "",
    package: str = "",
    rel_file: str = "",
    max_micro_repairs: int = 2,
    kv_plan: Optional[Dict[str, Any]] = None,
    native_gain: bool = False,
) -> Dict[str, Any]:
    """Execute the Turn-Level Error Shield inside Step A:

    1. Detect shallow runtime/compile crashes (`>=50%` crash rate or `0`-pass crash).
    2. Pin `Rung 1` `crash_signature` Negative-Constraint Co-Node onto `board`.
    3. Try deterministic AST import/symbol auto-patch + immediate Colab re-verify.
    4. If still crashing, run up to `max_micro_repairs` (default 2) tight traceback micro-repairs,
       enforcing monotonic non-regression at every step.
    """
    init_crash = inspect_verification_crashes(vdoc)
    pinned: List[str] = []
    det_patches: List[str] = []
    micro_runs = 0

    if not init_crash["needs_shield"]:
        return {
            "code": code,
            "vdoc": vdoc,
            "crash_info": init_crash,
            "shield_triggered": False,
            "shield_saved": False,
            "deterministic_patches": [],
            "micro_repairs_run": 0,
            "crash_signatures_pinned": [],
        }

    sig_pinned = record_crash_signature_constraint(board, init_crash, cycle=cycle, source=source_tag)
    if sig_pinned:
        pinned.append(sig_pinned)

    best_code = code
    best_vdoc = vdoc
    best_crash = init_crash
    llm_hint = ""

    # ---- Phase 1: Deterministic Import & 1-Hop Symbol Auto-Resolver ----
    for det_round in range(2):
        det = deterministic_resolve_and_patch_symbols(
            best_code,
            best_crash,
            one_hop_import_lines=one_hop_import_lines,
            tight_one_hop_symbols=tight_one_hop_symbols,
            package=package,
            rel_file=rel_file,
            fn_name=fn_name,
        )
        if det.get("hint_for_llm"):
            llm_hint = det["hint_for_llm"]
        if not det.get("patched") or det["code"] == best_code:
            break
        det_patches.append(det["patch_summary"])
        patched_vdoc = verify_fn(det["code"], f"shield-det{det_round + 1}")
        patched_crash = inspect_verification_crashes(patched_vdoc)
        if should_accept_candidate(
            patched_vdoc,
            patched_crash,
            best_pool_passed=int(best_vdoc.get("pool_passed", 0)),
            best_bal=float(best_vdoc.get("balanced_pool_score", 0.0)),
            best_crash_rate=float(best_crash.get("crash_rate", 1.0)),
            best_is_compile_crash=bool(best_crash.get("is_compile_crash", False)),
        ):
            best_code = det["code"]
            best_vdoc = patched_vdoc
            best_crash = patched_crash
            if not best_crash["needs_shield"] or (
                best_vdoc.get("pool_total", 0) > 0 and best_vdoc.get("pool_passed") == best_vdoc.get("pool_total")
            ):
                break
            sp = record_crash_signature_constraint(board, best_crash, cycle=cycle, source=f"{source_tag}_det")
            if sp and sp not in pinned:
                pinned.append(sp)
        else:
            break

    # ---- Phase 2: Fast Targeted Traceback Micro-Repair (up to 2 shots inside Step A) ----
    if best_crash["needs_shield"] and backend is not None and max_micro_repairs > 0:
        one_hop_sigs = extract_one_hop_callee_signatures(
            tight_one_hop_symbols=tight_one_hop_symbols,
            one_hop_context=one_hop_context,
            fn_name=fn_name,
        )
        for shot in range(1, int(max_micro_repairs) + 1):
            micro_runs += 1
            prompt = _build_micro_repair_prompt(
                signature=signature,
                best_code=best_code,
                best_crash=best_crash,
                llm_hint=llm_hint,
                one_hop_sigs=one_hop_sigs,
            )
            gkw: Dict[str, Any] = {
                "system": "You are a surgical Python traceback fixer. Output ONLY valid, corrected Python code.",
                "latent_ids": list((kv_plan or {}).get("ordered_latent_ids") or []),
                "prompt": prompt,
                "max_tokens": 1100,
                "ast_grammar_mode": True,
                "required_symbols": [fn_name],
            }
            if native_gain and kv_plan and kv_plan.get("per_handle_gains"):
                gkw["latent_gains"] = kv_plan["per_handle_gains"]
            res = backend.generate(**gkw)
            repaired_raw = _extract_python_code(str(res.get("code") or res.get("text") or ""), fn_name)
            repaired_code = ensure_required_one_hop_imports(repaired_raw, one_hop_import_lines)
            if not repaired_code.strip() or repaired_code.strip() == best_code.strip():
                continue

            rep_vdoc = verify_fn(repaired_code, f"shield-mr{shot}")
            rep_crash = inspect_verification_crashes(rep_vdoc)

            # One deterministic pass if micro-repair introduced an ImportError/NameError
            if rep_crash["needs_shield"] and rep_crash["dominant_exc_type"] in ("ImportError", "NameError", "AttributeError"):
                det2 = deterministic_resolve_and_patch_symbols(
                    repaired_code,
                    rep_crash,
                    one_hop_import_lines=one_hop_import_lines,
                    tight_one_hop_symbols=tight_one_hop_symbols,
                    package=package,
                    rel_file=rel_file,
                    fn_name=fn_name,
                )
                if det2.get("patched") and det2["code"] != repaired_code:
                    det_patches.append(det2["patch_summary"])
                    repaired_code = det2["code"]
                    rep_vdoc = verify_fn(repaired_code, f"shield-mr{shot}d")
                    rep_crash = inspect_verification_crashes(rep_vdoc)

            if should_accept_candidate(
                rep_vdoc,
                rep_crash,
                best_pool_passed=int(best_vdoc.get("pool_passed", 0)),
                best_bal=float(best_vdoc.get("balanced_pool_score", 0.0)),
                best_crash_rate=float(best_crash.get("crash_rate", 1.0)),
                best_is_compile_crash=bool(best_crash.get("is_compile_crash", False)),
            ):
                best_code = repaired_code
                best_vdoc = rep_vdoc
                best_crash = rep_crash

            if rep_crash["needs_shield"]:
                sp = record_crash_signature_constraint(board, rep_crash, cycle=cycle, source=f"{source_tag}_mr{shot}")
                if sp and sp not in pinned:
                    pinned.append(sp)

            if not best_crash["needs_shield"] or (
                best_vdoc.get("pool_total", 0) > 0 and best_vdoc.get("pool_passed") == best_vdoc.get("pool_total")
            ):
                break

    shield_saved = bool(
        (not best_crash["needs_shield"] and init_crash["needs_shield"])
        or (int(best_vdoc.get("pool_passed", 0)) > int(vdoc.get("pool_passed", 0)))
        or (float(best_crash.get("crash_rate", 1.0)) + 0.15 < float(init_crash.get("crash_rate", 1.0)))
    )
    return {
        "code": best_code,
        "vdoc": best_vdoc,
        "crash_info": best_crash,
        "shield_triggered": True,
        "shield_saved": shield_saved,
        "deterministic_patches": det_patches,
        "micro_repairs_run": micro_runs,
        "crash_signatures_pinned": pinned,
    }
