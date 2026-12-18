"""Compact deterministic 6-test Python synthesis task (`micro_kv_parser`) for fast wave evaluation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, List, Tuple

PARENT_DIR = Path(__file__).resolve().parent.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

import graph_model_v2 as gm2


MICRO_KV_ANSWER_CANVAS = gm2.AnswerCanvas(
    mode="blank",
    expected_format="pure-stdlib Python module inside a single ```python ... ``` block",
    required_symbols=["parse_kv_config"],
    fields={
        "function_signature": "def parse_kv_config(text: str) -> dict:",
        "error_contracts": "ValueError on missing '=' or empty '[]'; KeyError on undefined ${ref}",
    },
)

MICRO_KV_SPEC = """# Micro Task: Pure-Stdlib INI/KV Config Parser (`micro_kv_parser`)

Implement a single pure-stdlib Python module defining `parse_kv_config(text: str) -> dict`:

1. **Lines & Comments**:
   - Process `text` line by line. Ignore blank/whitespace-only lines and full-line comments starting with `#` (after leading whitespace).
2. **Section Headers**:
   - Lines whose stripped content starts with `[` and ends with `]` set the active section name (stripped inner text).
   - An empty section header `[]` (or `[   ]`) MUST raise `ValueError`.
   - Keys defined under `[db]` are stored as `"db.<key>"`; top-level keys before any section have no prefix.
3. **Key-Value Parsing**:
   - Non-empty, non-comment, non-section lines MUST contain `=`, else raise `ValueError`.
   - Split on the first `=`; strip whitespace from `key` (must be non-empty, else `ValueError`) and `value`.
4. **Value Casting & Inline Comments**:
   - Double-quoted strings `"..."`: strip outer quotes, unescape `\\"` and `\\\\`, and preserve any inner `#` or `=`.
   - Unquoted values: strip trailing inline comments (` #...` or `#...`), then strip whitespace.
   - Cast `"true"` / `"false"` (case-insensitive) to `bool`, integer literals matching `^-?\\d+$` to `int`, else `str`.
5. **Interpolation**:
   - Expand `${other.key}` references (anywhere inside string values, before or after casting? Expand `${ref}` using `str(result[ref])` against already-defined keys in `result`; if `ref` is missing, raise `KeyError`; if an unquoted `${ref}` expands to a full value, keep as `str` unless re-evaluated or keep interpolated string).

=== ANSWER_CANVAS ===
MODE: blank
EXPECTED_FORMAT: pure-stdlib Python module inside a single ```python ... ``` block
REQUIRED_SYMBOLS: parse_kv_config
FIELD[function_signature]: def parse_kv_config(text: str) -> dict:
FIELD[error_contracts]: ValueError on missing '=' or empty '[]'; KeyError on undefined ${ref}
"""


_SEALED_TESTS_PY = r'''
import json
import sys
import traceback

src_path = sys.argv[1]
with open(src_path, "r", encoding="utf-8") as f:
    code = f.read()

ns = {}
exec(compile(code, "<candidate>", "exec"), ns)
parse_kv_config = ns["parse_kv_config"]

results = []

def run_test(name, fn):
    try:
        fn()
        results.append((name, True, "OK"))
    except Exception as exc:
        results.append((name, False, f"{type(exc).__name__}: {exc}"))

def t1_basic_and_comments():
    cfg = parse_kv_config("""
    # full line comment
    
    app_name = micro_kv
      workers = 4
    """)
    assert cfg == {"app_name": "micro_kv", "workers": 4}, cfg

def t2_sections_and_empty_section_error():
    cfg = parse_kv_config("""
    env = prod
    [db]
    host = localhost
    port = 5432
    [cache]
    ttl = 60
    """)
    assert cfg == {"env": "prod", "db.host": "localhost", "db.port": 5432, "cache.ttl": 60}, cfg
    try:
        parse_kv_config("[  ]\na = 1")
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for empty section []")

def t3_missing_equals_error():
    try:
        parse_kv_config("just_a_key_without_equals")
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for missing '='")

def t4_types_quotes_and_inline_comments():
    cfg = parse_kv_config("""
    enabled = True
    debug = FALSE
    offset = -12
    note = hello world # inline comment
    banner = "hello # inner = kept"
    """)
    assert cfg["enabled"] is True, type(cfg["enabled"])
    assert cfg["debug"] is False, type(cfg["debug"])
    assert cfg["offset"] == -12 and type(cfg["offset"]) is int, cfg["offset"]
    assert cfg["note"] == "hello world", repr(cfg["note"])
    assert cfg["banner"] == "hello # inner = kept", repr(cfg["banner"])

def t5_interpolation_and_missing_key():
    cfg = parse_kv_config("""
    [db]
    host = 127.0.0.1
    port = 5432
    dsn = "${db.host}:${db.port}"
    """)
    assert cfg["db.dsn"] == "127.0.0.1:5432", cfg
    try:
        parse_kv_config("x = ${no.such.key}")
    except KeyError:
        pass
    else:
        raise AssertionError("Expected KeyError for undefined interpolation")

def t6_empty_and_escaped_quotes():
    assert parse_kv_config("   \n# only comment\n") == {}
    cfg = parse_kv_config('msg = "say \\"hi\\"\\\\ok"')
    assert cfg["msg"] == 'say "hi"\\ok', repr(cfg["msg"])

for name, fn in [
    ("t1_basic_and_comments", t1_basic_and_comments),
    ("t2_sections_and_empty_section_error", t2_sections_and_empty_section_error),
    ("t3_missing_equals_error", t3_missing_equals_error),
    ("t4_types_quotes_and_inline_comments", t4_types_quotes_and_inline_comments),
    ("t5_interpolation_and_missing_key", t5_interpolation_and_missing_key),
    ("t6_empty_and_escaped_quotes", t6_empty_and_escaped_quotes),
]:
    run_test(name, fn)

passed = sum(1 for _, ok, _ in results if ok)
print(json.dumps({"passed": passed, "total": len(results), "results": results}))
'''


def run_micro_kv_verification_hook(
    work_dir: Path | None = None,
) -> Callable[[str, List[gm2.Message]], Tuple[bool, str]]:
    """Return a sealed 6-test verification hook for `lab_module`."""
    import tempfile

    def _hook(combined_payload: str, msgs: List[gm2.Message]) -> Tuple[bool, str]:
        code = gm2.extract_python_code(combined_payload)
        if not code.strip() and msgs:
            for m in reversed(msgs):
                code = gm2.extract_python_code(getattr(m, "payload", ""))
                if code.strip():
                    break
        if not code.strip():
            return False, "0/6 tests passed\nNo ```python``` code block found in candidate payload."

        tmp_parent = str(work_dir) if work_dir is not None else None
        if work_dir is not None:
            work_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", suffix=".py", dir=tmp_parent, delete=False, encoding="utf-8") as tf:
            tf.write(code)
            src_path = Path(tf.name)
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _SEALED_TESTS_PY, str(src_path)],
                capture_output=True,
                text=True,
                timeout=2.5,
            )
        except subprocess.TimeoutExpired:
            return False, "0/6 tests passed\nVerification subprocess timed out after 2.5s."
        except Exception as exc:
            return False, f"0/6 tests passed\nVerification runner error: {exc}"
        finally:
            try:
                src_path.unlink(missing_ok=True)
            except Exception:
                pass

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()[-800:]
            return False, f"0/6 tests passed\nCandidate execution failed (rc={proc.returncode}):\n{err}"

        try:
            data = json.loads(proc.stdout.strip().splitlines()[-1])
        except Exception:
            return False, f"0/6 tests passed\nUnparseable harness output:\n{proc.stdout[:600]}"

        passed = int(data.get("passed", 0))
        total = int(data.get("total", 6))
        lines = [f"{passed}/{total} tests passed"]
        for name, ok, msg in data.get("results", []):
            lines.append(f"  - {name}: {'PASS' if ok else 'FAIL'} ({msg})")
        return (passed == total and total == 6), "\n".join(lines)

    return _hook


VALID_MICRO_KV_PY = '''import re


def parse_kv_config(text: str) -> dict:
    result = {}
    section = ""
    interp_re = re.compile(r"\\$\\{([^}]+)\\}")

    def _expand(s: str) -> str:
        def _repl(m):
            ref = m.group(1).strip()
            if ref not in result:
                raise KeyError(ref)
            return str(result[ref])
        return interp_re.sub(_repl, s)

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            sec = stripped[1:-1].strip()
            if not sec:
                raise ValueError("Empty section header")
            section = sec
            continue
        if "=" not in raw_line:
            raise ValueError(f"Missing '=' in line: {raw_line!r}")
        raw_key, raw_val = raw_line.split("=", 1)
        key = raw_key.strip()
        if not key:
            raise ValueError("Empty key")
        full_key = f"{section}.{key}" if section else key
        val_s = raw_val.strip()
        if len(val_s) >= 2 and val_s.startswith('"') and val_s.endswith('"'):
            inner = val_s[1:-1]
            out_chars = []
            i = 0
            while i < len(inner):
                if inner[i] == "\\\\" and i + 1 < len(inner):
                    nxt = inner[i + 1]
                    if nxt in ('"', "\\\\"):
                        out_chars.append(nxt)
                        i += 2
                        continue
                out_chars.append(inner[i])
                i += 1
            result[full_key] = _expand("".join(out_chars))
            continue
        if "#" in val_s:
            val_s = val_s.split("#", 1)[0].strip()
        val_s = _expand(val_s)
        low = val_s.lower()
        if low == "true":
            result[full_key] = True
        elif low == "false":
            result[full_key] = False
        elif re.fullmatch(r"-?\\d+", val_s):
            result[full_key] = int(val_s)
        else:
            result[full_key] = val_s
    return result
'''
