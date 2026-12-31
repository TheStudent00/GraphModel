"""Automated zero-task-leak checker for `Research/pyramid_graph_model/`."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import List, Optional, Tuple

_ENGINE_DIR = Path(__file__).resolve().parent

_SKIP_FILES = frozenset(
    {
        "run_gate_b_mini_query_dsl.py",
        "calibrate_midflow_v1_2.py",
        "verify_live_atomic_line_rcg_repair.py",
        "study_input_certainty_decision_shift.py",
    }
)

REQUIRED_ENGINE_FILES: Tuple[str, ...] = (
    "atomic_line_normalizer.py",
    "five_module_pyramid_mind.py",
    "general_lab_verifier.py",
    "leaf_solver_witness_bridge.py",
    "lossless_trinity_pyramid.py",
    "m3a_two_pass_ontology_pyramid.py",
    "m3b_todo_depth_pyramid.py",
    "m3c_test_author_pyramid.py",
    "m5_delivery_report.py",
    "mind_logistics.py",
    "per_node_lab_verifier.py",
    "rcg_connectors.py",
    "rcg_input_certainty.py",
    "two_rcg_bridge.py",
)

_RUNNER_ALLOWED_TASK_LOADER_PATTERNS = frozenset({"mini_query_dsl", "mini_query"})
_RUNNER_EXTRA_BANNED_SMOKE_PATTERNS: Tuple[str, ...] = (
    "expected_toks",
    "tier IN",
    "user.age",
    "QuerySyntaxError",
    "QueryEvalError",
    "tokenize_query",
    "evaluate_query",
)

_BANNED_PATTERNS: Tuple[str, ...] = (
    # mini_query_dsl strings and symbols
    "mini_query_dsl",
    "mini_query",
    "QuerySyntaxError",
    "QueryEvalError",
    "handle_comparison",
    "tokenize_query",
    "field_value_resolver",
    "recursive_expression_evaluator",
    "evaluate_query",
    "user.age",
    "incompatible_types",
    "invalid_in_target",
    "unknown_operator",
    "tier IN",
    "_ref_handle_comparison",
    "_ref_classify_operator_prefix",
    "_COMPARISON_PREAMBLE",
    "_TOKENIZER_PREFIX_PREAMBLE",
    "build_handle_comparison_hole_spec",
    "_splice_proven_operator_subhole_into_lexer",
    "classify_operator_prefix",
    "bad_char",
    "trailing_tokens",
    "unterminated_string",
    "upstream_token_stream_contract",
    "_CANONICAL_PRODUCER_QUERIES",
    "LPAREN",
    "LBRACKET",
    "RBRACKET",
    "RPAREN",
    # 6 OSS cluster IDs
    "CL_01_tabulate_align_header",
    "CL_02_tabulate_pipe_line",
    "CL_03_bottle_parse_auth",
    "CL_04_bottle_html_quote",
    "CL_05_more_itertools_is_prime",
    "CL_06_posixpath_dirname",
    # Anti-cheat patterns
    "def _ref_",
    'endswith("EvalError")',
    "endswith('EvalError')",
    "recursive-descent tiers",
    "class Token",
    "replace tuple with Token",
)


_PHASE_B_PILLAR_DIRS: Tuple[str, ...] = (
    "rcg",
    "protocol",
    "module_arch",
    "laboratory",
    "mind",
)

_SKIP_DIR_PARTS = frozenset({"tests", "runs", "__pycache__"})


def _is_excluded_subpath(rel_parts: Sequence[str], filename: str) -> bool:
    if filename.startswith("test_") or filename in _SKIP_FILES:
        return True
    for part in rel_parts:
        if part in _SKIP_DIR_PARTS or part.startswith("saved_"):
            return True
    return False


def _iter_engine_python_files(engine_dir: Optional[Path] = None) -> List[Path]:
    root = Path(engine_dir) if engine_dir is not None else _ENGINE_DIR
    files: List[Path] = []
    seen: set[Path] = set()
    for path in sorted(root.glob("*.py")):
        if _is_excluded_subpath((), path.name):
            continue
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            files.append(path)
    for pillar in _PHASE_B_PILLAR_DIRS:
        pillar_dir = root / pillar
        if not pillar_dir.is_dir():
            continue
        for path in sorted(pillar_dir.rglob("*.py")):
            rel_parts = path.relative_to(root).parts[:-1]
            if _is_excluded_subpath(rel_parts, path.name):
                continue
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                files.append(path)
    return files


def scan_engine_for_task_leaks(engine_dir: Optional[Path] = None) -> List[str]:
    """Scan all non-test, non-runner `.py` files in `engine_dir` and Phase B pillars for banned task leaks."""
    root = Path(engine_dir) if engine_dir is not None else _ENGINE_DIR
    violations: List[str] = []
    for path in _iter_engine_python_files(root):
        text = path.read_text(encoding="utf-8")
        try:
            disp = str(path.relative_to(root))
        except ValueError:
            disp = path.name
        for lineno, line in enumerate(text.splitlines(), 1):
            for pat in _BANNED_PATTERNS:
                if pat in line:
                    violations.append(f"{disp}:{lineno}: {pat}")
    return violations


def scan_runner_for_smoke_leaks(
    runner_path: Optional[Path] = None,
) -> List[str]:
    """Scan `run_gate_b_mini_query_dsl.py` for hardcoded task assertions/leaks (allowing only task_id lookup)."""
    target = Path(runner_path) if runner_path is not None else (_ENGINE_DIR / "run_gate_b_mini_query_dsl.py")
    if not target.is_file():
        return [f"missing:{target.name}"]
    banned = [
        p
        for p in tuple(dict.fromkeys((*_BANNED_PATTERNS, *_RUNNER_EXTRA_BANNED_SMOKE_PATTERNS)))
        if p not in _RUNNER_ALLOWED_TASK_LOADER_PATTERNS
    ]
    violations: List[str] = []
    text = target.read_text(encoding="utf-8")
    for lineno, line in enumerate(text.splitlines(), 1):
        for pat in banned:
            if pat in line:
                violations.append(f"{target.name}:{lineno}: {pat}")
    return violations


def assert_zero_task_leaks(engine_dir: Optional[Path] = None) -> None:
    """Raise `RuntimeError` if any banned task leak is found in the engine files."""
    violations = scan_engine_for_task_leaks(engine_dir)
    if violations:
        preview = "\n".join(violations[:25])
        raise RuntimeError(f"Detected {len(violations)} task leak(s):\n{preview}")


class TestZeroTaskLeaks(unittest.TestCase):
    """Enforce zero task-specific leaks across all engine modules."""

    def test_zero_task_leaks_in_engine(self) -> None:
        files = _iter_engine_python_files()
        file_names = {p.name for p in files}
        for req_name in REQUIRED_ENGINE_FILES:
            self.assertIn(req_name, file_names)
        self.assertGreater(len(files), 0)
        violations = scan_engine_for_task_leaks()
        self.assertEqual(violations, [], f"Task leaks detected:\n" + "\n".join(violations))

    def test_zero_hardcoded_smoke_assertions_in_gate_b_runner(self) -> None:
        violations = scan_runner_for_smoke_leaks()
        self.assertEqual(
            violations,
            [],
            "Hardcoded smoke/task assertions leaked into run_gate_b_mini_query_dsl.py:\n" + "\n".join(violations),
        )


def main() -> int:
    files = _iter_engine_python_files()
    violations = scan_engine_for_task_leaks()
    if violations:
        for item in violations:
            print(item)
        print(f"FAIL: {len(violations)} task leak(s) across {len(files)} engine files")
        return 1
    print(f"PASS: 0 task leaks across {len(files)} engine files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
