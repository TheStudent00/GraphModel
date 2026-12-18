"""---
id: qwen_graph_rcg.words_rcg.check
---

Deterministic fixed_test for QwenGraphRCG `parts/words.py`.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path

FORBIDDEN_LANGS = ("clang", "cpython", "go_gc", "javac", "kotlinc", "rustc")
REPO_ROOT = Path(__file__).resolve().parents[2]
WORDS_ENGINE_DIR = REPO_ROOT / "Projects" / "words_engine"
WORDS_PY = WORDS_ENGINE_DIR / "parts" / "words.py"


def assert_zero_hardcoded_langs(source: str) -> None:
    tree = ast.parse(source, filename=str(WORDS_PY))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            low = node.value.lower()
            for lang in FORBIDDEN_LANGS:
                assert lang not in low, f"Forbidden hardcoded lang literal {lang!r} in {node.value!r}"
        elif isinstance(node, ast.Name):
            low = node.id.lower()
            for lang in FORBIDDEN_LANGS:
                assert lang not in low, f"Forbidden hardcoded lang identifier {lang!r} in {node.id!r}"


def load_words_module():
    assert WORDS_PY.is_file(), f"Missing synthesized module: {WORDS_PY}"
    src = WORDS_PY.read_text(encoding="utf-8")
    assert_zero_hardcoded_langs(src)
    if str(WORDS_ENGINE_DIR) not in sys.path:
        sys.path.insert(0, str(WORDS_ENGINE_DIR))
    sys.modules.pop("parts.words", None)
    spec = importlib.util.spec_from_file_location("parts.words", WORDS_PY)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def make_mock_adapter(words_mod, grammar_specs, implicit_specs, token_records):
    adapter = types.ModuleType("langs.mocklang.words_adapter")

    def read_grammar_words(lang_sources_dir):
        return [
            words_mod.WordEntry("mocklang", sp, fm, f"{lang_sources_dir}/token_parser.src")
            for sp, fm in grammar_specs
        ]

    def read_implicit_words(lang_sources_dir):
        return [
            words_mod.WordEntry("mocklang", sp, fm, f"{lang_sources_dir}/words.src")
            for sp, fm in implicit_specs
        ]

    def tokenize_and_parse(source_code):
        return list(token_records)

    adapter.read_grammar_words = read_grammar_words
    adapter.read_implicit_words = read_implicit_words
    adapter.tokenize_and_parse = tokenize_and_parse
    return adapter


def run_checks() -> None:
    words = load_words_module()

    # 1. WordEntry & WordMatch attributes
    e = words.WordEntry("mocklang", "for", "keyword", "token_parser.src")
    assert (e.lang, e.spelling, e.form, e.origin_file) == ("mocklang", "for", "keyword", "token_parser.src")
    m = words.WordMatch((1, 0, 3), e)
    assert m.span == (1, 0, 3) and m.entry is e

    # 2. Inject synthetic langs.mocklang.words_adapter & langs.otherlang.words_adapter
    saved_modules = {k: sys.modules.get(k) for k in (
        "langs", "langs.mocklang", "langs.mocklang.words_adapter",
        "langs.otherlang", "langs.otherlang.words_adapter",
    )}
    try:
        langs_pkg = types.ModuleType("langs")
        langs_pkg.__path__ = []
        mock_pkg = types.ModuleType("langs.mocklang")
        mock_pkg.__path__ = []
        other_pkg = types.ModuleType("langs.otherlang")
        other_pkg.__path__ = []

        mock_records = [
            {"spelling": "String.trim", "span": (3, 4, 15)},
            {"spelling": "my_var", "span": (2, 4, 10)},
            {"spelling": "for", "span": (1, 0, 3)},
            {"spelling": "+", "span": (2, 11, 12)},
            {"spelling": "unknown_tok", "span": (4, 0, 11)},
            {"spelling": "len", "span": (2, 13, 16)},
        ]
        mock_adapter = make_mock_adapter(
            words,
            grammar_specs=[("for", "keyword"), ("+", "operator"), ("42", "literal")],
            implicit_specs=[("len", "builtin_name"), ("String.trim", "builtin_member")],
            token_records=mock_records,
        )

        other_adapter = types.ModuleType("langs.otherlang.words_adapter")
        other_adapter.read_grammar_words = lambda d: [words.WordEntry("otherlang", "fn", "keyword", f"{d}/tp")]
        other_adapter.read_implicit_words = lambda d: [words.WordEntry("otherlang", "print", "builtin_name", f"{d}/w")]
        other_adapter.tokenize_and_parse = lambda s: [{"spelling": "fn", "span": (1, 0, 2)}, {"spelling": "x", "span": (1, 3, 4)}]

        sys.modules["langs"] = langs_pkg
        sys.modules["langs.mocklang"] = mock_pkg
        sys.modules["langs.mocklang.words_adapter"] = mock_adapter
        sys.modules["langs.otherlang"] = other_pkg
        sys.modules["langs.otherlang.words_adapter"] = other_adapter

        # 3. load_lang_adapter
        assert words.load_lang_adapter("mocklang") is mock_adapter
        assert words.load_lang_adapter("otherlang") is other_adapter

        # 4. build_word_table
        table = words.build_word_table("mocklang", "lang_sources/mocklang")
        assert isinstance(table, dict), f"Expected dict word_table, got {type(table)}"
        assert set(table.keys()) == {"for", "+", "42", "len", "String.trim"}
        assert table["for"].form == "keyword"
        assert table["String.trim"].form == "builtin_member"

        # 5. identify_program_words (filtering, span preservation, deterministic ordering)
        matches = words.identify_program_words("mocklang", "for ... my_var + len ... String.trim", table)
        assert [x.entry.spelling for x in matches] == ["for", "+", "len", "String.trim"], (
            f"Unexpected spellings/ordering: {[(x.span, x.entry.spelling) for x in matches]}"
        )
        assert [x.span for x in matches] == [(1, 0, 3), (2, 11, 12), (2, 13, 16), (3, 4, 15)]
        assert all(isinstance(x, words.WordMatch) and isinstance(x.entry, words.WordEntry) for x in matches)

        # 6. Second synthetic language check
        other_table = words.build_word_table("otherlang", "lang_sources/otherlang")
        other_matches = words.identify_program_words("otherlang", "fn x", other_table)
        assert len(other_matches) == 1 and other_matches[0].entry.spelling == "fn"
        assert other_matches[0].span == (1, 0, 2)
    finally:
        for k, v in saved_modules.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    print("PASS: CHECK_0_1_words_rcg (0 hardcoded langs, all 6 contract suites passed)")


if __name__ == "__main__":
    run_checks()
