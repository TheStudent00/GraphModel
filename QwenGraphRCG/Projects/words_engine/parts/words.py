# --- Shared data shapes & engine (parts/words) ---

import importlib

class WordEntry:
    def __init__(self, lang, spelling, form, origin_file):
        self.lang = lang
        self.spelling = spelling        # e.g. "for", "+", "len", "String.trim"
        self.form = form                # "keyword" | "operator" | "literal" | "builtin_name" | "builtin_member"
        self.origin_file = origin_file  # relative path under lang_sources/<lang>/


class WordMatch:
    def __init__(self, span, entry):
        self.span = span                # (line, start_col, end_col)
        self.entry = entry


def load_lang_adapter(lang):
    """Import the language-specific adapter contained inside langs/<lang>."""
    module_name = "langs." + lang + ".words_adapter"
    adapter = importlib.import_module(module_name)
    return adapter


def build_word_table(lang, lang_sources_dir):
    """Combine grammar words + implicit library words into one lookup table for <lang>."""
    adapter = load_lang_adapter(lang)
    grammar_entries = adapter.read_grammar_words(lang_sources_dir)
    implicit_entries = adapter.read_implicit_words(lang_sources_dir)
    word_table = {entry.spelling: entry for entry in grammar_entries + implicit_entries}
    return word_table
