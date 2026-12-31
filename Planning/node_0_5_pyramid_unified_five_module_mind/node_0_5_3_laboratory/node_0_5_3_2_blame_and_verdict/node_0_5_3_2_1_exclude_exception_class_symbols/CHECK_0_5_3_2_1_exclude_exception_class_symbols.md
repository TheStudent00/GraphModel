---
id: graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.exclude_exception_class_symbols.check
---

# CHECK — graph_model.pyramid_unified_five_module_mind.laboratory.blame_and_verdict.exclude_exception_class_symbols

1. Verify `is_exception_class_symbol(code, sym)` returns `True` for `ast.ClassDef` inheriting from any member of `_EXC_BASES` or any base ending with `Error`/`Exception`, including dotted `ast.Attribute` bases.
2. Verify `is_exception_class_symbol(code, sym)` returns `True` for `*Error`/`*Exception` classes with empty, `pass`-only, or docstring-only bodies even without explicit base classes.
3. Verify `is_exception_class_symbol(code, sym)` returns `False` for `ast.FunctionDef` and `ast.AsyncFunctionDef` symbols and for non-exception classes with concrete methods.
4. Verify `SyntaxError` code falls back cleanly to PascalCase `*Error`/`*Exception` naming detection without raising.
5. Verify `exclude_exception_class_symbols(code, symbols)` preserves ordering of `behavioral_symbols`, deduplicates cleanly, and keeps exception classes out of behavioral helper verification queues, fault targets, and `StratifiedMaxSAT` retraction sets with `m4_llm_calls == 0`.
