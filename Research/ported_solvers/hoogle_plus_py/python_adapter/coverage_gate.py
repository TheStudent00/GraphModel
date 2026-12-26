"""Adapted from PseudoCoup_v4/pseudocoup/ingress/coverage.py (CoverageRecorder).

Tracks every Python AST node and every reflected callable in scope across three
mutually exclusive buckets:
  - handled:   explicitly converted into Hoogle+ Environment symbols/types
  - dropped:   inspected by the adapter and intentionally/unintentionally fell through
  - unvisited: present in the AST or scope namespace but never inspected at all

`handled + dropped + unvisited` partitions every Python construct and callable
so ZERO constructs can silently vanish without failing the coverage gate.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Set, Tuple


class PythonCoverageRecorder:
    """Direct adaptation of PseudoCoup_v4 CoverageRecorder for Python AST + callable reflection."""

    def __init__(self) -> None:
        self.handled: Dict[str, int] = defaultdict(int)
        self.dropped: Dict[str, int] = defaultdict(int)
        self.unvisited: Dict[str, int] = defaultdict(int)
        self._example: Dict[Tuple[str, str], str] = {}
        self._seen_ids: Set[int] = set()
        self._dropped_ids: Set[int] = set()
        self._current_scope: str = "<scope>"

    def start_scope(self, scope_name: str) -> None:
        self._current_scope = scope_name
        self._seen_ids = set()
        self._dropped_ids = set()

    def _note_example(self, bucket: str, kind: str, detail: str) -> None:
        key = (bucket, kind)
        if key not in self._example:
            self._example[key] = f"{self._current_scope}:{detail}"

    def record_seen_obj(self, obj_id: int) -> None:
        self._seen_ids.add(obj_id)

    def record_handled(self, kind: str, detail: str, obj_id: int | None = None) -> None:
        if obj_id is not None:
            self._seen_ids.add(obj_id)
        self.handled[kind] += 1
        self._note_example("handled", kind, detail)

    def record_dropped(self, kind: str, detail: str, obj_id: int | None = None) -> None:
        if obj_id is not None:
            self._seen_ids.add(obj_id)
            self._dropped_ids.add(obj_id)
        self.dropped[kind] += 1
        self._note_example("dropped", kind, detail)

    def finish_ast_audit(self, root_node: ast.AST) -> None:
        """Walk the full Python AST and bucket any unvisited meaningful nodes."""
        for node in ast.walk(root_node):
            nid = id(node)
            if nid not in self._seen_ids:
                kind = type(node).__name__
                lineno = getattr(node, "lineno", 0)
                self.unvisited[kind] += 1
                self._note_example("unvisited", kind, f"L{lineno}")

    def finish_callable_audit(self, scope_items: Iterable[Tuple[str, Any]]) -> None:
        """Audit every callable present in a Python scope/module so none goes unvisited."""
        for name, obj in scope_items:
            if callable(obj) and id(obj) not in self._seen_ids:
                kind = f"callable:{type(obj).__name__}"
                self.unvisited[kind] += 1
                self._note_example("unvisited", kind, name)

    def example_for(self, bucket: str, kind: str) -> str:
        return self._example.get((bucket, kind), "")

    def summary(self) -> Dict[str, Any]:
        return {
            "handled": dict(self.handled),
            "dropped": dict(self.dropped),
            "unvisited": dict(self.unvisited),
            "total_handled": sum(self.handled.values()),
            "total_dropped": sum(self.dropped.values()),
            "total_unvisited": sum(self.unvisited.values()),
        }
