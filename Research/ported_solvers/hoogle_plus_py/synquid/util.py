"""1-to-1 port of src/Synquid/Util.hs (TyGuS/hoogle_plus commit 225a1d0)."""

from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, TypeVar

K = TypeVar("K")
V = TypeVar("V")
T = TypeVar("T")

MAX_CNT: int = 99999
INFINITY: float = float("inf")


def split_by(delimiter: str, s: str) -> List[str]:
    if not s:
        return []
    return s.split(delimiter)


def delete_at(idx: int, xs: Sequence[T]) -> List[T]:
    return [x for i, x in enumerate(xs) if i != idx]


def remove_last(ch: str, s: str) -> str:
    """1-to-1 port of Synquid.Util.removeLast: drop from the last occurrence of `ch` onward."""
    idx = s.rfind(ch)
    if idx == -1:
        return s
    return s[:idx]


def lookup_with_error(blame: str, key: K, mp: Dict[K, V]) -> V:
    if key not in mp:
        raise KeyError(f"Failed to find in {blame}: {key!r}")
    return mp[key]


def group_by_map(mp: Dict[K, V]) -> Dict[V, List[K]]:
    """1-to-1 port of Synquid.Util.groupByMap: invert map grouping keys with equal values."""
    out: Dict[V, List[K]] = {}
    for k, v in mp.items():
        out.setdefault(v, []).append(k)
    return out


def un_partition_map(mp: Dict[K, Iterable[V]]) -> Dict[V, K]:
    out: Dict[V, K] = {}
    for k, vs in mp.items():
        for v in vs:
            out[v] = k
    return out


def group_tuples(pairs: Sequence[Tuple[K, List[V]]]) -> List[Tuple[K, List[V]]]:
    grouped: Dict[K, List[V]] = {}
    for k, vs in sorted(pairs, key=lambda x: x[0]):  # type: ignore[arg-type,return-value]
        grouped.setdefault(k, []).extend(vs)
    return list(grouped.items())


def as_integer(s: str) -> Optional[int]:
    if s and s.isdigit():
        return int(s)
    return None


def show_full_precision(x: float) -> str:
    return f"{x:.6f}"


def show_float(x: float) -> str:
    return f"{x:.2f}"


def mk_one_line(s: str) -> str:
    return " ".join(line.strip() for line in s.splitlines() if line.strip())


def disjoint(s1: Set[T], s2: Set[T]) -> bool:
    return s1.isdisjoint(s2)
