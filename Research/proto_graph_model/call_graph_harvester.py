"""Top-Down Call-Graph Trace Harvester (Tier 3 Auto-Data) for Proto-GraphModel v0.1.

Executes a top-level `super_node` function while transparently instrumenting internal
`sub_node` callees so real-world `(inputs -> output)` Rung 0 traces and verified
`"calls"` edge frequencies are harvested automatically down the call graph — with strict
canonical deduplication, held-out key exclusion, and guaranteed `try/finally` restoration.
"""

from __future__ import annotations

import copy
import functools
import inspect
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_RESEARCH_DIR = _THIS_DIR.parent
if str(_RESEARCH_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_RESEARCH_DIR.parent))
if str(_RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(_RESEARCH_DIR))

try:
    from Research.functional_v1.abundant_verifier import (
        _call_local_with_timeout,
        canon_input_key,
        decode_value,
        encode_value,
    )
except ImportError:
    from functional_v1.abundant_verifier import (  # type: ignore[no-redef]
        _call_local_with_timeout,
        canon_input_key,
        decode_value,
        encode_value,
    )


@dataclass
class HarvestedSubNodePool:
    """Deduplicated Rung 0 traces harvested for a single internal `sub_node`."""

    sub_node_name: str
    traces: List[Dict[str, Any]] = field(default_factory=list)
    total_calls_observed: int = 0
    deduped_count: int = 0
    excluded_heldout_hits: int = 0
    error_calls: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sub_node_name": self.sub_node_name,
            "traces": list(self.traces),
            "total_calls_observed": self.total_calls_observed,
            "deduped_count": self.deduped_count,
            "excluded_heldout_hits": self.excluded_heldout_hits,
            "error_calls": self.error_calls,
        }


@dataclass
class CallGraphHarvestResult:
    """Complete output of top-down trace harvesting across a `super_node` -> `sub_node` cluster."""

    super_node_name: str
    super_inputs_run: int
    super_errors: int
    sub_node_pools: Dict[str, HarvestedSubNodePool] = field(default_factory=dict)
    call_edges: Dict[str, int] = field(default_factory=dict)
    call_edge_records: List[Dict[str, Any]] = field(default_factory=list)
    super_traces: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "super_node_name": self.super_node_name,
            "super_inputs_run": self.super_inputs_run,
            "super_errors": self.super_errors,
            "sub_node_pools": {k: v.to_dict() for k, v in self.sub_node_pools.items()},
            "call_edges": dict(self.call_edges),
            "call_edge_records": list(self.call_edge_records),
            "super_traces": list(self.super_traces),
        }


def _bind_call_inputs(fn: Callable[..., Any], args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Bind positional and keyword arguments to canonical `{param_name: value}` dict."""
    try:
        sig = inspect.signature(fn)
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        return {k: copy.deepcopy(v) for k, v in bound.arguments.items()}
    except Exception:
        out: Dict[str, Any] = {f"arg_{i}": copy.deepcopy(a) for i, a in enumerate(args)}
        for k, v in kwargs.items():
            out[str(k)] = copy.deepcopy(v)
        return out


def _normalize_exclude_map(
    exclude_keys_by_node: Optional[Dict[str, Iterable[Any]]],
) -> Dict[str, Set[str]]:
    """Convert raw input dicts or canonical key strings per node into exact `canon_input_key` sets."""
    out: Dict[str, Set[str]] = {}
    if not exclude_keys_by_node:
        return out
    for node_name, items in exclude_keys_by_node.items():
        keys: Set[str] = set()
        for item in items:
            if isinstance(item, str):
                keys.add(item)
            elif isinstance(item, dict):
                inp = item.get("inputs") if "inputs" in item and isinstance(item.get("inputs"), dict) else item
                keys.add(canon_input_key(inp))
        out[str(node_name)] = keys
    return out


class CallGraphHarvester:
    """Non-intrusive top-down call-graph trace harvester for multi-function clusters."""

    def __init__(self, *, default_timeout_s: float = 0.5) -> None:
        self.default_timeout_s = float(default_timeout_s)

    def harvest_from_namespace(
        self,
        namespace: Dict[str, Any],
        super_node_name: str,
        sub_node_names: Sequence[str],
        super_inputs: Sequence[Dict[str, Any]],
        *,
        exclude_keys_by_node: Optional[Dict[str, Iterable[Any]]] = None,
        max_traces_per_sub_node: int = 500,
        case_timeout_s: Optional[float] = None,
    ) -> CallGraphHarvestResult:
        """Instrument `sub_node_names` inside `namespace`, execute `super_node_name`, and restore."""
        timeout = float(case_timeout_s if case_timeout_s is not None else self.default_timeout_s)
        if super_node_name not in namespace or not callable(namespace[super_node_name]):
            raise ValueError(f"super_node '{super_node_name}' not found or not callable in namespace")

        excluded_map = _normalize_exclude_map(exclude_keys_by_node)
        target_subs = [name for name in sub_node_names if name in namespace and callable(namespace[name])]

        pools: Dict[str, HarvestedSubNodePool] = {name: HarvestedSubNodePool(sub_node_name=name) for name in target_subs}
        seen_keys: Dict[str, Set[str]] = {name: set() for name in target_subs}
        edge_counts: Dict[Tuple[str, str], int] = {}
        call_stack: List[str] = []

        originals: Dict[str, Callable[..., Any]] = {name: namespace[name] for name in target_subs}

        def _make_wrapper(sub_name: str, orig_fn: Callable[..., Any]) -> Callable[..., Any]:
            @functools.wraps(orig_fn)
            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                caller = call_stack[-1] if call_stack else super_node_name
                edge_counts[(caller, sub_name)] = edge_counts.get((caller, sub_name), 0) + 1
                pool = pools[sub_name]
                pool.total_calls_observed += 1

                # Snapshot arguments BEFORE execution in case the function mutates containers
                bound_dec = _bind_call_inputs(orig_fn, args, kwargs)
                encoded_inp = {k: encode_value(v) for k, v in bound_dec.items()}
                key = canon_input_key(encoded_inp)

                call_stack.append(sub_name)
                try:
                    result = orig_fn(*args, **kwargs)
                except Exception:
                    pool.error_calls += 1
                    raise
                finally:
                    call_stack.pop()

                if key in excluded_map.get(sub_name, set()):
                    pool.excluded_heldout_hits += 1
                elif key not in seen_keys[sub_name] and len(pool.traces) < max_traces_per_sub_node:
                    seen_keys[sub_name].add(key)
                    pool.traces.append(
                        {
                            "inputs": encoded_inp,
                            "output": encode_value(result),
                            "origin": "call_graph_harvest",
                            "caller": caller,
                        }
                    )
                    pool.deduped_count = len(pool.traces)
                return result

            return _wrapped

        super_traces: List[Dict[str, Any]] = []
        super_errors = 0
        super_excluded = excluded_map.get(super_node_name, set())
        super_seen: Set[str] = set()

        try:
            for sub_name, orig_fn in originals.items():
                namespace[sub_name] = _make_wrapper(sub_name, orig_fn)

            super_fn = namespace[super_node_name]
            for item in super_inputs:
                raw_inp = dict(item.get("inputs") if isinstance(item, dict) and "inputs" in item else item)
                dec_inp = {k: decode_value(v) for k, v in raw_inp.items()}
                call_stack.clear()
                call_stack.append(super_node_name)
                ok, res, _err = _call_local_with_timeout(super_fn, copy.deepcopy(dec_inp), timeout_s=timeout)
                call_stack.clear()
                if not ok:
                    super_errors += 1
                    continue
                enc_inp = {k: encode_value(v) for k, v in dec_inp.items()}
                skey = canon_input_key(enc_inp)
                if skey not in super_excluded and skey not in super_seen:
                    super_seen.add(skey)
                    super_traces.append(
                        {
                            "inputs": enc_inp,
                            "output": encode_value(res),
                            "origin": "call_graph_super_run",
                        }
                    )
        finally:
            for sub_name, orig_fn in originals.items():
                namespace[sub_name] = orig_fn

        call_edges = {f"{src}->{dst}": cnt for (src, dst), cnt in sorted(edge_counts.items())}
        call_edge_records = [
            {
                "src_id": src,
                "dst_id": dst,
                "edge_type": "calls",
                "weight": float(cnt),
                "call_count": int(cnt),
            }
            for (src, dst), cnt in sorted(edge_counts.items())
        ]
        return CallGraphHarvestResult(
            super_node_name=super_node_name,
            super_inputs_run=len(super_inputs),
            super_errors=super_errors,
            sub_node_pools=pools,
            call_edges=call_edges,
            call_edge_records=call_edge_records,
            super_traces=super_traces,
        )

    def harvest_from_module(
        self,
        module_obj: Any,
        super_node_name: str,
        sub_node_names: Sequence[str],
        super_inputs: Sequence[Dict[str, Any]],
        *,
        exclude_keys_by_node: Optional[Dict[str, Iterable[Any]]] = None,
        max_traces_per_sub_node: int = 500,
        case_timeout_s: Optional[float] = None,
    ) -> CallGraphHarvestResult:
        """Harvest live sub-node traces directly from an imported Python module (restored in `finally`)."""
        return self.harvest_from_namespace(
            module_obj.__dict__,
            super_node_name=super_node_name,
            sub_node_names=sub_node_names,
            super_inputs=super_inputs,
            exclude_keys_by_node=exclude_keys_by_node,
            max_traces_per_sub_node=max_traces_per_sub_node,
            case_timeout_s=case_timeout_s,
        )

    def harvest_from_source(
        self,
        module_source: str,
        super_node_name: str,
        sub_node_names: Sequence[str],
        super_inputs: Sequence[Dict[str, Any]],
        *,
        exclude_keys_by_node: Optional[Dict[str, Iterable[Any]]] = None,
        max_traces_per_sub_node: int = 500,
        case_timeout_s: Optional[float] = None,
    ) -> CallGraphHarvestResult:
        """Compile module source into an isolated namespace and harvest sub-node traces."""
        ns: Dict[str, Any] = {"__builtins__": __builtins__}
        exec(compile(module_source, "<harvest_module>", "exec"), ns, ns)
        return self.harvest_from_namespace(
            ns,
            super_node_name=super_node_name,
            sub_node_names=sub_node_names,
            super_inputs=super_inputs,
            exclude_keys_by_node=exclude_keys_by_node,
            max_traces_per_sub_node=max_traces_per_sub_node,
            case_timeout_s=case_timeout_s,
        )
