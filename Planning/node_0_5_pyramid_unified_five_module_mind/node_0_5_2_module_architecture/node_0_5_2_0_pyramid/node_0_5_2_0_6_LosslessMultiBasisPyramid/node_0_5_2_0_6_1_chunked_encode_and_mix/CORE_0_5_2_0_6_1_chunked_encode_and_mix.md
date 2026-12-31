---
id: graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.LosslessMultiBasisPyramid.chunked_encode_and_mix
level: 5
status: draft
settled_by: project-lead
supersedes: null
designation: code (method)
node:
    name: chunked_encode_and_mix
    path: Planning/node_0_5_pyramid_unified_five_module_mind/node_0_5_2_module_architecture/node_0_5_2_0_pyramid/node_0_5_2_0_6_LosslessMultiBasisPyramid/node_0_5_2_0_6_1_chunked_encode_and_mix/CORE_0_5_2_0_6_1_chunked_encode_and_mix.md
super_node:
    name: LosslessMultiBasisPyramid
    path: ../CORE_0_5_2_0_6_LosslessMultiBasisPyramid.md
sub_nodes: []
---

# CORE 0_5_2_0_6_1 — chunked_encode_and_mix

## metadata

- **id:** graph_model.pyramid_unified_five_module_mind.module_architecture.pyramid.LosslessMultiBasisPyramid.chunked_encode_and_mix
- **level:** 5
- **status:** draft
- **designation:** code (method)
- **settled_by:** project-lead
- **supersedes:** null

## super_node

- [LosslessMultiBasisPyramid](../CORE_0_5_2_0_6_LosslessMultiBasisPyramid.md)

## sub_nodes

*(none — leaf node)*

## definition

Adaptive transport layer (`_chunked_encode_batch`, `_chunked_mix_batch`, `_retry_transient_backend_call`, `_is_splittable_gateway_error`) that bounds batch sizes, retries transient HTTP/timeout faults with exponential backoff, and recursively binary-splits oversized `mix_batch` chunks on gateway timeout.

## algorithm_and_behavior

1. **Transient Fault Classification (`_TRANSIENT_HTTP_CODES = {429, 502, 503, 504, 520, 522, 524}`):**
   - `_is_splittable_gateway_error(exc)` returns `True` for `HTTPError` with code in `_TRANSIENT_HTTP_CODES`, `URLError`, `TimeoutError`, or exception message containing `" 524"`, `"524:"`, `"504"`, `"502"`, `"timed out"`, or `"timeout"`.
2. **Exponential Backoff Retry (`_retry_transient_backend_call(fn, max_retries=3)`):**
   - Attempts `fn()` up to `max_retries + 1` times; sleeps `2.0 * (2 ** attempt)` seconds on transient HTTP/URL/Timeout errors; immediately re-raises non-transient errors (e.g., HTTP 400/401/404 or `ValueError`).
3. **Chunked Encoding (`_chunked_encode_batch(backend, items, max_chunk_items=12)`):**
   - Returns `[]` on empty `items`.
   - Slices `items` into contiguous chunks of `max(1, int(max_chunk_items))`, invoking `backend.encode_batch(sub_items, max_vecs=0)` (with `TypeError` fallback to `backend.encode_batch(sub_items)` for minimal test doubles) wrapped in `_retry_transient_backend_call`, concatenating handles in exact input order.
4. **Adaptive Binary-Split Mixing (`_chunked_mix_batch(backend, ops, max_chunk_ops=2)`):**
   - Returns `[]` on empty `ops`.
   - Processes chunks of size `max(1, int(max_chunk_ops))`.
   - Inside `_run_chunk(sub_ops)`:
     - When `len(sub_ops) <= 1`, execute under `_retry_transient_backend_call`.
     - When `len(sub_ops) > 1`, attempt `backend.mix_batch(sub_ops)`; if an exception occurs and `_is_splittable_gateway_error(exc)` is `True`, recursively split at `mid = len(sub_ops) // 2` and return `_run_chunk(sub_ops[:mid]) + _run_chunk(sub_ops[mid:])`; otherwise re-raise immediately.

## rcg_and_kv_invariants

- **Strict Positional Order Preservation:** Returned handle list length and order match `items` / `ops` 1-to-1 regardless of chunking or recursive binary splits.
- **Zero Silent Drop:** Never swallows non-transient errors or returns partial handle lists.

## edge_cases_and_failure_modes

- **Empty `items` or `ops`:** Returns `[]` with zero backend HTTP calls.
- **Persistent 524 on Single Op:** Exhausts `max_retries` (3 retries: 2s, 4s, 8s) and raises loudly so caller checkpointing can preserve progress.

## design

```yaml
decorator: classmethod
inputs:
- name: cls
  type: Type[LosslessMultiBasisPyramid]
  description: Owning pyramid class.
- name: backend
  type: Any
  description: 48-layer KV backend exposing encode_batch and mix_batch.
- name: ops
  type: List[Dict[str, Any]]
  description: Ordered list of encode items or mix_batch op dictionaries.
- name: max_chunk_ops
  type: int
  default: 2
  description: Maximum ops per HTTP mix_batch call (12 for encode_batch).
outputs:
  name: handles
  type: List[Any]
  description: Ordered list of returned 48-layer KV handles matching input cardinality.
raises:
- type: urllib.error.HTTPError
  description: Re-raised on non-transient HTTP errors or after exhausting max_retries on single-op timeout.
- type: TimeoutError
  description: Re-raised after exhausting retries on a single-op chunk.
```

Target: `Research/pyramid_graph_model/module_arch/pyramid.py::LosslessMultiBasisPyramid.{_chunked_encode_batch,_chunked_mix_batch,_retry_transient_backend_call,_is_splittable_gateway_error}`.
