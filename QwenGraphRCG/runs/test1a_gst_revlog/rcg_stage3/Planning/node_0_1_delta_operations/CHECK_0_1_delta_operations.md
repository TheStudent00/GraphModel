---
id: gst_revlog_rcg.delta_operations.check
---
# CHECK 0_1 — delta_operations

- [ ] All 5 owned `in_file: true` symbols (`DeltaOp`, `compute_node_oid`, `encode_delta`, `apply_delta`, `KIND_DELTA`) are implemented.
- [ ] Zero co-node excluded symbols are redefined inside this slice.
- [ ] `CORE` frontmatter, `## sub_nodes` projection, and links pass `plan.sh check --strict`.
