---
id: gst_revlog_rcg.core_data_validation.check
---
# CHECK 0_0 — core_data_validation

- [ ] All 5 owned `in_file: true` symbols (`REVLOG_MAGIC`, `INDEX_ENTRY_STRUCT`, `NULL_REV`, `RevlogIntegrityError`, `KIND_SNAPSHOT`) are implemented.
- [ ] Zero co-node excluded symbols are redefined inside this slice.
- [ ] `CORE` frontmatter, `## sub_nodes` projection, and links pass `plan.sh check --strict`.
