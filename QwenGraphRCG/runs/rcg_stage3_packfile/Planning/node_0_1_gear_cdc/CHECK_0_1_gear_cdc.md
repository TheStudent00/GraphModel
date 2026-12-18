---
id: rcg_stage1_packfile.gear_cdc.check
---
# CHECK 0_1 — gear_cdc

- [ ] All 7 owned `in_file: true` symbols (`ChunkEntry`, `ManifestEntry`, `gear_table`, `mask_for_average`, `iter_fixed`, `iter_content_defined`, `iter_cdc`) are implemented.
- [ ] Zero co-node excluded symbols are redefined inside this slice.
- [ ] `CORE` frontmatter, `## sub_nodes` projection, and links pass `plan.sh check --strict`.
