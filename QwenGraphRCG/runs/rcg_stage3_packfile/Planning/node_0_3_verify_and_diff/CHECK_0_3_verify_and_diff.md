---
id: rcg_stage1_packfile.verify_and_diff.check
---
# CHECK 0_3 — verify_and_diff

- [ ] All 3 owned `in_file: true` symbols (`PackIntegrityError`, `verify_pack`, `diff_packs`) are implemented.
- [ ] Zero co-node excluded symbols are redefined inside this slice.
- [ ] `CORE` frontmatter, `## sub_nodes` projection, and links pass `plan.sh check --strict`.
