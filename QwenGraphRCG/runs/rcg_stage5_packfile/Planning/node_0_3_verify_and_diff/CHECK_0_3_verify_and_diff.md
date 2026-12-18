---
id: rcg_stage1_packfile.verify_and_diff.check
---
# CHECK 0_3 — verify_and_diff

- [x] All 3 owned `in_file: true` symbols (`PackIntegrityError`, `verify_pack`, `diff_packs`) are implemented.
- [x] Zero co-node excluded symbols are redefined inside this slice.
- [x] `CORE` frontmatter, `## sub_nodes` projection, and links pass `plan.sh check --strict`.

## Stage 4 sub_node Audit

- status: settled
- attributed_tests: test_verify_pack, test_diff_packs
- repaired_in_stage4: True
- repair_rounds: [2]
