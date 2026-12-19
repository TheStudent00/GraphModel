# Global RCG Store

- **@rcg://proto/micro_kv_parser/node_0** (`status=settled`, `parent=@rcg://proto/micro_kv_parser/root`, `co_nodes=['@rcg://proto/micro_kv_parser/node_1', '@rcg://proto/micro_kv_parser/node_2', '@rcg://proto/micro_kv_parser/node_3', '@rcg://proto/micro_kv_parser/node_4']`, `symbols=['Config', 'Context', 'Cross', 'INFUSED', 'Implement', 'Infused', 'Micro', 'Parser', 'Pure', 'Section', 'Skip', 'Stdlib', 'Task', 'ValueError', 'blank', 'comments']`)
  - [From user | respond_to=['output_module']]
# Micro Task: Pure-Stdlib KV Config Parser (`micro_kv_parser`)
Implement pure-stdlib `parse_kv_config(text: str) -> d
- **@rcg://proto/micro_kv_parser/node_1** (`status=settled`, `parent=@rcg://proto/micro_kv_parser/root`, `co_nodes=['@rcg://proto/micro_kv_parser/node_0', '@rcg://proto/micro_kv_parser/node_2', '@rcg://proto/micro_kv_parser/node_3', '@rcg://proto/micro_kv_parser/node_4']`, `symbols=['Context', 'Cross', 'INFUSED', 'Infused', 'Non', 'Section', 'Split', 'ValueError', 'comment', 'empty', 'first', 'has', 'host', 'key', 'level', 'lines']`)
  - 2. `[section]` sets key prefix `"<section>.<key>"` (e.g. `[db]` + `host = localhost` -> `"db.host"`); top-level has no prefix; empty `[]` raises `ValueError`.
3
- **@rcg://proto/micro_kv_parser/node_2** (`status=settled`, `parent=@rcg://proto/micro_kv_parser/root`, `co_nodes=['@rcg://proto/micro_kv_parser/node_0', '@rcg://proto/micro_kv_parser/node_1', '@rcg://proto/micro_kv_parser/node_3', '@rcg://proto/micro_kv_parser/node_4']`, `symbols=['Context', 'Cross', 'INFUSED', 'Infused', 'Non', 'Quoted', 'Section', 'Split', 'Unquoted', 'ValueError', 'bool', 'case', 'cast', 'comment', 'comments', 'empty']`)
  - 3. Non-comment/non-section lines require `=`, else `ValueError`. Split on first `=`, strip key (non-empty) and value.
4. Quoted `"..."` values unescape `"` and 
- **@rcg://proto/micro_kv_parser/node_3** (`status=settled`, `parent=@rcg://proto/micro_kv_parser/root`, `co_nodes=['@rcg://proto/micro_kv_parser/node_0', '@rcg://proto/micro_kv_parser/node_1', '@rcg://proto/micro_kv_parser/node_2', '@rcg://proto/micro_kv_parser/node_4']`, `symbols=['ANSWER_CANVAS', 'Context', 'Cross', 'EXPECTED_FORMAT', 'Expand', 'INFUSED', 'Infused', 'KeyError', 'MODE', 'Python', 'Quoted', 'REQUIRED_SYMBOLS', 'Section', 'Unquoted', 'against', 'already']`)
  - 4. Quoted `"..."` values unescape `"` and `\` and keep inner `#`/`=`. Unquoted values strip trailing `#...` comments and cast `"true"`/`"false"` (case-insensiti
- **@rcg://proto/micro_kv_parser/node_4** (`status=settled`, `parent=@rcg://proto/micro_kv_parser/root`, `co_nodes=['@rcg://proto/micro_kv_parser/node_0', '@rcg://proto/micro_kv_parser/node_1', '@rcg://proto/micro_kv_parser/node_2', '@rcg://proto/micro_kv_parser/node_3']`, `symbols=['ANSWER_CANVAS', 'Context', 'Cross', 'EXPECTED_FORMAT', 'Expand', 'FIELD', 'INFUSED', 'Infused', 'KeyError', 'MODE', 'Python', 'REQUIRED_SYMBOLS', 'Section', 'ValueError', 'against', 'already']`)
  - 5. Expand `${other.key}` against already-defined keys (`KeyError` if undefined).

=== ANSWER_CANVAS ===
MODE: blank
EXPECTED_FORMAT: pure-stdlib Python module i
- **@rcg://proto/micro_kv_parser/root** (`status=settled`, `parent=@rcg://global/root`, `co_nodes=['@rcg://proto/micro_kv_parser/node_0', '@rcg://proto/micro_kv_parser/node_1', '@rcg://proto/micro_kv_parser/node_2', '@rcg://proto/micro_kv_parser/node_3', '@rcg://proto/micro_kv_parser/node_4']`, `symbols=['ANSWER_CANVAS', 'Config', 'Context', 'Cross', 'EXPECTED_FORMAT', 'Expand', 'FIELD', 'INFUSED', 'Implement', 'Infused', 'KeyError', 'MODE', 'Micro', 'Non', 'Parser', 'Pure', 'Python', 'Quoted', 'REQUIRED_SYMBOLS', 'Section', 'Skip', 'Split', 'Stdlib', 'Task']`)
  - Branch micro_kv_parser with 5 leaf nodes
