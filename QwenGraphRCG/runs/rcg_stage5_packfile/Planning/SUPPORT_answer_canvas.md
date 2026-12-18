---
id: rcg_stage1_packfile.support.answer_canvas
---
# SUPPORT — Answer Canvas

## Required Symbol Contract (`ANSWER_CANVAS`)

```text
=== ANSWER_CANVAS ===
MODE: packfile_module_synthesis
EXPECTED_FORMAT: pure-stdlib Python module inside a single ```python ... ``` block
REQUIRED_SYMBOLS: GLOBAL_ENDIAN_AND_MAGIC, MASK64, GEAR_SEED, MIN_CHUNK, AVG_CHUNK, MAX_CHUNK, READ_BLOCK, FLAG_RAW, FLAG_ZLIB, PackIntegrityError, ChunkEntry, ManifestEntry, gear_table, mask_for_average, iter_fixed, iter_content_defined, iter_cdc, write_pack, read_pack, verify_pack, diff_packs
FIELD[target_domain]: Binary CAS packfile writer/reader with fixed & Gear-CDC chunking + SHA-256 footer (cas_pack.py)
FIELD[constraints]: Pure Python stdlib only; raise PackIntegrityError(ValueError) on corrupt/truncated/trailing data
FIELD[downstream_coder]: coder_module
```

### Extracted Symbols (21)

- `GLOBAL_ENDIAN_AND_MAGIC`
- `MASK64`
- `GEAR_SEED`
- `MIN_CHUNK`
- `AVG_CHUNK`
- `MAX_CHUNK`
- `READ_BLOCK`
- `FLAG_RAW`
- `FLAG_ZLIB`
- `PackIntegrityError`
- `ChunkEntry`
- `ManifestEntry`
- `gear_table`
- `mask_for_average`
- `iter_fixed`
- `iter_content_defined`
- `iter_cdc`
- `write_pack`
- `read_pack`
- `verify_pack`
- `diff_packs`

## `input_module` `[INTSUM]` Summary

```plaintext
[INTSUM]
=== PROJECTED_FACTOID_LEAVES ===
- GLOBAL_ENDIAN_AND_MAGIC = b"CASPK\x00\x01\x00"
- MASK64 = 0xFFFFFFFFFFFFFFFF
- GEAR_SEED = 0x9E3779B97F4A7C15
- MIN_CHUNK = 4096
- AVG_CHUNK = 16384
- MAX_CHUNK = 65536
- READ_BLOCK = 1 << 20
- FLAG_RAW = 0x00
- FLAG_ZLIB = 0x01
- PackIntegrityError = ValueError
- ChunkEntry = dataclass(oid: bytes, raw_len: int, comp_len: int, flags: int)
- ManifestEntry = dataclass(rel_path: str, mode: int, mtime_ns: int, total_size: int, chunk_oids: tuple[bytes, ...])
- gear_table = dict[int, bytes]
- mask_for_average = lambda x: x & MASK64
- iter_fixed = lambda handle, size: iter(lambda: handle.read(size), b"")
- iter_content_defined = lambda handle, size: iter(lambda: handle.read(size), b"")
- iter_cdc = lambda handle, min_size=MIN_CHUNK, avg_size=AVG_CHUNK, max_size=MAX_CHUNK: iter(lambda: handle.read(max_size), b"")
- write_pack = lambda handle, entries, manifest_length, zlib_bytes, sha256_checksum: ...
- read_pack = lambda handle: ...
- verify_pack = lambda data: ...
- diff_packs = lambda pack1, pack2: ...

=== ANSWER_CANVAS ===
MODE: packfile_module_synthesis
EXPECTED_FORMAT: pure-stdlib Python module inside a single ```python ... ``` block
REQUIRED_SYMBOLS: GLOBAL_ENDIAN_AND_MAGIC, MASK64, GEAR_SEED, MIN_CHUNK, AVG_CHUNK, MAX_CHUNK, READ_BLOCK, FLAG_RAW, FLAG_ZLIB, PackIntegrityError, ChunkEntry, ManifestEntry, gear_table, mask_for_average, iter_fixed, iter_content_defined, iter_cdc, write_pack, read_pack, verify_pack, diff_packs
FIELD[target_domain]: Binary CAS packfile writer/reader with fixed & Gear-CDC chunking + SHA-256 footer (cas_pack.py)
FIELD[constraints]: Pure Python stdlib only; raise PackIntegrityError(ValueError) on corrupt/truncated/trailing data
FIELD[downstream_coder]: coder_module

NEXT_RECEIVER: logistics_module
SUGGESTED_CONTACTS: logistics_module, coder_module, lab_module
```
