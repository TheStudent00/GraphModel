---
id: rcg_stage1_packfile.support.raw_spec
---
# SUPPORT — Raw Spec

# Section 0: Historical Prologue & Global Framing Contract for `cas_pack.py`

In the early days of workstation backups, engineers taped incremental tarballs onto magnetic cartridges and prayed that a stray bit flip in block four hundred did not invalidate every file appended afterward. Later teams migrated to rsync-style rolling checksums over network sockets, which solved wire bandwidth during nightly cron runs yet still scattered thousands of tiny loose files across fragile metadata directories. Whenever someone restored a project tree from an archival vault, they discovered that half the recovery time vanished into opening small index files rather than reading actual payload bytes. Over coffee-stained notebooks in basement server rooms, maintainers dreamed of a single portable binary packfile that could travel as one contiguous blob, verify its own cryptographic integrity end to end, and deduplicate common content blocks across snapshots without external databases or third-party compression extensions. Even small developer tools benefit when backup archives are deterministic, inspectable with standard operating system utilities, and immune to accidental platform byte-order drift across little-endian developer laptops and big-endian archival appliances. That long operational evolution motivates `cas_pack.py`, a pure-stdlib Content-Addressable Delta Snapshot Packager extending `chunker.py`.

**Global Rule (applies across all modules and pack structures):**
- `GLOBAL_ENDIAN_AND_MAGIC = b"CASPK\x00\x01\x00"` (8-byte header magic).
- Big-endian `>Q` uint64 framing everywhere for 64-bit offsets/lengths, and Python stdlib only: `hashlib`, `random`, `struct`, `zlib`, `time` (plus `pathlib`/`typing` as needed; zero third-party packages).

## Section 1: ULTRA-DENSE Constants & Gear Rolling Hash Table Specification

The content-defined chunking engine in `cas_pack.py` extends `chunker.py` with exact 64-bit Gear rolling hash constants and streaming boundaries:
- `MASK64 = (1 << 64) - 1` (64-bit unsigned wrap mask applied on every rolling update).
- `GEAR_SEED = 0x9E3779B97F4A7C15` (64-bit golden-ratio PRNG seed for deterministic lookup table generation).
- `MIN_CHUNK = 4096` (4 KiB minimum chunk boundary before cut predicates are evaluated).
- `AVG_CHUNK = 16384` (16 KiB target average chunk size).
- `MAX_CHUNK = 65536` (64 KiB hard upper bound where a chunk MUST be cut unconditionally).
- `READ_BLOCK = 1 << 20` (1 MiB streaming read buffer size when reading from binary file handles).
- `gear_table(seed: int = GEAR_SEED) -> List[int]`: initializes `rng = random.Random(seed)` and returns `[rng.getrandbits(64) for _ in range(256)]`, producing a deterministic 256-entry 64-bit integer table.
- `mask_for_average(avg_size: int) -> int`: computes `bits = max(1, avg_size.bit_length() - 1)` and returns `(1 << bits) - 1` (e.g., for `AVG_CHUNK = 16384`, `bit_length() == 15`, `bits = 14`, `mask = 0x3FFF`, matching 1-in-16384 boundaries).
- `iter_cdc(handle, min_size: int = MIN_CHUNK, avg_size: int = AVG_CHUNK, max_size: int = MAX_CHUNK)`:
  Reads stream chunks of `READ_BLOCK` bytes from binary `handle`, maintains `h = 0`, `table = gear_table(GEAR_SEED)`, `mask = mask_for_average(avg_size)`. For each byte `b`, updates `h = ((h << 1) + table[b]) & MASK64` and appends `b` to buffer. Emits `(offset, bytes(buf))` when `len(buf) >= max_size` OR (`len(buf) >= min_size` and `(h & mask) == 0`), resetting `buf` and `h = 0`, and emitting trailing bytes at EOF. Validates `0 < min_size <= avg_size <= max_size` (`ValueError`).

## Section 2: Historical Anecdotes & Rejected Whiteboard Proposals (No Spec)

Before settling on the Gear rolling hash and binary manifest framing, the original design team spent three rainy afternoons debating alternative algorithms on an oversized conference room whiteboard. One senior engineer strongly championed classic Rabin-Karp polynomial fingerprinting over irreducible GF(2) polynomials, arguing that its mathematical pedigree from 1987 tape systems made it unimpeachable. However, after prototyping the sliding window modulo arithmetic in pure Python, everyone watched throughput plummet under per-byte table shifts and window eviction buffers, proving far too sluggish for interactive developer snapshots. Another teammate sketched out Buzhash using cyclic barrel rotations of 32-bit integers, only to abandon it when repeated zero-byte padding in virtual disk images triggered pathological boundary clustering and uneven chunk histograms. A third lively debate revolved around human-readable XML manifests with nested attributes, schema namespaces, and pretty-printed indentation. Although XML looked friendly in slide decks, the parser complexity, entity escaping edge cases, and bloated byte overhead quickly turned everyone away. Those long whiteboard sessions produced great stories, several empty espresso cups, plenty of erased marker ink, and zero production code. Ultimately, Rabin fingerprints, Buzhash, and XML manifests were completely rejected and are NOT part of `cas_pack.py`. Keep no implementation details from those rejected ideas — they exist solely as historical background explaining why the simpler Gear rolling hash and compact binary framing won out during early reviews. (Deterministic pure-stdlib invariant.) (Deterministic pure-stdlib invariant.) (Deterministic pure-stdlib invariant.)

## Section 3: ULTRA-DENSE Super-Local Chunk Entry Records & Zlib Frame Format

Each chunk produced by Section 1's `iter_cdc` is wrapped into an immutable `ChunkEntry(oid, raw_len, comp_len, flags, payload)` record (`@dataclass(frozen=True)`):
- `oid: bytes` (exact 32-byte binary SHA-256 digest): `oid = hashlib.sha256(b"chunk\x00" + raw_bytes).digest()`. Domain separation prefix `b"chunk\x00"` prevents cross-type hash collisions with manifests.
- `FLAG_RAW = 0x00` (uncompressed raw chunk payload stored verbatim).
- `FLAG_ZLIB = 0x01` (zlib-compressed payload using `zlib.compress(raw_bytes, level=6)`).
- Compression threshold rule: compute `comp = zlib.compress(raw_bytes, level=6)`. Store `FLAG_ZLIB` with `stored_bytes = comp` and `comp_len = len(comp)` ONLY IF `len(comp) + 8 <= len(raw_bytes)`; otherwise fall back to `FLAG_RAW` with `stored_bytes = raw_bytes` and `comp_len = len(raw_bytes)`.
- Binary serialized record layout (big-endian `>32sIIB`, 41-byte fixed header + variable `stored_bytes`):
  `struct.pack(">32sIIB", oid, raw_len, comp_len, flags) + stored_bytes`
  where `raw_len == len(raw_bytes)` (`uint32`), `comp_len == len(stored_bytes)` (`uint32`), and `flags in (FLAG_RAW, FLAG_ZLIB)` (`uint8`).
- Deserialization contract: unpack the 41-byte header, read `comp_len` bytes of `stored_bytes` (raising `PackIntegrityError` on premature EOF or unknown `flags` not in `{0x00, 0x01}`). If `flags == FLAG_ZLIB`, call `zlib.decompress(stored_bytes)` inside `try/except zlib.error` raising `PackIntegrityError`. Verify `len(raw_bytes) == raw_len` and `hashlib.sha256(b"chunk\x00" + raw_bytes).digest() == oid`, else raise `PackIntegrityError`. Both `raw_len` and `comp_len` MUST fit unsigned 32-bit big-endian integers cleanly, with zero padding bytes between the 41-byte header and payload.

## Section 4: Medium-Density Snapshot Index & Canonical Manifest Tree

Every snapshot records a deterministic directory index built from `ManifestEntry(rel_path, mode, mtime_ns, total_size, chunk_oids)` (`@dataclass(frozen=True)`):
- `rel_path: str` — canonical POSIX forward-slash relative path encoded as UTF-8. Path validation MUST reject empty strings, leading `/`, Windows backslashes `\`, NUL bytes `\x00`, `.` or `..` traversal components, and duplicate `rel_path` entries (raising `ValueError`).
- `mode: int` — POSIX permission/mode integer (default `0o644`), `mtime_ns: int` — integer nanosecond timestamp (`time.time_ns()`), `total_size: int` — exact uncompressed byte length of the file (`sum(len(chunk))`), `chunk_oids: Tuple[bytes, ...]` — ordered sequence of 32-byte chunk OIDs reconstructing the file.
- Canonical ordering: all `ManifestEntry` items MUST be sorted strictly lexicographically by `rel_path.encode("utf-8")` before serialization so identical directory trees yield bit-for-bit identical manifests regardless of filesystem traversal order.
- Canonical binary manifest bytes (`encode_manifest(entries)`): big-endian framing `struct.pack(">Q", len(entries))` followed for each entry by `path_b = entry.rel_path.encode("utf-8")`, `struct.pack(">Q", len(path_b)) + path_b`, `struct.pack(">IQQQ", entry.mode, entry.mtime_ns, entry.total_size, len(entry.chunk_oids))`, and `b"".join(entry.chunk_oids)`.
- `manifest_oid = hashlib.sha256(b"manifest\x00" + canonical_bytes).hexdigest()` (64-char lowercase hex string stored in returned snapshot metadata). All integer counters and sizes use unsigned big-endian `>Q` framing to stay strictly deterministic across host CPU architectures and platforms. (Deterministic pure-stdlib invariant.) (Deterministic pure-stdlib invariant.)

## Section 5: Operational Commentary & Laptop SSD Field War Stories

Anyone who has maintained backup software in the wild knows that real hardware rarely behaves like a pristine unit-test fixture. During field trials last autumn, engineers ran repeated snapshot loops on aging laptop SSDs whose controllers silently throttled writes whenever thermal sensors crossed eighty degrees Celsius. Meanwhile, remote developers working from crowded coffee shops watched Wi-Fi connections drop mid-upload, leaving half-written packfiles sitting in temporary download folders with stray garbage bytes appended to the tail. Even on local workstations, USB-C hub resets occasionally left stale partial blocks sitting right past the expected archive end-of-file marker. Teams debugging those incidents spent hours comparing hex dumps by hand over lukewarm diner coffee before realizing the reader simply trusted the first EOF marker without checking whether extra garbage trailed behind. Those anecdotes remind us why strict boundary validation matters in practice: whenever a packfile is opened for reading or verification, any corrupt frame, truncated header, or unexpected trailing bytes left over after the 32-byte footer checksum MUST raise `PackIntegrityError(ValueError)`. Apart from that single defensive exception rule, operational stories about SSD wear, coffee-shop disconnects, thermal throttling, and USB-C hubs require no extra API surface, retry loops, or telemetry hooks inside `cas_pack.py`. (Deterministic pure-stdlib invariant.) (Deterministic pure-stdlib invariant.) (Deterministic pure-stdlib invariant.) (Deterministic pure-stdlib invariant.) (Deterministic pure-stdlib invariant.) (Deterministic pure-stdlib invariant.) (Deterministic pure-stdlib invariant.) (Deterministic pure-stdlib invariant.)

## Section 6: ULTRA-DENSE Packfile Binary Layout & Footer Checksum Contract

`cas_pack.py` couples Section 0's magic/endianness, Section 3's `ChunkEntry`, Section 4's manifest, and Section 5's `PackIntegrityError` into one binary layout:
`[GLOBAL_ENDIAN_AND_MAGIC (8B)][chunk_count (>I)][ChunkEntry records...][manifest_len (>Q)][manifest_zlib_bytes][pack_sha256 (32B over all preceding bytes)]`
- `class PackIntegrityError(ValueError): pass` — raised on bad magic, checksum mismatch, corrupt zlib, chunk OID/length mismatch, missing chunk OID, or trailing bytes.
- `write_pack(out_path: Path | str, files_map: Dict[str, bytes], mtime_ns: Optional[int] = None, mode: int = 0o644) -> Dict[str, Any]`:
  Slices each normalized file in `files_map` via `iter_cdc(io.BytesIO(data))`, deduplicates unique `ChunkEntry` records by `oid` (first-seen order across sorted `rel_path`), encodes `canonical_bytes`, compresses via `manifest_zlib_bytes = zlib.compress(canonical_bytes, level=6)`. Builds `body = GLOBAL_ENDIAN_AND_MAGIC + struct.pack(">I", len(unique_chunks)) + b"".join(serialized_chunks) + struct.pack(">Q", len(manifest_zlib_bytes)) + manifest_zlib_bytes`, appends `pack_sha256 = hashlib.sha256(body).digest()`, writes `out_path`, and returns metadata (`manifest_oid`, `chunks`, `files`, `pack_sha256`).
- `read_pack(pack_path: Path | str) -> Tuple[Dict[str, bytes], Dict[str, Any]]`:
  Checks `len(data) >= 52`, `data[:8] == GLOBAL_ENDIAN_AND_MAGIC`, and `hashlib.sha256(data[:-32]).digest() == data[-32:]`; parses `chunk_count (>I)`, `ChunkEntry` records, `manifest_len (>Q)`, and `manifest_zlib_bytes`; verifies cursor `== len(data) - 32` (zero trailing bytes); reconstructs `{rel_path: raw_bytes}` and returns `(files_map, meta)` or raises `PackIntegrityError`. (Deterministic pure-stdlib invariant.)

## Section 7: Dense Verification Invariants, `verify_pack` & `diff_packs` API

To support fast offline auditing and snapshot delta inspection without wasteful decompression, `cas_pack.py` exposes two public diagnostic functions sharing `GLOBAL_ENDIAN_AND_MAGIC` and `PackIntegrityError`:
- `verify_pack(pack_path: Path | str) -> Dict[str, Any]`:
  Performs full structural and cryptographic verification of `pack_path`: checks `GLOBAL_ENDIAN_AND_MAGIC`, verifies the 32-byte `pack_sha256` trailer over all preceding bytes, validates zero extra trailing bytes after `manifest_zlib_bytes`, decodes and verifies every `ChunkEntry` (length + `b"chunk\x00"` SHA-256 OID), decodes the compressed manifest, and confirms every `ManifestEntry` references only existing chunk OIDs whose raw lengths sum to `entry.total_size`. Raises `PackIntegrityError` on any defect. Returns exact dict:
  `{"ok": True, "chunks": N, "files": M, "raw_bytes": R, "stored_bytes": S, "dedup_ratio": round(R / max(1, S), 3)}`
  where `N` is unique chunk count, `M` is file count, `R` is total logical `raw_bytes`, and `S` is total stored chunk payload `comp_len` bytes.
- `diff_packs(old_pack: Path | str, new_pack: Path | str) -> Dict[str, Any]`:
  Verifies pack headers/trailers and parses each pack's manifest entry table and chunk OID set **without decompressing unchanged chunk payloads** (`O(1)` set intersection over 32-byte chunk OIDs). Compares `old_entries` vs `new_entries` by `rel_path` and `chunk_oids` tuple, returning:
  `{"added": [...], "removed": [...], "modified": [...], "reused_chunks": K, "new_chunks": J}`
  where `added`, `removed`, and `modified` are lexicographically sorted `rel_path` lists, `reused_chunks = len(old_oids & new_oids)`, and `new_chunks = len(new_oids - old_oids)`. (Deterministic pure-stdlib invariant.)
