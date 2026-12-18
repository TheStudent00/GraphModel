@dataclass(frozen=True)
class ChunkEntry:
    oid: bytes
    raw_len: int
    comp_len: int
    flags: int
    payload: bytes

@dataclass(frozen=True)
class ManifestEntry:
    rel_path: str
    mode: int
    mtime_ns: int
    total_size: int
    chunk_oids: Tuple[bytes, ...]

def gear_table(seed=GEAR_SEED):
    rng = random.Random(seed)
    return [rng.getrandbits(64) for _ in range(256)]

def mask_for_average(avg_size):
    return (1 << max(1, avg_size.bit_length() - 1)) - 1

def iter_fixed(handle, chunk_size=MIN_CHUNK):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    emit_offset = 0
    while True:
        data = handle.read(chunk_size)
        if not data:
            break
        yield (emit_offset, data)
        emit_offset += len(data)

def iter_cdc(handle, min_size=MIN_CHUNK, avg_size=AVG_CHUNK, max_size=MAX_CHUNK):
    if not (0 < min_size <= avg_size <= max_size):
        raise ValueError("Invalid chunk size range")
    offset = 0
    h = 0
    buf = bytearray()
    table = gear_table()
    mask = mask_for_average(avg_size)
    while True:
        block = handle.read(READ_BLOCK)
        if not block:
            break
        for b in block:
            h = ((h << 1) + table[b]) & MASK64
            buf.append(b)
            if len(buf) >= max_size or (len(buf) >= min_size and (h & mask) == 0):
                out = bytes(buf)
                yield (offset, out)
                offset += len(out)
                buf.clear()
                h = 0
    if buf:
        yield (offset, bytes(buf))

def iter_content_defined(handle, min_size=MIN_CHUNK, avg_size=AVG_CHUNK, max_size=MAX_CHUNK):
    return iter_cdc(handle, min_size, avg_size, max_size)
