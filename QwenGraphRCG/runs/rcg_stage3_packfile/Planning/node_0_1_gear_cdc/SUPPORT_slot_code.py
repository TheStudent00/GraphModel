from typing import Iterator, Tuple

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

def gear_table(seed: int = GEAR_SEED) -> List[int]:
    rng = random.Random(seed)
    return [rng.getrandbits(64) for _ in range(256)]

def mask_for_average(avg_size: int) -> int:
    bits = max(1, avg_size.bit_length() - 1)
    return (1 << bits) - 1

def iter_fixed(handle: BinaryIO, chunk_size: int = MIN_CHUNK) -> Iterator[Tuple[int, bytes]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    offset = 0
    while True:
        chunk_bytes = handle.read(chunk_size)
        if not chunk_bytes:
            break
        yield offset, chunk_bytes
        offset += len(chunk_bytes)

def iter_cdc(handle: BinaryIO, min_size: int = MIN_CHUNK, avg_size: int = AVG_CHUNK, max_size: int = MAX_CHUNK) -> Iterator[Tuple[int, bytes]]:
    if not (0 < min_size <= avg_size <= max_size):
        raise ValueError("Invalid chunk size range")
    table = gear_table(GEAR_SEED)
    mask = mask_for_average(avg_size)
    h = 0
    buf = bytearray()
    offset = 0
    while True:
        chunk_bytes = handle.read(READ_BLOCK)
        if not chunk_bytes:
            break
        for b in chunk_bytes:
            h = ((h << 1) + table[b]) & MASK64
            buf.append(b)
            if len(buf) >= max_size or (len(buf) >= min_size and (h & mask) == 0):
                yield offset, bytes(buf)
                buf.clear()
                h = 0
                offset += len(chunk_bytes)
    if buf:
        yield offset, bytes(buf)

def iter_content_defined(handle: BinaryIO, min_size: int = MIN_CHUNK, avg_size: int = AVG_CHUNK, max_size: int = MAX_CHUNK) -> Iterator[Tuple[int, bytes]]:
    return iter_cdc(handle, min_size, avg_size, max_size)
