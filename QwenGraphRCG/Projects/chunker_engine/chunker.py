import hashlib
import time

FIXED = "fixed"
CONTENT_DEFINED = "content_defined"
READ_BLOCK = 1 << 20
MASK64 = (1 << 64) - 1
GEAR_SEED = 0x9E3779B97F4A7C15

GEAR = gear_table()

def gear_table():
    gear = bytearray(256)
    seed = GEAR_SEED
    for i in range(256):
        seed = (seed * 251 + i) & MASK64
        gear[i] = seed >> 32
    return gear

def mask_for_average(avg_size):
    bits = max(1, avg_size.bit_length() - 1)
    return (1 << bits) - 1

def iter_fixed(handle, size):
    while True:
        data = handle.read(size)
        if not data:
            break
        yield data

def iter_content_defined(handle, min_size, avg_size, max_size):
    rolling = 0
    buffer = bytearray()
    mask = mask_for_average(avg_size)
    while True:
        data = handle.read(READ_BLOCK)
        if not data:
            break
        if len(buffer) < min_size:
            buffer.extend(data)
        else:
            for byte in data:
                rolling = ((rolling << 1) + GEAR[byte]) & MASK64
                buffer.append(byte)
                if (rolling & mask) == 0 or len(buffer) >= max_size:
                    yield bytes(buffer)
                    buffer.clear()
                    rolling = 0
    if buffer:
        yield bytes(buffer)

def piece_name(piece):
    return hashlib.sha256(piece).hexdigest()

def benchmark(path, strategy, min_size, avg_size, max_size, limit_bytes=None):
    with open(path, 'rb') as handle:
        start_time = time.time()
        pieces_read = 0
        total_bytes_read = 0
        if strategy == FIXED:
            for piece in iter_fixed(handle, min_size):
                pieces_read += 1
                total_bytes_read += len(piece)
                if limit_bytes and total_bytes_read >= limit_bytes:
                    break
        elif strategy == CONTENT_DEFINED:
            for piece in iter_content_defined(handle, min_size, avg_size, max_size):
                pieces_read += 1
                total_bytes_read += len(piece)
                if limit_bytes and total_bytes_read >= limit_bytes:
                    break
        end_time = time.time()
        time_taken = end_time - start_time
        performance_metrics = {}
        return {
            "time_taken": time_taken,
            "pieces_read": pieces_read,
            "total_bytes_read": total_bytes_read,
            "performance_metrics": performance_metrics
        }
