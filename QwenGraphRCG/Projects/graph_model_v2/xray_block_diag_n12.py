"""Head-to-Head N=12 (B=3 x M=4) Single-Core Factoid X-Ray Benchmark.

Compares 3 single-Core Pyramid bases on 12 specification sections (3 super-sections of 4):
  1. `2d` (d_local=1)
  2. `block_3d` (Coarse K->B 1D pre-pooling + B x B top 3D, B=3)
  3. `block_diag_3d` (True Block-Diagonal B*(M*M) 3D Multi-Pyramid, B=3, M=4, d_local=1)

Ground truth F* = 18 deterministic factoids:
  - 12 Tier-1 atomic constants (1 per section S0..S11)
  - 6 Tier-2 planted intra-super-section |i - j| = 3 couplings:
      Block 0: (S0, S3) arithmetic product + timing TTL conflict
      Block 1: (S4, S7) arithmetic product + type adapter mismatch
      Block 2: (S8, S11) latency budget overrun + arithmetic fee product

Supports `--mock` (offline deterministic check) and live dual-port `llama-server` execution
across `:8082` and `:8084` with `tqdm` dual progress bars and disk caching.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import graph_model_v2 as gm2

DEFAULT_OUT_JSON = THIS_DIR / "live_block_diag_n12_results.json"
DEFAULT_CACHE_PATH = Path("/tmp/xray_bdiag_cache.json")
SECTION_WIDTH = 480


@dataclass(frozen=True)
class FactoidSpec:
    fid: str
    tier: str  # "T1" | "T2_B0" | "T2_B1" | "T2_B2"
    sec_a: int
    sec_b: int
    canonical: str
    required_groups: Tuple[Tuple[str, ...], ...]


def _pad_section(raw: str, width: int = SECTION_WIDTH) -> str:
    """Pad each section to exact fixed width ending in newline so slice_sections(..., width, 0.0) yields 12 exact sections."""
    base = raw.strip()
    filler = (
        " Architecture teams record these baseline specification clauses verbatim across release audits "
        "so downstream service validators, scheduler pools, and telemetry collectors preserve exact bounds."
    )
    while len(base) + 1 < width:
        need = width - 1 - len(base)
        if need >= len(filler):
            base += filler
        else:
            snippet = filler[:need].rstrip()
            if len(snippet) < need:
                snippet = snippet + ("." * (need - len(snippet)))
            base += snippet
    return base[: width - 1] + "\n"


RAW_SECTIONS: List[str] = [
    # Block 0: S0..S3
    (
        "[Section S0: Shard Router & Auth Gate]\n"
        "ShardRouter.SHARD_BASE = 45 defines the base virtual shard count per cluster tier. "
        "AuthGate.TOKEN_TTL = 180 seconds enforces strict token expiration without grace window."
    ),
    (
        "[Section S1: Ingest Multiplexer Ring]\n"
        "IngestMux.RING_SLOTS = 128 allocates fixed lock-free ingress buffers on each worker thread "
        "for deterministic bounded backpressure under burst load."
    ),
    (
        "[Section S2: Lease Store Epoch Policy]\n"
        "LeaseStore.EPOCH_LIMIT = 900 bounds the maximum logical lease generations retained in active memory "
        "before snapshot compaction checkpoints metadata."
    ),
    (
        "[Section S3: Replica Topology & Session GC]\n"
        "ReplicaNode.REPLICA_FACTOR = 6 specifies synchronous partition replicas, giving "
        "ReplicaNode.TOTAL_SHARDS = ShardRouter.SHARD_BASE * ReplicaNode.REPLICA_FACTOR. "
        "SessionGC.SWEEP_INTERVAL = 240 seconds triggers background session cleanup."
    ),
    # Block 1: S4..S7
    (
        "[Section S4: Ledger Batch & Event Emitter]\n"
        "LedgerBatch.BATCH_QUANTUM = 32 sets the atomic records per micro-batch unit. "
        "EventEmitter.EMIT_TYPE = RawLedgerFrame defines the wire struct produced upstream."
    ),
    (
        "[Section S5: Delta Codec Windowing]\n"
        "DeltaCodec.WINDOW_SIZE = 512 configures the sliding dictionary frame span in kilobytes "
        "across sequential block compression passes."
    ),
    (
        "[Section S6: Index Compactor Fan-In]\n"
        "IndexCompactor.MERGE_FANIN = 14 caps simultaneous SSTable streams merged per compaction pass "
        "to bound disk read amplification."
    ),
    (
        "[Section S7: Stream Cap & Audit Sink]\n"
        "StreamCap.MAX_QUANTA = 8 bounds queued quanta per worker, giving "
        "StreamCap.MAX_ITEMS = LedgerBatch.BATCH_QUANTUM * StreamCap.MAX_QUANTA. "
        "AuditSink.INGEST_TYPE = VerifiedLedgerFrame is strictly required downstream."
    ),
    # Block 2: S8..S11
    (
        "[Section S8: Journal Sync & Billing Meter]\n"
        "JournalSync.WAL_SYNC_MS = 65 milliseconds defines worst-case synchronous fsync duration. "
        "BillingMeter.UNIT_TARIFF = 150 sets the base millicent rate per committed block."
    ),
    (
        "[Section S9: Cache Warmup Prefetch]\n"
        "CacheWarmup.PREFETCH_KB = 768 pins read-ahead pages during cold node recovery "
        "before traffic drains onto newly promoted replicas."
    ),
    (
        "[Section S10: Retry Queue Backoff Cap]\n"
        "RetryQueue.BACKOFF_CAP_MS = 1200 limits exponential jittered retry delay "
        "for idempotent RPC dispatches."
    ),
    (
        "[Section S11: SLO Watch & Tier Policy]\n"
        "SloWatch.P99_BUDGET_MS = 40 milliseconds sets the hard commit latency ceiling. "
        "TierPolicy.SURCHARGE_MULT = 4 scales billing via "
        "TierPolicy.TOTAL_FEE = BillingMeter.UNIT_TARIFF * TierPolicy.SURCHARGE_MULT."
    ),
]

SECTIONS: List[str] = [_pad_section(s) for s in RAW_SECTIONS]
FULL_DOCUMENT_TEXT: str = "".join(SECTIONS)

GROUND_TRUTH_FACTOIDS: List[FactoidSpec] = [
    FactoidSpec("T1_0", "T1", 0, 0, "ShardRouter.SHARD_BASE = 45", (("shardrouter", "shard_base"), ("45",))),
    FactoidSpec("T1_1", "T1", 1, 1, "IngestMux.RING_SLOTS = 128", (("ingestmux", "ring_slots"), ("128",))),
    FactoidSpec("T1_2", "T1", 2, 2, "LeaseStore.EPOCH_LIMIT = 900", (("leasestore", "epoch_limit"), ("900",))),
    FactoidSpec("T1_3", "T1", 3, 3, "ReplicaNode.REPLICA_FACTOR = 6", (("replicanode", "replica_factor"), ("6",))),
    FactoidSpec("T1_4", "T1", 4, 4, "LedgerBatch.BATCH_QUANTUM = 32", (("ledgerbatch", "batch_quantum"), ("32",))),
    FactoidSpec("T1_5", "T1", 5, 5, "DeltaCodec.WINDOW_SIZE = 512", (("deltacodec", "window_size"), ("512",))),
    FactoidSpec("T1_6", "T1", 6, 6, "IndexCompactor.MERGE_FANIN = 14", (("indexcompactor", "merge_fanin"), ("14",))),
    FactoidSpec("T1_7", "T1", 7, 7, "StreamCap.MAX_QUANTA = 8", (("streamcap", "max_quanta"), ("8",))),
    FactoidSpec("T1_8", "T1", 8, 8, "JournalSync.WAL_SYNC_MS = 65", (("journalsync", "wal_sync_ms"), ("65",))),
    FactoidSpec("T1_9", "T1", 9, 9, "CacheWarmup.PREFETCH_KB = 768", (("cachewarmup", "prefetch_kb"), ("768",))),
    FactoidSpec("T1_10", "T1", 10, 10, "RetryQueue.BACKOFF_CAP_MS = 1200", (("retryqueue", "backoff_cap_ms"), ("1200",))),
    FactoidSpec("T1_11", "T1", 11, 11, "SloWatch.P99_BUDGET_MS = 40", (("slowatch", "p99_budget_ms"), ("40",))),
    # Block 0 (S0, S3) |i-j|=3 couplings
    FactoidSpec("T2_B0_ARITH", "T2_B0", 0, 3, "RESOLVED: TOTAL_SHARDS = 45 * 6 = 270", (("total_shards", "shard"), ("270",))),
    FactoidSpec("T2_B0_CONFLICT", "T2_B0", 0, 3, "CONFLICT: TOKEN_TTL (180s) < SWEEP_INTERVAL (240s) => 60s gap", (("180",), ("240",))),
    # Block 1 (S4, S7) |i-j|=3 couplings
    FactoidSpec("T2_B1_ARITH", "T2_B1", 4, 7, "RESOLVED: MAX_ITEMS = 32 * 8 = 256", (("max_items", "quanta", "batch_quantum"), ("256",))),
    FactoidSpec("T2_B1_TYPE", "T2_B1", 4, 7, "TYPE_GAP: RawLedgerFrame != VerifiedLedgerFrame", (("rawledgerframe",), ("verifiedledgerframe",))),
    # Block 2 (S8, S11) |i-j|=3 couplings
    FactoidSpec("T2_B2_CONFLICT", "T2_B2", 8, 11, "CONFLICT: WAL_SYNC_MS (65ms) > P99_BUDGET_MS (40ms) => 25ms overrun", (("65",), ("40",))),
    FactoidSpec("T2_B2_ARITH", "T2_B2", 8, 11, "RESOLVED: TOTAL_FEE = 150 * 4 = 600", (("total_fee", "tariff", "surcharge"), ("600",))),
]


def score_factoids(output_text: str) -> Dict[str, Any]:
    low = output_text.lower()
    matched: List[str] = []
    missed: List[str] = []
    tier_hits = {"T1": 0, "T2_B0": 0, "T2_B1": 0, "T2_B2": 0}
    tier_totals = {"T1": 12, "T2_B0": 2, "T2_B1": 2, "T2_B2": 2}
    for f in GROUND_TRUTH_FACTOIDS:
        ok = all(any(tok in low for tok in grp) for grp in f.required_groups)
        if ok:
            matched.append(f.fid)
            tier_hits[f.tier] += 1
        else:
            missed.append(f.fid)
    t2_hits = tier_hits["T2_B0"] + tier_hits["T2_B1"] + tier_hits["T2_B2"]
    return {
        "total_matched": len(matched),
        "total_factoids": len(GROUND_TRUTH_FACTOIDS),
        "recall": round(len(matched) / len(GROUND_TRUTH_FACTOIDS), 4),
        "t1_hits": tier_hits["T1"],
        "t1_total": tier_totals["T1"],
        "t2_hits": t2_hits,
        "t2_total": 6,
        "tier_hits": tier_hits,
        "matched": matched,
        "missed": missed,
    }


class CountingBackend:
    """Thread-safe wrapper tracking calls and driving live tqdm per-call progress."""

    def __init__(self, inner: Any, bar: Any = None) -> None:
        self.inner = inner
        self.bar = bar
        self.calls = 0
        self.batch_calls = 0
        self._lock = threading.Lock()

    def complete(self, role: str, system_prompt: str, user_prompt: str, max_new_tokens: int = 256) -> str:
        out = self.inner.complete(role, system_prompt, user_prompt, max_new_tokens=max_new_tokens)
        with self._lock:
            self.calls += 1
            if self.bar is not None:
                self.bar.update(1)
        return out

    def complete_batch(self, items: List[Tuple[str, str, str, int]]) -> List[str]:
        if not items:
            return []
        batch_fn = getattr(self.inner, "complete_batch", None)
        if callable(batch_fn):
            outs = list(batch_fn(items))
        else:
            outs = [self.inner.complete(*it) for it in items]
        with self._lock:
            self.calls += len(items)
            self.batch_calls += 1
            if self.bar is not None:
                self.bar.update(len(items))
        return outs


class DualPortQwenBackend:
    """Load-balanced HTTP backend across idle llama-server ports (:8082 and :8084) with disk cache."""

    def __init__(
        self,
        urls: Sequence[str] = ("http://127.0.0.1:8082", "http://127.0.0.1:8084"),
        model_name: str = "Qwen/Qwen2.5-Coder-7B-Instruct",
        max_concurrency: int = 4,
        cache_path: Optional[Path] = DEFAULT_CACHE_PATH,
    ) -> None:
        self.urls = [u.rstrip("/") for u in urls]
        self.model_name = model_name
        self.max_concurrency = max(1, int(max_concurrency))
        self.cache_path = cache_path
        self._cache: Dict[str, str] = {}
        self._lock = threading.Lock()
        self._rr = 0
        if self.cache_path and self.cache_path.exists():
            try:
                self._cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                self._cache = {}

    def _key(self, role: str, system_prompt: str, user_prompt: str, max_new_tokens: int) -> str:
        raw = f"{role}\n---\n{system_prompt}\n---\n{user_prompt}\n---\n{max_new_tokens}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _save_cache(self) -> None:
        if not self.cache_path:
            return
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._cache), encoding="utf-8")
        tmp.replace(self.cache_path)

    def _call_one(self, url: str, system_prompt: str, user_prompt: str, max_new_tokens: int) -> str:
        body = json.dumps(
            {
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "max_tokens": max_new_tokens,
                "temperature": 0.0,
            }
        ).encode("utf-8")
        last_exc: Optional[Exception] = None
        for attempt in range(4):
            target_url = self.urls[(self.urls.index(url) + attempt) % len(self.urls)]
            req = urllib.request.Request(
                f"{target_url}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(req, timeout=240) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"].strip()
            except (urllib.error.URLError, urllib.error.HTTPError, http.client.RemoteDisconnected, TimeoutError, socket.timeout, OSError) as exc:
                last_exc = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"DualPortQwenBackend failed after retries: {last_exc}")

    def complete(self, role: str, system_prompt: str, user_prompt: str, max_new_tokens: int = 256) -> str:
        k = self._key(role, system_prompt, user_prompt, max_new_tokens)
        with self._lock:
            if k in self._cache:
                return self._cache[k]
            url = self.urls[self._rr % len(self.urls)]
            self._rr += 1
        out = self._call_one(url, system_prompt, user_prompt, max_new_tokens)
        with self._lock:
            self._cache[k] = out
            if len(self._cache) % 10 == 0:
                self._save_cache()
        return out

    def complete_batch(self, items: List[Tuple[str, str, str, int]]) -> List[str]:
        if not items:
            return []
        results: List[str] = [""] * len(items)
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_concurrency) as ex:
            futs = {
                ex.submit(self.complete, r, s, u, m): idx
                for idx, (r, s, u, m) in enumerate(items)
            }
            for fut in concurrent.futures.as_completed(futs):
                idx = futs[fut]
                results[idx] = fut.result()
        with self._lock:
            self._save_cache()
        return results


class MockN12Backend:
    """Deterministic structural mock capturing 2d vs coarse block_3d vs true block_diag_3d."""

    _T1_PATTERNS = [
        ("ShardRouter.SHARD_BASE = 45", r"SHARD_BASE\s*=\s*45"),
        ("IngestMux.RING_SLOTS = 128", r"RING_SLOTS\s*=\s*128"),
        ("LeaseStore.EPOCH_LIMIT = 900", r"EPOCH_LIMIT\s*=\s*900"),
        ("ReplicaNode.REPLICA_FACTOR = 6", r"REPLICA_FACTOR\s*=\s*6"),
        ("LedgerBatch.BATCH_QUANTUM = 32", r"BATCH_QUANTUM\s*=\s*32"),
        ("DeltaCodec.WINDOW_SIZE = 512", r"WINDOW_SIZE\s*=\s*512"),
        ("IndexCompactor.MERGE_FANIN = 14", r"MERGE_FANIN\s*=\s*14"),
        ("StreamCap.MAX_QUANTA = 8", r"MAX_QUANTA\s*=\s*8"),
        ("JournalSync.WAL_SYNC_MS = 65", r"WAL_SYNC_MS\s*=\s*65"),
        ("CacheWarmup.PREFETCH_KB = 768", r"PREFETCH_KB\s*=\s*768"),
        ("RetryQueue.BACKOFF_CAP_MS = 1200", r"BACKOFF_CAP_MS\s*=\s*1200"),
        ("SloWatch.P99_BUDGET_MS = 40", r"P99_BUDGET_MS\s*=\s*40"),
    ]

    @classmethod
    def _extract_t1(cls, text: str) -> List[str]:
        return [lbl for lbl, pat in cls._T1_PATTERNS if re.search(pat, text)]

    @staticmethod
    def _extract_couplings(text: str) -> List[str]:
        out: List[str] = []
        if "SHARD_BASE = 45" in text and "REPLICA_FACTOR = 6" in text:
            out.append("RESOLVED: ReplicaNode.TOTAL_SHARDS = 45 * 6 = 270")
        if "TOKEN_TTL = 180" in text and "SWEEP_INTERVAL = 240" in text:
            out.append("CONFLICT: AuthGate.TOKEN_TTL (180s) < SessionGC.SWEEP_INTERVAL (240s) => 60s gap")
        if "BATCH_QUANTUM = 32" in text and "MAX_QUANTA = 8" in text:
            out.append("RESOLVED: StreamCap.MAX_ITEMS = 32 * 8 = 256")
        if "RawLedgerFrame" in text and "VerifiedLedgerFrame" in text:
            out.append("TYPE_GAP: EventEmitter.EMIT_TYPE (RawLedgerFrame) != AuditSink.INGEST_TYPE (VerifiedLedgerFrame)")
        if "WAL_SYNC_MS = 65" in text and "P99_BUDGET_MS = 40" in text:
            out.append("CONFLICT: JournalSync.WAL_SYNC_MS (65ms) > SloWatch.P99_BUDGET_MS (40ms) => 25ms overrun")
        if "UNIT_TARIFF = 150" in text and "SURCHARGE_MULT = 4" in text:
            out.append("RESOLVED: TierPolicy.TOTAL_FEE = 150 * 4 = 600")
        return out

    @staticmethod
    def _retain_structured(text: str) -> List[str]:
        kept: List[str] = []
        keys = (
            "SHARD_BASE", "RING_SLOTS", "EPOCH_LIMIT", "REPLICA_FACTOR",
            "BATCH_QUANTUM", "WINDOW_SIZE", "MERGE_FANIN", "MAX_QUANTA",
            "WAL_SYNC_MS", "PREFETCH_KB", "BACKOFF_CAP_MS", "P99_BUDGET_MS",
            "RESOLVED:", "CONFLICT:", "TYPE_GAP:", "TOTAL_SHARDS", "MAX_ITEMS", "TOTAL_FEE",
            "TOKEN_TTL", "SWEEP_INTERVAL", "RawLedgerFrame", "VerifiedLedgerFrame", "UNIT_TARIFF", "SURCHARGE_MULT",
        )
        for ln in text.splitlines():
            s = ln.strip().lstrip("-* ").strip()
            if any(k in s for k in keys):
                kept.append(s)
        return list(dict.fromkeys(kept))

    def complete(self, role: str, system_prompt: str, user_prompt: str, max_new_tokens: int = 256) -> str:
        # True Block-Diagonal 3D inspects z=0 raw pairs directly inside each M=4 block
        if role == "bdiag_z0_diag":
            lines = self._extract_t1(user_prompt) + self._retain_structured(user_prompt)
            return "\n".join(dict.fromkeys(lines)) or "No local constants."
        if role == "bdiag_z0_pair":
            lines = self._extract_couplings(user_prompt) + self._extract_t1(user_prompt)
            return "\n".join(dict.fromkeys(lines)) or "- INVARIANT: disjoint local specs aligned."
        if role in ("bdiag_local_quad", "bdiag_global_quad", "bdiag_down_infuse"):
            return "\n".join(self._retain_structured(user_prompt)) or "SYNTH: preserved."

        # Coarse block_3d: 1D pre-pooling inside each 4-section block drops secondary cross-pair prose
        if role.startswith("global_mixer"):
            t1 = self._extract_t1(user_prompt)
            retained = [x for x in self._retain_structured(user_prompt) if not any(k in x for k in ("TOKEN_TTL", "RawLedgerFrame", "UNIT_TARIFF"))]
            return "\n".join(dict.fromkeys(t1 + retained)) or "Summary."
        if role == "block_3d_diag":
            return "\n".join(self._extract_t1(user_prompt)) or "DIAG"
        if role == "block_3d_pair":
            c = self._extract_couplings(user_prompt)
            return f"COMPARE: aligned.\nFACTOID: {c[0]}" if c else "COMPARE: aligned.\nFACTOID: NONE"

        # 2D adjacent compression preserves T1 but loses |i-j|=3 couplings
        if role.startswith("local_mixer") or role.startswith("global_infuser"):
            t1 = self._extract_t1(user_prompt)
            retained = [x for x in self._retain_structured(user_prompt) if any(k in x for k in ("RESOLVED:", "CONFLICT:", "TYPE_GAP:"))]
            return "\n".join(dict.fromkeys(t1 + retained)) or "Summary."

        if role == "local_infuser":
            t1 = self._extract_t1(user_prompt)
            retained = self._retain_structured(user_prompt)
            return "\n".join(dict.fromkeys(t1 + retained)) or "Grounded."

        if role.startswith("final_distill"):
            return "\n".join(self._retain_structured(user_prompt))
        return "OK"

    def complete_batch(self, items: List[Tuple[str, str, str, int]]) -> List[str]:
        return [self.complete(r, s, u, m) for (r, s, u, m) in items]


SYS_FINAL = (
    "You merge structured specification summaries without losing exact identifiers, numbers, resolved calculations, "
    "or cross-component conflicts/type mismatches. Deduplicate identical facts and output concise one-fact-per-line bullets."
)


def _distill_final(backend: CountingBackend, label: str, leaf_summaries: Sequence[str]) -> str:
    joined = "\n\n".join(f"--- Leaf S{i} ---\n{txt}" for i, txt in enumerate(leaf_summaries))
    usr = (
        f"Arm: {label}\n"
        "Distill ALL unique canonical atomic constants (12 sections S0..S11) AND ALL cross-section conflicts, "
        "type mismatches, and resolved numerical derivations from the 12 re-grounded leaf nodes below.\n"
        "Rules:\n"
        "1. Emit ONE concise canonical bullet per unique fact (deduplicate repeats).\n"
        "2. Compute exact integer results for any arithmetic formulas (TOTAL_SHARDS, MAX_ITEMS, TOTAL_FEE).\n"
        "3. For any conflict or type mismatch, state BOTH sides and their exact values/types on the same line.\n\n"
        f"{joined}"
    )
    return backend.complete(f"final_distill.{label}", SYS_FINAL, usr, max_new_tokens=512)


def run_benchmark(
    mock: bool = False,
    urls: Sequence[str] = ("http://127.0.0.1:8082", "http://127.0.0.1:8084"),
    show_progress: bool = True,
    out_json: Path = DEFAULT_OUT_JSON,
) -> Dict[str, Any]:
    raw_backend: Any = MockN12Backend() if mock else DualPortQwenBackend(urls=urls, max_concurrency=4)
    arms = [
        ("Arm 1: 2D Pyramid (d=1)", "2d", 1, 3, 44),
        ("Arm 2: Coarse Block-3D (B=3)", "block_3d", 1, 3, 36),
        ("Arm 3: True Block-Diag 3D (B=3, M=4, d=1)", "block_diag_3d", 1, 3, 114),
    ]
    arm_results: List[Dict[str, Any]] = []
    t_all = time.perf_counter()

    arm_bar = gm2._make_bar(total=len(arms), desc="BDiag-N12 Arms", disable=(not show_progress), position=0)
    try:
        for label, basis, d_local, b_cnt, est_calls in arms:
            if arm_bar is not None:
                arm_bar.set_postfix_str(f"arm={basis}")
            call_bar = gm2._make_bar(
                total=est_calls,
                desc=f"{basis}",
                disable=(not show_progress),
                position=1,
                leave=False,
            )
            cb = CountingBackend(raw_backend, bar=call_bar)
            t0 = time.perf_counter()
            try:
                pyr = gm2.Pyramid(
                    section_size=SECTION_WIDTH,
                    local_depth=d_local,
                    overlap_ratio=0.0,
                    pyramid_basis=basis,
                    block_count=b_cnt,
                )
                res = pyr.forward(
                    FULL_DOCUMENT_TEXT,
                    cb,
                    task_directive="Preserve all 12 atomic constants and all cross-section conflicts, type mismatches, and arithmetic formulas.",
                )
                assert len(res.sections) == 12, f"Expected 12 sections, got {len(res.sections)}"
                distilled = _distill_final(cb, basis, res.local_down[0])
                ev = score_factoids(distilled)
                wall = round(time.perf_counter() - t0, 2)
                if call_bar is not None:
                    call_bar.set_postfix_str(f"recall={ev['total_matched']}/18 ({ev['recall']:.0%})")
                arm_results.append(
                    {
                        "label": label,
                        "basis": basis,
                        "block_count": b_cnt,
                        "sections": len(res.sections),
                        "local_depth_used": res.local_depth_used,
                        "global_depth_used": res.global_depth_used,
                        "call_counts": dict(res.call_counts),
                        "total_calls": cb.calls,
                        "batched_steps": res.batched_steps,
                        "wall_time_s": wall,
                        "score": ev,
                        "distilled_output": distilled,
                    }
                )
            finally:
                if call_bar is not None:
                    call_bar.close()
            if arm_bar is not None:
                arm_bar.update(1)
                arm_bar.set_postfix_str(f"last={basis} {ev['total_matched']}/18")
    finally:
        if arm_bar is not None:
            arm_bar.close()

    payload = {
        "mode": "mock" if mock else "live_tlp1_dual_port",
        "model": "MockN12Backend" if mock else "Qwen/Qwen2.5-Coder-7B-Instruct",
        "urls": [] if mock else list(urls),
        "n_sections": 12,
        "block_count": 3,
        "block_size": 4,
        "total_factoids": len(GROUND_TRUTH_FACTOIDS),
        "total_wall_time_s": round(time.perf_counter() - t_all, 2),
        "arms": arm_results,
    }
    if not mock:
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="N=12 (B=3 x M=4) Block-Diagonal 3D X-Ray Benchmark")
    parser.add_argument("--mock", action="store_true", help="Run deterministic offline mock check")
    parser.add_argument("--no-tqdm", action="store_true", help="Disable tqdm progress bars")
    parser.add_argument("--urls", default="http://127.0.0.1:8082,http://127.0.0.1:8084", help="Comma-separated llama-server URLs")
    parser.add_argument("--out", default=str(DEFAULT_OUT_JSON), help="Output JSON path")
    args = parser.parse_args()

    urls = [u.strip() for u in args.urls.split(",") if u.strip()]
    payload = run_benchmark(
        mock=args.mock,
        urls=urls,
        show_progress=(not args.no_tqdm),
        out_json=Path(args.out),
    )
    print(json.dumps(
        {
            "mode": payload["mode"],
            "total_wall_time_s": payload["total_wall_time_s"],
            "arms": [
                {
                    "basis": a["basis"],
                    "calls": a["total_calls"],
                    "call_counts": a["call_counts"],
                    "wall_time_s": a["wall_time_s"],
                    "matched": a["score"]["total_matched"],
                    "t1": a["score"]["t1_hits"],
                    "t2": a["score"]["t2_hits"],
                    "missed": a["score"]["missed"],
                }
                for a in payload["arms"]
            ],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
