"""Controlled Adversarial Cross-Block RCG + ResNet-3D Block-Diagonal Benchmark (N=12, B=4).

Compares 3 controlled Block-Diagonal 3D (`block_diag_3d`, ResNet z=0 pair skip) arms:
  Arm A: Intra-block order (`|i-j|=3 <= B=4`), `rcg_repartition=False`
  Arm B: Adversarial cross-block order (`|i-j|=9 > B=4`), `rcg_repartition=False`
  Arm C: Adversarial cross-block order (`|i-j|=9 > B=4`), `rcg_repartition=True`

Uses 3 idle tlp1 llama-server ports (:8082, :8083, :8084; 6 concurrent slots)
with live `tqdm` dual progress bars via `gm2._make_bar`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import graph_model_v2 as gm2
import xray_block_diag_n12 as base_bench

DEFAULT_OUT_JSON = THIS_DIR / "live_rcg_and_resnet_bdiag_results.json"
DEFAULT_CACHE_PATH = Path("/tmp/xray_rcg_resnet_bdiag_cache.json")

# Shuffled into 3 blocks of 4 so all 3 planted pairs sit in SEPARATE diagonal pyramids (|pos_a - pos_b| = 9 > B=4):
#   Blk 0: [S0, S4, S8, S1]
#   Blk 1: [S5, S9, S2, S6]
#   Blk 2: [S10, S3, S7, S11]
ADVERSARIAL_ORDER: List[int] = [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]
ADVERSARIAL_DOCUMENT_TEXT: str = "".join(base_bench.SECTIONS[i] for i in ADVERSARIAL_ORDER)

PLANTED_PAIRS: List[Tuple[int, int, str]] = [
    (0, 3, "B0:(S0,S3)"),
    (4, 7, "B1:(S4,S7)"),
    (8, 11, "B2:(S8,S11)"),
]


class MultiPortQwenBackend:
    """Load-balanced HTTP backend across :8082, :8083, :8084 (6 slots) with thread-safe disk cache."""

    def __init__(
        self,
        urls: Sequence[str] = (
            "http://127.0.0.1:8082",
            "http://127.0.0.1:8083",
            "http://127.0.0.1:8084",
        ),
        model_name: str = "Qwen/Qwen2.5-Coder-7B-Instruct",
        max_concurrency: int = 6,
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
        start_idx = self.urls.index(url)
        for attempt in range(4):
            target_url = self.urls[(start_idx + attempt) % len(self.urls)]
            req = urllib.request.Request(
                f"{target_url}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(req, timeout=240) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"].strip()
            except (
                urllib.error.URLError,
                urllib.error.HTTPError,
                http.client.RemoteDisconnected,
                TimeoutError,
                socket.timeout,
                OSError,
            ) as exc:
                last_exc = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"MultiPortQwenBackend failed after retries: {last_exc}")

    def complete(self, role: str, system_prompt: str, user_prompt: str, max_new_tokens: int = 256) -> str:
        k = self._key(role, system_prompt, user_prompt, max_new_tokens)
        with self._lock:
            cached = self._cache.get(k)
            if cached is not None:
                return cached
            url = self.urls[self._rr % len(self.urls)]
            self._rr += 1
        out = self._call_one(url, system_prompt, user_prompt, max_new_tokens)
        with self._lock:
            self._cache[k] = out
            self._save_cache()
        return out

    def complete_batch(self, items: List[Tuple[str, str, str, int]]) -> List[str]:
        if not items:
            return []
        results: List[Optional[str]] = [None] * len(items)
        pending: List[Tuple[int, str, str, str, int, str]] = []
        with self._lock:
            for idx, (role, sys_p, usr_p, max_tok) in enumerate(items):
                ck = self._key(role, sys_p, usr_p, max_tok)
                if ck in self._cache:
                    results[idx] = self._cache[ck]
                else:
                    url = self.urls[self._rr % len(self.urls)]
                    self._rr += 1
                    pending.append((idx, role, sys_p, usr_p, max_tok, ck, url))

        if pending:
            def _worker(task: Tuple[int, str, str, str, int, str, str]) -> Tuple[int, str, str]:
                idx, _, sys_p, usr_p, max_tok, ck, url = task
                out = self._call_one(url, sys_p, usr_p, max_tok)
                return idx, ck, out

            with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_concurrency) as ex:
                for idx, ck, out in ex.map(_worker, pending):
                    results[idx] = out
                    with self._lock:
                        self._cache[ck] = out
            with self._lock:
                self._save_cache()

        return [r if r is not None else "" for r in results]


def _check_co_block(perm: Sequence[int], order_map: Sequence[int], block_size: int = 4) -> Dict[str, Any]:
    """Check which original planted pairs land inside the same block_size super-section after perm."""
    reordered_orig_ids = [order_map[p] for p in perm]
    pos_of_orig = {orig_id: pos for pos, orig_id in enumerate(reordered_orig_ids)}
    co_located: Dict[str, bool] = {}
    for a, b, name in PLANTED_PAIRS:
        blk_a = pos_of_orig[a] // block_size
        blk_b = pos_of_orig[b] // block_size
        co_located[name] = (blk_a == blk_b)
    return {
        "reordered_orig_ids": reordered_orig_ids,
        "co_located_pairs": co_located,
        "co_located_count": sum(1 for v in co_located.values() if v),
    }


def _run_arm(
    arm_id: str,
    label: str,
    doc_text: str,
    order_map: Sequence[int],
    rcg_repartition: bool,
    inner_backend: Any,
    arm_bar: Any,
) -> Dict[str, Any]:
    call_bar = gm2._make_bar(total=112, desc=f"{arm_id}: {label}", unit="call", position=1, leave=False)
    cb = base_bench.CountingBackend(inner_backend, bar=call_bar)
    pyr = gm2.Pyramid(
        section_size=base_bench.SECTION_WIDTH,
        local_depth=1,
        role_label=f"xray.{arm_id}",
        overlap_ratio=0.0,
        pyramid_mode="digestion",
        pyramid_basis="block_diag_3d",
        super_section_size=4,
        rcg_repartition=rcg_repartition,
    )
    t0 = time.perf_counter()
    res = pyr.forward(doc_text, cb, task_directive="Extract all constants, exact arithmetic results, and cross-section conflicts.")
    leaves = res.local_down[-1]
    distilled = base_bench._distill_final(cb, arm_id, leaves)
    dt = time.perf_counter() - t0
    call_bar.close()
    arm_bar.update(1)

    score = base_bench.score_factoids(distilled)
    perm = list(pyr.last_rcg_permutation)
    co_info = _check_co_block(perm, order_map, block_size=4)
    return {
        "arm_id": arm_id,
        "label": label,
        "rcg_repartition": rcg_repartition,
        "order_map": list(order_map),
        "rcg_perm": perm,
        "reordered_orig_ids": co_info["reordered_orig_ids"],
        "co_located_pairs": co_info["co_located_pairs"],
        "co_located_count": co_info["co_located_count"],
        "total_calls": cb.calls,
        "call_counts": dict(res.call_counts),
        "batched_steps": res.batched_steps,
        "wall_time_s": round(dt, 2),
        "score": score,
        "distilled_preview": distilled[:1800],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="Run offline deterministic check instead of live tlp1")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--urls", nargs="+", default=["http://127.0.0.1:8082", "http://127.0.0.1:8083", "http://127.0.0.1:8084"])
    ap.add_argument("--concurrency", type=int, default=6)
    args = ap.parse_args()

    if args.mock:
        inner: Any = base_bench.MockN12Backend()
        mode = "mock"
    else:
        inner = MultiPortQwenBackend(urls=args.urls, max_concurrency=args.concurrency)
        mode = "live_tlp1_3port"

    arm_specs = [
        ("arm_a_intra_resnet", "Intra-Block ResNet Skip (rcg=False)", base_bench.FULL_DOCUMENT_TEXT, list(range(12)), False),
        ("arm_b_adv_unclustered", "Adversarial Cross-Block (rcg=False)", ADVERSARIAL_DOCUMENT_TEXT, ADVERSARIAL_ORDER, False),
        ("arm_c_adv_rcg", "Adversarial Cross-Block + RCG (rcg=True)", ADVERSARIAL_DOCUMENT_TEXT, ADVERSARIAL_ORDER, True),
    ]

    t_all = time.perf_counter()
    arm_bar = gm2._make_bar(total=len(arm_specs), desc=f"X-Ray RCG+ResNet ({mode})", unit="arm", position=0)
    results: List[Dict[str, Any]] = []
    for arm_id, label, doc_text, order_map, rcg_flag in arm_specs:
        r = _run_arm(arm_id, label, doc_text, order_map, rcg_flag, inner, arm_bar)
        results.append(r)
        s = r["score"]
        print(
            f"[{arm_id}] recall={s['total_matched']}/{s['total_factoids']} ({s['recall']*100:.1f}%) "
            f"T1={s['t1_hits']}/{s['t1_total']} T2={s['t2_hits']}/{s['t2_total']} "
            f"co_blocks={r['co_located_count']}/3 calls={r['total_calls']} dt={r['wall_time_s']}s "
            f"missed={s['missed']}"
        )
    arm_bar.close()

    payload = {
        "mode": mode,
        "total_wall_time_s": round(time.perf_counter() - t_all, 2),
        "arms": results,
    }
    if not args.mock:
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[SAVED] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
