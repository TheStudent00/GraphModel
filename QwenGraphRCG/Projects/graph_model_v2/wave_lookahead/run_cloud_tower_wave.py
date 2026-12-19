"""Orchestrator for the 4-Lane Parallel Progressive Cumulative Wave on cloud-tower."""

from __future__ import annotations

import argparse
import atexit
import fcntl
import hashlib
import concurrent.futures
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

WAVE_DIR = Path(__file__).resolve().parent
PARENT_DIR = WAVE_DIR.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

import graph_model_v2 as gm2
from wave_lookahead.cumulative_lanes import FundTrackingBackend, build_lane_mind
from wave_lookahead.micro_task import (
    MICRO_KV_ANSWER_CANVAS,
    MICRO_KV_SPEC,
    VALID_MICRO_KV_PY,
    run_micro_kv_verification_hook,
)

LLAMA_BIN_DIR = "/data/Programming/models/qwen_rcg/llama_bin/llama-b13397"
MODEL_PATH = "/data/Programming/models/qwen_rcg/qwen2.5-coder-7b-instruct-q4_k_m-00001-of-00002.gguf"

LANES = [
    ("lane1_c1_c2", 8081, ["C1_RoleZoom_Fund", "C2_CompositeEnvelope"]),
    ("lane2_c1_c3", 8082, ["C1_RoleZoom_Fund", "C2_CompositeEnvelope", "C3_CanonicalBlock2Trinity"]),
    ("lane3_c1_c4", 8083, ["C1_RoleZoom_Fund", "C2_CompositeEnvelope", "C3_CanonicalBlock2Trinity", "C4_GlobalProtoRCG"]),
    ("lane4_c1_c6", 8084, ["C1..C4", "C5_RCGClusteringDistance", "C6_RCGCoordinateCompression"]),
]


class MockMicroKVBackend:
    """Offline deterministic backend exercising repair loop + zoom IN/OUT + C1..C6."""

    def __init__(self, test_repair_loop: bool = True) -> None:
        self.test_repair_loop = test_repair_loop
        self.coder_calls = 0
        self.model_name = "mock-micro-kv"
        self._lock = threading.Lock()

    def complete(self, role: str, system_prompt: str, user_prompt: str, max_new_tokens: int = 512) -> str:
        if role.endswith(".context") or role.endswith(".context_public"):
            if "VERDICT: FAIL" in user_prompt:
                return "Invariants active: repair failing kv cases.\nZOOM: IN"
            if "VERDICT: PASS" in user_prompt:
                return "Invariants active: verified kv parser.\nZOOM: OUT"
            return "Invariants active: preserve parse_kv_config contract.\nZOOM: HOLD"
        if role.endswith(".state") or role.endswith(".state_public") or role.endswith(".service_private"):
            return f"[{role}] RCG state updated."
        if role == "local_mixer":
            return "MIXED_LOCAL: " + " | ".join(ln.strip()[:60] for ln in user_prompt.splitlines()[:4] if ln.strip())
        if role == "global_mixer":
            return "MIXED_GLOBAL: " + " | ".join(ln.strip()[:60] for ln in user_prompt.splitlines()[:4] if ln.strip())
        if role in ("local_infuser", "global_infuser"):
            return "INFUSED: " + user_prompt.splitlines()[-2][:100]
        if role in ("block_3d_diag", "directed_3d_diag"):
            return "DIAG_3D: " + user_prompt.splitlines()[-1][:80]
        if role in ("block_3d_pair", "directed_3d_off"):
            return "COMPARE: aligned.\nFACTOID: [RESOLVED] parse_kv_config invariants."
        if role.startswith("coder_cluster_liaison.") or role.startswith("lab_cluster_liaison.") or role.startswith("output_cluster_liaison."):
            return f"[STAFF_REPORT {role}]\nVerified micro_kv_parser scope.\nETA_TICKS: 1 | FUND_SHARE: 0.5 | PRIORITY: 1.0"
        if role == "input_module.service":
            return "[INTSUM]\nDigested micro_kv_parser spec.\nNEXT_RECEIVER: logistics_module\nSUGGESTED_CONTACTS: coder_module, lab_module"
        if role == "logistics_module.service":
            return "[OPORD]\nDispatch parse_kv_config.\nNEXT_RECEIVER: coder_module\nRESPOND_TO: lab_module, output_module\nETA_TICKS: 1\nPRIORITY: 1.0\nFUND_SHARE: 0.5\nSUGGESTED_CONTACTS: coder_module, lab_module, output_module"
        if role == "coder_module.service":
            with self._lock:
                self.coder_calls += 1
                c = self.coder_calls
            if self.test_repair_loop and c == 1:
                broken = VALID_MICRO_KV_PY.replace('if not sec:\n                raise ValueError("Empty section header")', "pass")
                return f"[SITREP]\nInitial candidate.\n```python\n{broken}\n```\nNEXT_RECEIVER: lab_module"
            return f"[SITREP]\nVerified candidate.\n```python\n{VALID_MICRO_KV_PY}\n```\nNEXT_RECEIVER: lab_module"
        if role == "lab_module.service":
            verdict = "PASS" if "passed=True" in user_prompt or "6/6 tests passed" in user_prompt else "FAIL"
            nxt = "output_module" if verdict == "PASS" else "coder_module"
            return f"[TESTREP]\nVERDICT: {verdict}\nNEXT_RECEIVER: {nxt}"
        if role == "output_module.service":
            return f"[DISPATCH]\n{user_prompt}\nNEXT_RECEIVER: none"
        return f"[{role}] OK"

    def complete_batch(self, items: List[Tuple[str, str, str, int]]) -> List[str]:
        return [self.complete(r, s, u, max_new_tokens=m) for (r, s, u, m) in items]


def _start_llama_servers(runs_dir: Path) -> List[subprocess.Popen]:
    procs: List[subprocess.Popen] = []
    env = os.environ.copy()
    so_dirs = sorted({str(p.parent) for p in Path("/data/Programming/models/qwen_rcg").rglob("*.so*")})
    if LLAMA_BIN_DIR not in so_dirs:
        so_dirs.insert(0, LLAMA_BIN_DIR)
    env["LD_LIBRARY_PATH"] = ":".join(so_dirs + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))

    def _cleanup() -> None:
        for p in procs:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()

    atexit.register(_cleanup)

    for lane_id, port, _ in LANES:
        log_path = runs_dir / f"llama_{lane_id}_{port}.log"
        log_f = open(log_path, "w", encoding="utf-8", buffering=1)
        p = subprocess.Popen(
            [
                f"{LLAMA_BIN_DIR}/llama-server",
                "-m", MODEL_PATH,
                "--host", "127.0.0.1",
                "--port", str(port),
                "-t", "7",
                "-c", "16384",
                "--parallel", "2",
                "-cb",
                "-b", "512",
            ],
            stdout=log_f,
            stderr=subprocess.STDOUT,
            env=env,
        )
        procs.append(p)

    # Wait for /health 200 on all 4 ports
    for lane_id, port, _ in LANES:
        healthy = False
        for _ in range(120):
            for p in procs:
                if p.poll() is not None:
                    raise RuntimeError(f"llama-server exited early rc={p.returncode} (check {runs_dir})")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        healthy = True
                        break
            except Exception:
                time.sleep(1.0)
        if not healthy:
            raise RuntimeError(f"llama-server on 127.0.0.1:{port} ({lane_id}) failed healthcheck")
    return procs


def _run_one_lane(
    lane_id: str,
    port: int,
    features: List[str],
    runs_dir: Path,
    mock: bool,
    status_lock: threading.Lock,
    status_map: Dict[str, Any],
    pbar: Any,
) -> Dict[str, Any]:
    lane_dir = runs_dir / lane_id
    lane_dir.mkdir(parents=True, exist_ok=True)
    log_path = runs_dir / f"{lane_id}.log"
    rcg_dir = lane_dir / "rcg_store"

    hook_reports: List[Dict[str, Any]] = []
    base_hook = run_micro_kv_verification_hook(work_dir=lane_dir / "tmp_verify")

    def tracked_hook(combined_payload: str, msgs: List[gm2.Message]) -> Tuple[bool, str]:
        ok, report = base_hook(combined_payload, msgs)
        m = re.search(r"(\d+/\d+)", report)
        score = m.group(1) if m else ("PASS" if ok else "FAIL")
        hook_reports.append({"ok": ok, "score": score, "first_line": report.splitlines()[0] if report else ""})
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(f"[LAB_HOOK] ok={ok} score={score} | {report.splitlines()[0] if report else ''}\n")
        return ok, report

    if mock:
        raw_backend: Any = MockMicroKVBackend(test_repair_loop=True)
    else:
        class CpuSafeQwenBackend(gm2.QwenBackend):
            """QwenBackend with 600s HTTP timeout and per-lane disk LLM call cache."""

            def __init__(self, *args: Any, cache_path: Path, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                self._cache_path = Path(cache_path)
                self._cache_lock = threading.Lock()
                self._cache: Dict[str, str] = {}
                if self._cache_path.exists():
                    try:
                        loaded = json.loads(self._cache_path.read_text(encoding="utf-8"))
                        if isinstance(loaded, dict):
                            self._cache = {str(k): str(v) for k, v in loaded.items()}
                    except Exception:
                        self._cache = {}

            @staticmethod
            def _cache_key(role: str, system_prompt: str, user_prompt: str, max_new_tokens: int) -> str:
                raw = json.dumps([role, system_prompt, user_prompt, int(max_new_tokens)], ensure_ascii=False)
                return hashlib.sha256(raw.encode("utf-8")).hexdigest()

            def _persist_cache_locked(self) -> None:
                tmp = self._cache_path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(self._cache, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp, self._cache_path)

            def _urlopen_with_retry(self, *args: Any, **kwargs: Any) -> Any:
                import inspect
                sig = inspect.signature(super()._urlopen_with_retry)
                if "timeout" in sig.parameters:
                    kwargs["timeout"] = max(float(kwargs.get("timeout", 600.0)), 600.0)
                return super()._urlopen_with_retry(*args, **kwargs)

            def complete(self, role: str, system_prompt: str, user_prompt: str, max_new_tokens: int = 512) -> str:
                key = self._cache_key(role, system_prompt, user_prompt, max_new_tokens)
                with self._cache_lock:
                    cached = self._cache.get(key)
                if cached is not None:
                    return cached
                out = super().complete(role, system_prompt, user_prompt, max_new_tokens=max_new_tokens)
                with self._cache_lock:
                    self._cache[key] = out
                    self._persist_cache_locked()
                return out

            def complete_batch(self, items: List[Tuple[str, str, str, int]]) -> List[str]:
                keys = [self._cache_key(r, s, u, m) for (r, s, u, m) in items]
                results: List[Any] = [None] * len(items)
                miss_indices: List[int] = []
                miss_items: List[Tuple[str, str, str, int]] = []
                with self._cache_lock:
                    for idx, key in enumerate(keys):
                        if key in self._cache:
                            results[idx] = self._cache[key]
                        else:
                            miss_indices.append(idx)
                            miss_items.append(items[idx])
                if miss_items:
                    miss_outs = super().complete_batch(miss_items)
                    with self._cache_lock:
                        for idx, out in zip(miss_indices, miss_outs):
                            results[idx] = out
                            self._cache[keys[idx]] = out
                        self._persist_cache_locked()
                return [str(x) for x in results]

        raw_backend = CpuSafeQwenBackend(
            api_url=f"http://127.0.0.1:{port}",
            api_key="",
            model_name="qwen2.5-coder-7b-instruct",
            max_concurrency=2,
            gpu_batch_size=2,
            cache_path=lane_dir / "lane_llm_cache.json",
        )
    backend = FundTrackingBackend(raw_backend, initial_fund=1000.0)
    mind = build_lane_mind(
        lane_id=lane_id,
        lab_tool_hook=tracked_hook,
        answer_canvas=MICRO_KV_ANSWER_CANVAS,
        rcg_dir=rcg_dir,
        section_size=480,
    )

    with status_lock:
        status_map[lane_id] = {"status": "running", "port": port, "features": features}
        (runs_dir / "wave_status.json").write_text(json.dumps(status_map, indent=2), encoding="utf-8")

    t0 = time.monotonic()
    err = ""
    res: Dict[str, Any] = {}
    try:
        res = mind.run(
            MICRO_KV_SPEC,
            backend,
            max_ticks=10,
            show_progress=False,
            emit_live_flow=True,
            live_flow_path=lane_dir / "mind_flow_live.json",
        )
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
    wall_s = round(time.monotonic() - t0, 2)

    passed_all = any(h["ok"] for h in hook_reports)
    last_score = hook_reports[-1]["score"] if hook_reports else "0/6"
    raw_chars = int(mind.lane_metrics.get("raw_uncompressed_chars", 0))
    wire_chars = int(mind.lane_metrics.get("wire_compressed_chars", 0))
    ratio = round(wire_chars / raw_chars, 3) if raw_chars > 0 else 1.0
    final_zooms = {
        mname: {c.name: c.zoom_level for c in mod.trinity.cores()}
        for mname, mod in mind.modules.items()
    }
    summary = {
        "lane_id": lane_id,
        "port": port,
        "features": features,
        "passed_all": passed_all,
        "test_score": last_score,
        "hook_reports": hook_reports,
        "wall_time_s": wall_s,
        "total_llm_calls": backend.calls,
        "batch_calls": backend.batch_calls,
        "ticks_run": res.get("ticks_run", 0),
        "remaining_fund": round(backend.remaining_fund, 2),
        "final_zoom_levels": final_zooms,
        "zoom_transitions": mind.lane_metrics.get("zoom_transitions", []),
        "composite_roundtrip_ok": bool(mind.lane_metrics.get("composite_roundtrip_ok", True)),
        "rcg_nodes_count": len(mind.rcg_store.nodes) if mind.rcg_store is not None else 0,
        "rcg_reads": mind.rcg_store.reads if mind.rcg_store is not None else 0,
        "rcg_writes": mind.rcg_store.writes if mind.rcg_store is not None else 0,
        "c5_cluster_reorders": mind.lane_metrics.get("c5_cluster_reorders", []),
        "raw_uncompressed_chars": raw_chars,
        "wire_compressed_chars": wire_chars,
        "compression_ratio": ratio,
        "error": err,
    }
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(json.dumps(summary, indent=2) + "\n")
    with status_lock:
        status_map[lane_id] = {
            "status": "failed" if err else ("passed" if passed_all else "completed_fail"),
            "port": port,
            "wall_time_s": wall_s,
            "calls": backend.calls,
            "score": last_score,
            "error": err,
        }
        (runs_dir / "wave_status.json").write_text(json.dumps(status_map, indent=2), encoding="utf-8")
        if pbar is not None:
            pbar.update(1)
    print(
        f"[TOWER_PROGRESS {len([v for v in status_map.values() if v.get('status') != 'running'])}/4 lanes] "
        f"{lane_id}: ok={passed_all} score={last_score} calls={backend.calls} wall={wall_s}s",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true", help="Run with offline MockMicroKVBackend")
    parser.add_argument("--runs-dir", type=str, default=str(WAVE_DIR / "runs"))
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    idle_lock_fd = -1
    idle_lock_path = "/data/tower_queue/locks/compute.lock"
    if not args.mock and os.path.isdir(os.path.dirname(idle_lock_path)):
        try:
            idle_lock_fd = os.open(idle_lock_path, os.O_CREAT | os.O_RDWR, 0o666)
        except OSError:
            idle_lock_fd = os.open(idle_lock_path, os.O_RDONLY)
        print(f"[IDLE_GUARD_LOCK] Acquiring {idle_lock_path}...", flush=True)
        fcntl.flock(idle_lock_fd, fcntl.LOCK_EX)
        print(f"[IDLE_GUARD_LOCK] Held {idle_lock_path} for wave duration.", flush=True)

    try:
        _run_wave_main(args, runs_dir)
    finally:
        if idle_lock_fd >= 0:
            try:
                fcntl.flock(idle_lock_fd, fcntl.LOCK_UN)
            finally:
                os.close(idle_lock_fd)


def _run_wave_main(args: argparse.Namespace, runs_dir: Path) -> None:
    print("[TOWER_PLAN] total_steps=6 unit=steps", flush=True)
    if not args.mock:
        socket.setdefaulttimeout(600.0)
        _orig_urlopen = urllib.request.urlopen

        def _cpu_safe_urlopen(url: Any, data: Any = None, timeout: Any = 600.0, *uargs: Any, **ukwargs: Any) -> Any:
            eff = 600.0 if timeout is None or timeout is socket._GLOBAL_DEFAULT_TIMEOUT else max(float(timeout), 600.0)
            return _orig_urlopen(url, data=data, timeout=eff, *uargs, **ukwargs)

        urllib.request.urlopen = _cpu_safe_urlopen  # type: ignore[assignment]
        print("[TOWER_STEP 1/6] Starting 4 isolated llama-server instances on 127.0.0.1:8081..8084 (-t 7 -c 16384 --parallel 2 -cb -b 512)", flush=True)
        _start_llama_servers(runs_dir)
    else:
        print("[TOWER_STEP 1/6] Using offline MockMicroKVBackend across 4 virtual lanes", flush=True)

    print("[TOWER_STEP 2/6] Launching 4 cumulative lookahead lanes concurrently", flush=True)
    pbar = gm2._make_bar(total=4, desc="4-Lane Wave", unit="lane")
    status_lock = threading.Lock()
    status_map: Dict[str, Any] = {}

    t0 = time.monotonic()
    summaries: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(_run_one_lane, lid, port, feats, runs_dir, args.mock, status_lock, status_map, pbar)
            for (lid, port, feats) in LANES
        ]
        for fut in concurrent.futures.as_completed(futs):
            summaries.append(fut.result())
    if pbar is not None:
        pbar.close()

    summaries.sort(key=lambda d: d["port"])
    wave_wall = round(time.monotonic() - t0, 2)
    wave_summary = {
        "mode": "mock" if args.mock else "cloud_tower_qwen25_coder_7b",
        "wave_wall_time_s": wave_wall,
        "all_lanes_passed": all(s["passed_all"] and not s["error"] for s in summaries),
        "lanes": summaries,
    }
    out_path = runs_dir / "wave_summary.json"
    out_path.write_text(json.dumps(wave_summary, indent=2), encoding="utf-8")
    print(f"[TOWER_STEP 6/6] Wave complete in {wave_wall}s -> {out_path}", flush=True)
    print(json.dumps(wave_summary, indent=2), flush=True)
    if not wave_summary["all_lanes_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
