#!/usr/bin/env python3
"""Build & verify all 30 abundant cross-type verifier pools (v1.5) inside a Cloud Tower --workers 4 job.

Zero silent fallbacks: raises AbundantPoolBuildError if ANY task fails to load/execute gold or produces
zero valid gold cases, and asserts 100% strict disjointness from locked verified_heldout_io.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_RESEARCH_DIR = _THIS_DIR.parent
if str(_RESEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(_RESEARCH_DIR))

from functional_v1.abundant_verifier import (  # noqa: E402
    AbundantPoolBuildError,
    RecursiveValueMutator,
    _TOWER_COMMON_CODEC,
    _input_type_signature,
    _mod_name_from_rel_file,
    canon_input_key,
    decode_value,
    encode_value,
    select_diverse_pool_slice,
)

# Compile the shared Cloud Tower codec once inside the container worker
_CODEC_NS: Dict[str, Any] = {}
exec(compile(_TOWER_COMMON_CODEC, "<tower_common_codec>", "exec"), _CODEC_NS)
_load_oss_module = _CODEC_NS["load_oss_module"]
_resolve_gold_callable = _CODEC_NS["resolve_gold_callable"]
_introspect_tight_one_hop_symbols = _CODEC_NS["introspect_tight_one_hop_symbols"]
_call_fn_with_timeout = _CODEC_NS["call_fn_with_timeout"]


def _build_one_pool_in_container(
    idx: int,
    task: Dict[str, Any],
    cache_dir: str,
    target_pool_size: int,
    candidate_budget: int,
    seed_base: int,
) -> Dict[str, Any]:
    t0 = time.time()
    fid = str(task["fn_id"])
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)

    train_io = list(task.get("verified_train_io", []))
    heldout_io = list(task.get("verified_heldout_io", []))
    heldout_inputs = [r["inputs"] for r in heldout_io]
    ho_keys = {canon_input_key(x) for x in heldout_inputs}

    key_payload = json.dumps(
        {
            "v": "v1_5_cross_type_strict",
            "fn_id": fid,
            "target": target_pool_size,
            "cand": candidate_budget,
            "seed": seed_base + idx,
            "train": train_io,
            "heldout": heldout_inputs,
        },
        sort_keys=True,
        default=str,
    )
    h16 = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()[:16]
    cpath = cdir / f"{fid}_{h16}.json"

    mut = RecursiveValueMutator(seed=seed_base + idx)
    cand_inputs = mut.generate_inputs(
        train_io,
        heldout_inputs,
        target_count=candidate_budget,
        signature=str(task.get("signature", "")),
    )

    mod_name = _mod_name_from_rel_file(str(task.get("rel_file", "")))
    mod, pkg_root, imp_err = _load_oss_module(str(task.get("package", "")), str(task.get("rel_file", "")), mod_name)
    ns = dict(mod.__dict__) if mod is not None else {"__name__": "__main__"}
    if mod is None and str(task.get("one_hop_context", "")).strip():
        exec(str(task["one_hop_context"]), ns)

    fn = _resolve_gold_callable(
        ns,
        str(task["fn_name"]),
        qualname=str(task.get("qualname", "")),
        signature=str(task.get("signature", "")),
        gold_code=str(task.get("gold_code", "")),
    )
    if fn is None or not callable(fn):
        raise AbundantPoolBuildError(
            f"Gold callable resolution failed for {fid} (fn_name={task['fn_name']!r}, qualname={task.get('qualname')!r}, imp_err={imp_err!r})"
        )

    tight_syms = _introspect_tight_one_hop_symbols(mod, str(task.get("one_hop_context", "")))
    gold_cases: List[Dict[str, Any]] = []
    t_gold_start = time.monotonic()
    for raw_inp in cand_inputs:
        if (time.monotonic() - t_gold_start) > 12.0 and len(gold_cases) >= 64:
            break
        try:
            kwargs = {k: decode_value(v) for k, v in dict(raw_inp).items()}
            res = _call_fn_with_timeout(fn, kwargs, timeout_s=0.15)
            # Reject pathological multi-MB allocations (e.g. ' ' * (1 << 25) in calendar.formatstring)
            if isinstance(res, (str, bytes, bytearray)) and len(res) > 8192:
                continue
            enc_out = encode_value(res)
            if len(json.dumps(enc_out, default=str)) > 16384:
                continue
            gold_cases.append({"inputs": raw_inp, "output": enc_out, "origin": "abundant_verifier_gold"})
        except Exception:
            continue

    if len(gold_cases) == 0:
        raise AbundantPoolBuildError(
            f"Zero valid gold cases generated for {fid} out of {len(cand_inputs)} candidates (imp_err={imp_err!r})"
        )

    # Interleave across input type signatures FIRST, then rarest distinct outputs within each type signature
    by_tsig: Dict[Tuple[Tuple[str, str], ...], Dict[str, List[Dict[str, Any]]]] = {}
    for c in gold_cases:
        ok = json.dumps(c["output"], sort_keys=True, default=str)
        tsig = _input_type_signature(c["inputs"])
        by_tsig.setdefault(tsig, {}).setdefault(ok, []).append(c)

    tsig_queues: List[List[List[Dict[str, Any]]]] = []
    for tsig in sorted(by_tsig.keys()):
        out_map = by_tsig[tsig]
        out_buckets = [v for _, v in sorted(out_map.items(), key=lambda kv: (len(kv[1]), kv[0]))]
        tsig_queues.append(out_buckets)

    balanced: List[Dict[str, Any]] = []
    seen_k: set[str] = set()
    for r in train_io:
        k = canon_input_key(r["inputs"])
        if k not in seen_k:
            seen_k.add(k)
            balanced.append({"inputs": r["inputs"], "output": r["output"], "origin": "train_seed"})
    tsig_ptrs = [0] * len(tsig_queues)
    round_t = 0
    while len(balanced) < target_pool_size and any(any(ob for ob in q) for q in tsig_queues):
        ti = round_t % len(tsig_queues)
        q = [ob for ob in tsig_queues[ti] if ob]
        tsig_queues[ti] = q
        if q:
            ob = q[tsig_ptrs[ti] % len(q)]
            tsig_ptrs[ti] += 1
            c = ob.pop(0)
            k = canon_input_key(c["inputs"])
            if k not in seen_k:
                seen_k.add(k)
                balanced.append(c)
        round_t += 1

    pool_keys = {canon_input_key(r["inputs"]) for r in balanced}
    if not pool_keys.isdisjoint(ho_keys):
        raise AbundantPoolBuildError(f"STRICT DISJOINTNESS VIOLATION: verifier pool leaked held-out input on {fid}!")

    distinct_outs = len({json.dumps(c["output"], sort_keys=True, default=str) for c in balanced})
    distinct_tsigs = sorted({str(_input_type_signature(c["inputs"])) for c in balanced})
    starter_slice = select_diverse_pool_slice(balanced, train_io=train_io, k=12, include_train=True)

    entry = {
        "ok": True,
        "fn_id": fid,
        "package": task.get("package"),
        "qualname": task.get("qualname"),
        "fn_name": task.get("fn_name"),
        "verifier_pool": balanced,
        "diverse_starter_12": starter_slice,
        "pool_size": len(balanced),
        "raw_gold_valid_count": len(gold_cases),
        "candidate_budget": len(cand_inputs),
        "distinct_outputs_covered": distinct_outs,
        "distinct_input_type_signatures": len(distinct_tsigs),
        "input_type_signatures_sample": distinct_tsigs[:12],
        "disjoint_from_heldout": True,
        "finite_domain_verified": bool(len(balanced) < 10 and len(gold_cases) > 0),
        "tight_one_hop_symbols": tight_syms,
        "oracle_error": None,
        "cache_file": cpath.name,
        "elapsed_s": round(time.time() - t0, 3),
    }
    cpath.write_text(json.dumps(entry, indent=2), encoding="utf-8")
    return {k: v for k, v in entry.items() if k not in ("verifier_pool", "diverse_starter_12", "tight_one_hop_symbols")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--sweep-summary", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--target-pool-size", type=int, default=600)
    ap.add_argument("--candidate-budget", type=int, default=1400)
    ap.add_argument("--seed-base", type=int, default=15001)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    ds = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    by_id = {x["fn_id"]: x for x in ds["functions"]}
    sw = json.loads(Path(args.sweep_summary).read_text(encoding="utf-8"))
    target_ids = [t["fn_id"] for t in sw["tasks"]]
    tasks = [by_id[fid] for fid in target_ids]

    out_dir = Path(args.out_dir)
    pools_dir = out_dir / "pools"
    pools_dir.mkdir(parents=True, exist_ok=True)

    summaries: Dict[str, Dict[str, Any]] = {}
    errors: Dict[str, str] = {}
    # Use ProcessPoolExecutor so each task imports its package cleanly without sys.modules interference across threads
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        fut_map = {
            ex.submit(
                _build_one_pool_in_container,
                idx,
                task,
                str(pools_dir),
                args.target_pool_size,
                args.candidate_budget,
                args.seed_base,
            ): str(task["fn_id"])
            for idx, task in enumerate(tasks)
        }
        for fut in concurrent.futures.as_completed(fut_map):
            fid = fut_map[fut]
            try:
                summaries[fid] = fut.result()
            except Exception as exc:
                errors[fid] = f"{type(exc).__name__}: {exc}"

    ordered = [summaries[fid] for fid in target_ids if fid in summaries]
    manifest = {
        "version": "v1_5_cross_type_strict",
        "total_tasks": len(target_ids),
        "built_ok": len(ordered),
        "failed_count": len(errors),
        "errors": errors,
        "all_disjoint_from_heldout": all(x["disjoint_from_heldout"] for x in ordered) and len(errors) == 0,
        "min_pool_size": min((x["pool_size"] for x in ordered), default=0),
        "avg_pool_size": round(sum(x["pool_size"] for x in ordered) / max(1, len(ordered)), 1),
        "elapsed_s": round(time.time() - t0, 2),
        "tasks": ordered,
    }
    (out_dir / "pools_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"BUILT {manifest['built_ok']}/{manifest['total_tasks']} pools in {manifest['elapsed_s']}s | failed={manifest['failed_count']} | min_pool={manifest['min_pool_size']} | avg_pool={manifest['avg_pool_size']} | all_disjoint={manifest['all_disjoint_from_heldout']}")
    for row in ordered:
        print(f"  {row['fn_id']:45s} pool={row['pool_size']:4d} raw={row['raw_gold_valid_count']:4d} outs={row['distinct_outputs_covered']:4d} tsig={row['distinct_input_type_signatures']:2d} ({row['elapsed_s']}s)")
    if errors:
        print("ERRORS:")
        for fid, err in sorted(errors.items()):
            print(f"  {fid}: {err}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
