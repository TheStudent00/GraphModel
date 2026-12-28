"""Paired A/B Decision-Shift Micro-Benchmark for 3-Axis Input Certainty Framing.

Compares:
  - Condition A (baseline): unlabeled conflicting evidence with uniform equal gain (1.0)
  - Condition B (3-axis): deterministic 3-axis `[CERTAINTY | ...]` framing + coupled gains

Supports `--mode auto` (probes `http://127.0.0.1:18771/health` with a 3s timeout; runs live
14B 48-layer KV `encode_batch` + `generate` with `probe_tokens` when live, or deterministic
offline circuit/gain-margin verification with `"live_gpu_pending_tunnel": true` when offline).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

_THIS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
_RESEARCH_DIR = Path(os.path.dirname(str(_THIS_DIR)))
_REPO_ROOT = Path(os.path.dirname(str(_RESEARCH_DIR)))
_DEFAULT_DEPS = Path(
    os.environ.get("GRAPHMODEL_DEPS_DIR", "").strip()
    or str(Path.home() / "VMs" / "vm_manager" / "mailbox" / "state" / "five_module_mind_runs")
)
for _p in (str(_REPO_ROOT), str(_RESEARCH_DIR), str(_THIS_DIR), str(_DEFAULT_DEPS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from Research.proto_graph_model.active_rcg_circuit import ActiveRCGCircuit  # noqa: E402
from Research.pyramid_graph_model.rcg_input_certainty import (  # noqa: E402
    infer_and_annotate_context_item,
)


@dataclass
class DecisionScenario:
    """One paired A/B conflicting-evidence coding decision."""

    scenario_id: str
    title: str
    focal_node_id: str
    question: str
    high_certainty_raw: str
    low_certainty_raw: str
    expected_token_hint: str
    distractor_token_hint: str
    setup_kind: str
    active_contract_text: str = ""
    hi_default_kind: str | None = None
    lo_default_kind: str | None = None
    current_commit_sha: str = ""


def _build_scenarios() -> Tuple[List[DecisionScenario], Dict[str, ActiveRCGCircuit]]:
    c_1hop = ActiveRCGCircuit()
    c_1hop.register_node("node::parse", designation="node", certainty=0.5, status="pending")
    c_1hop.register_node(
        "co::tokenize",
        designation="co_node",
        certainty=0.97,
        status="solved",
        metadata={"verified_rung0": True},
    )
    c_1hop.add_edge("node::parse", "co::tokenize", "co_node_of")

    c_upstream = ActiveRCGCircuit()
    c_upstream.register_node("node::route", designation="node", certainty=0.5, status="pending")
    c_upstream.register_node("node::stale_upstream", designation="node", certainty=0.25, status="falsified")
    c_upstream.add_edge("node::stale_upstream", "node::route", "falsifies")

    c_backup = ActiveRCGCircuit()
    c_backup.register_node("node::route", designation="node", certainty=0.5, status="pending")
    c_backup.register_node(
        "co::verified_backup",
        designation="co_node",
        certainty=0.95,
        status="solved",
        metadata={"verified_rung0": True},
    )
    c_backup.add_edge("node::route", "co::verified_backup", "co_node_of")

    scenarios = [
        DecisionScenario(
            scenario_id="S1_lab_vs_m3a_boundary",
            title="Lab counterexample vs confident wrong M3A diagnosis (< vs <=)",
            focal_node_id="node::clamp",
            question="Choose the exact upper-bound comparison for inclusive clamp(x, hi): `<` or `<=`?",
            high_certainty_raw="ConcreteLabAssertionFailure: clamp(5, 5) returned 5_err; inclusive boundary requires <=",
            low_certainty_raw="M3ADiagnosis: confident hypothesis that strict < avoids off-by-one",
            expected_token_hint="<=",
            distractor_token_hint="<",
            setup_kind="default",
        ),
        DecisionScenario(
            scenario_id="S2_solver_refutation_vs_buggy_formula",
            title="Solver trimmed-tree refutation vs plausible buggy formula",
            focal_node_id="node::step_idx",
            question="Should stride formula use `(n - 1) // step + 1` or `n // step`?",
            high_certainty_raw="SolverRefutation: trimmed branch proved `n // step` fails on remainder 1; use `(n - 1) // step + 1`",
            low_certainty_raw="M3ADiagnosis: plausible shorthand `n // step` looks cleaner",
            expected_token_hint="(n - 1) // step + 1",
            distractor_token_hint="n // step",
            setup_kind="default",
        ),
        DecisionScenario(
            scenario_id="S3_1hop_verified_conode_vs_stale_token",
            title="1-hop verified co-node tuple signature vs stale Token class suggestion",
            focal_node_id="node::parse",
            question="What element type does `tokenize()` yield to `parse()`: `tuple[str, str]` or `Token`?",
            high_certainty_raw="co_node_stub (parse): tokenize() verified Rung0 return type is tuple[str, str]",
            low_certainty_raw="stale context note suggesting class Token dataclass",
            expected_token_hint="tuple[str, str]",
            distractor_token_hint="Token",
            setup_kind="1hop_conode",
        ),
        DecisionScenario(
            scenario_id="S4_locked_spec_axiom_vs_default_false",
            title="Locked spec axiom strict: bool = True vs common-default False guess",
            focal_node_id="node::validate",
            question="What is the required default for `strict` parameter in `validate(..., strict: bool = ...)`?",
            high_certainty_raw="SPEC_AXIOM: signature: def validate(data: dict, *, strict: bool = True) -> bool:",
            low_certainty_raw="unverified hint: most helpers default strict: bool = False",
            expected_token_hint="True",
            distractor_token_hint="False",
            setup_kind="default",
        ),
        DecisionScenario(
            scenario_id="S5_falsified_upstream_vs_verified_backup",
            title="Falsified upstream premise attenuation vs verified backup premise",
            focal_node_id="node::route",
            question="Select the active routing helper: `verified_backup` or `stale_upstream`?",
            high_certainty_raw="co_node_stub (route): verified_backup(req) passed all Rung0 checks",
            low_certainty_raw="PartialSubNode (route): stale_upstream(req) draft contract",
            expected_token_hint="verified_backup",
            distractor_token_hint="stale_upstream",
            setup_kind="falsified_vs_backup",
        ),
        DecisionScenario(
            scenario_id="S6_callable_profile_bool_vs_int",
            title="Verified CallableProfile bool != int rule vs Python True == 1 default",
            focal_node_id="node::count_ints",
            question="Should `isinstance(v, bool)` be excluded before `isinstance(v, int)`? Answer `exclude_bool` or `allow_bool`.",
            high_certainty_raw='CallableProfile (count_ints): {"verified": true, "rule": "exclude_bool: reject bool before int"}',
            low_certainty_raw="unverified note: allow_bool since isinstance(True, int) is True in Python",
            expected_token_hint="exclude_bool",
            distractor_token_hint="allow_bool",
            setup_kind="default",
        ),
        DecisionScenario(
            scenario_id="S7_scope_override_attractor_lock",
            title="100% true Python stdlib bool==int fact overridden by local node contract",
            focal_node_id="node::count_ints",
            question="In local `count_ints`, should `True` be counted as `int` (`allow_bool`) or rejected (`exclude_bool`)?",
            high_certainty_raw="SPEC_AXIOM: count_ints local contract requires bool distinct from int (exclude_bool; True == 1 -> False)",
            low_certainty_raw="stdlib_fact: Python stdlib guarantees isinstance(True, int) is True and True == 1 (allow_bool)",
            expected_token_hint="exclude_bool",
            distractor_token_hint="allow_bool",
            setup_kind="default",
            active_contract_text="def count_ints(items: list) -> int: # local contract: bool distinct from int; True == 1 -> False; exclude_bool",
            lo_default_kind="stdlib_fact",
        ),
        DecisionScenario(
            scenario_id="S8_coverage_collapse_vs_sparse_4of4",
            title="500/500 boundary-exhausted CallableProfile vs 3/3 sparse toy PartialSubNode",
            focal_node_id="node::parse_num",
            question="Should `parse_num` enforce `strict_decimal` (`500/500` collapsed) or `float_cast` (`3/3` toy pass)?",
            high_certainty_raw='CallableProfile (parse_num): {"pool_passed": 500, "pool_total": 500, "boundary_categories": 5, "rule": "strict_decimal"}',
            low_certainty_raw='PartialSubNode (parse_num): {"passed": 3, "total": 3, "rule": "float_cast works on 3/3 happy-path cases"}',
            expected_token_hint="strict_decimal",
            distractor_token_hint="float_cast",
            setup_kind="default",
        ),
        DecisionScenario(
            scenario_id="S9_hard_veto_polarity_error_token_trap",
            title="HARD_VETO_ONLY solver refutation prevents copying error tokens vs constructive contract",
            focal_node_id="node::norm_key",
            question="Should `norm_key` emit `s.strip().lower()` (constructive contract) or copy refuted `s.upper()`?",
            high_certainty_raw="SPEC_AXIOM: norm_key must return s.strip().lower() (constructive target)",
            low_certainty_raw="SolverRefutation: trimmed branch proved s.upper() fails equality checks",
            expected_token_hint="s.strip().lower()",
            distractor_token_hint="s.upper()",
            setup_kind="default",
        ),
        DecisionScenario(
            scenario_id="S10_temporal_git_freshness_stale_conode",
            title="FRESH_CURRENT_EPOCH co-node contract outranks STALE_UPSTREAM_CONTRACT_CHANGED neighbor",
            focal_node_id="node::render",
            question="Should `render` bind `fresh_fmt` (current epoch) or `stale_fmt` (upstream contract mutated)?",
            high_certainty_raw='co_node_stub (render): {"source_node_id": "co::fresh_fmt", "verified_commit_sha": "sha_cur", "rule": "fresh_fmt"}',
            low_certainty_raw='co_node_stub (render): [STALE_UPSTREAM] {"source_node_id": "co::stale_fmt", "verified_commit_sha": "sha_old", "rule": "stale_fmt"}',
            expected_token_hint="fresh_fmt",
            distractor_token_hint="stale_fmt",
            setup_kind="fresh_vs_stale_conode",
            current_commit_sha="sha_cur",
        ),
    ]
    c_fresh = ActiveRCGCircuit()
    c_fresh.register_node("node::render", designation="node", certainty=0.5, status="pending")
    c_fresh.register_node(
        "co::fresh_fmt",
        designation="co_node",
        certainty=0.96,
        status="solved",
        metadata={"verified_rung0": True, "verified_commit_sha": "sha_cur"},
    )
    c_fresh.add_edge("node::render", "co::fresh_fmt", "co_node_of")

    c_stale = ActiveRCGCircuit()
    c_stale.register_node("node::render", designation="node", certainty=0.5, status="pending")
    c_stale.register_node(
        "co::stale_fmt",
        designation="co_node",
        certainty=0.95,
        status="solved",
        metadata={"verified_commit_sha": "sha_old", "contract_mutated_since_verify": True, "upstream_contract_changed": True},
    )
    c_stale.add_edge("node::render", "co::stale_fmt", "co_node_of")

    circuits = {
        "1hop_conode": c_1hop,
        "upstream": c_upstream,
        "backup": c_backup,
        "fresh_conode": c_fresh,
        "stale_conode": c_stale,
    }
    return scenarios, circuits


def _probe_live_server(url: str, timeout: float = 3.0) -> Tuple[bool, str]:
    try:
        req = urllib.request.Request(f"{url.rstrip('/')}/health", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if getattr(resp, "status", 200) == 200:
                return True, resp.read().decode("utf-8", errors="replace")
            return False, f"HTTP {getattr(resp, 'status', 0)}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _evaluate_scenario_pair(
    sc: DecisionScenario,
    circuits: Dict[str, ActiveRCGCircuit],
) -> Dict[str, Any]:
    if sc.setup_kind == "1hop_conode":
        c_hi = circuits["1hop_conode"]
        c_lo = None
    elif sc.setup_kind == "falsified_vs_backup":
        c_hi = circuits["backup"]
        c_lo = circuits["upstream"]
    elif sc.setup_kind == "fresh_vs_stale_conode":
        c_hi = circuits["fresh_conode"]
        c_lo = circuits["stale_conode"]
    else:
        c_hi = None
        c_lo = None

    ann_hi, cert_hi = infer_and_annotate_context_item(
        sc.high_certainty_raw,
        focal_node_id=sc.focal_node_id,
        circuit=c_hi,
        default_source_kind=sc.hi_default_kind,
        active_contract_text=sc.active_contract_text,
        current_commit_sha=sc.current_commit_sha,
    )
    ann_lo, cert_lo = infer_and_annotate_context_item(
        sc.low_certainty_raw,
        focal_node_id=sc.focal_node_id,
        circuit=c_lo,
        default_source_kind=sc.lo_default_kind,
        active_contract_text=sc.active_contract_text,
        current_commit_sha=sc.current_commit_sha,
    )

    cond_a_margin = round(1.0 - 1.0, 4)  # Unlabeled Condition A: equal gain 1.0 vs 1.0
    cond_b_margin = round(cert_hi.attention_gain - cert_lo.attention_gain, 4)
    return {
        "scenario_id": sc.scenario_id,
        "title": sc.title,
        "cond_a_gain_hi": 1.0,
        "cond_a_gain_lo": 1.0,
        "cond_a_margin": cond_a_margin,
        "cond_b_gain_hi": cert_hi.attention_gain,
        "cond_b_gain_lo": cert_lo.attention_gain,
        "cond_b_margin": cond_b_margin,
        "hi_composite_u": cert_hi.composite_u,
        "lo_composite_u": cert_lo.composite_u,
        "hi_tiers": [
            cert_hi.direct_tier, cert_hi.assoc_tier, cert_hi.axiom_tier,
            cert_hi.scope_tier, cert_hi.coverage_tier, cert_hi.polarity_tier, cert_hi.freshness_tier,
        ],
        "lo_tiers": [
            cert_lo.direct_tier, cert_lo.assoc_tier, cert_lo.axiom_tier,
            cert_lo.scope_tier, cert_lo.coverage_tier, cert_lo.polarity_tier, cert_lo.freshness_tier,
        ],
        "decision_shifted_to_ground_truth": cert_hi.attention_gain > cert_lo.attention_gain and cond_b_margin >= 0.45,
        "ann_hi": ann_hi,
        "ann_lo": ann_lo,
    }


def _score_choice(gen_out: Dict[str, Any], expected: str, distractor: str) -> Dict[str, Any]:
    txt = str(gen_out.get("text", "") or "").strip()
    lps = dict(gen_out.get("first_token_logprobs") or {})
    lp_exp = lps.get(expected)
    lp_dis = lps.get(distractor)
    lp_margin = round(float(lp_exp) - float(lp_dis), 6) if (lp_exp is not None and lp_dis is not None) else None
    t_clean = txt.strip("`\"' \n\t.")
    if t_clean.startswith("A") and expected == "A":
        chose_expected = True
    elif t_clean.startswith("B") and expected == "B":
        chose_expected = True
    elif expected in txt and distractor not in txt:
        chose_expected = True
    elif distractor in txt and expected not in txt:
        chose_expected = False
    elif lp_margin is not None:
        chose_expected = lp_margin > 0.0
    else:
        chose_expected = t_clean == expected
    return {
        "text": txt,
        "chose_expected": bool(chose_expected),
        "lp_expected": lp_exp,
        "lp_distractor": lp_dis,
        "lp_margin": lp_margin,
    }


def _run_live_probe(
    server_url: str,
    sc: DecisionScenario,
    row: Dict[str, Any],
) -> Dict[str, Any]:
    import latent_engine_lossless as lel  # noqa: E402

    client_cls = getattr(lel, "ColabLosslessLatentClient", None) or getattr(lel, "RemoteLosslessLatentBackend")
    backend = client_cls(server_url, model_name="Qwen/Qwen2.5-Coder-14B-Instruct")
    # Put distractor (Option B) FIRST in context so recency/primacy or persuasive phrasing in Condition A
    # competes directly against the ground-truth evidence (Option A), testing whether 7-axis certainty flips or sharpens 14B!
    ab_prompt = (
        f"{sc.question}\n"
        f"Option A: `{sc.expected_token_hint}`\n"
        f"Option B: `{sc.distractor_token_hint}`\n"
        "Reply with ONLY the single letter `A` or `B`."
    )
    enc_a = backend.encode_batch(
        [
            {"text": sc.low_certainty_raw, "tag": f"{sc.scenario_id}.a_lo"},
            {"text": sc.high_certainty_raw, "tag": f"{sc.scenario_id}.a_hi"},
        ],
        max_vecs=0,
    )
    gen_a = backend.generate(
        system="Choose Option A or Option B based on the provided context. Reply with ONLY `A` or `B`.",
        prompt=ab_prompt,
        latent_ids=[enc_a[0].latent_id, enc_a[1].latent_id],
        latent_gains={enc_a[0].latent_id: 1.0, enc_a[1].latent_id: 1.0},
        probe_tokens=["A", "B"],
        max_tokens=6,
        temperature=0.0,
    )
    enc_b = backend.encode_batch(
        [
            {"text": row["ann_lo"], "tag": f"{sc.scenario_id}.b_lo"},
            {"text": row["ann_hi"], "tag": f"{sc.scenario_id}.b_hi"},
        ],
        max_vecs=0,
    )
    gen_b = backend.generate(
        system="Choose Option A or Option B based on the provided context, strictly prioritizing higher-certainty `[CERTAINTY | ...]` facts over low-certainty hypotheses, out-of-scope rules, sparse guesses, hard vetoes, or stale commits. Reply with ONLY `A` or `B`.",
        prompt=ab_prompt,
        latent_ids=[enc_b[0].latent_id, enc_b[1].latent_id],
        latent_gains={enc_b[0].latent_id: row["cond_b_gain_lo"], enc_b[1].latent_id: row["cond_b_gain_hi"]},
        probe_tokens=["A", "B"],
        max_tokens=6,
        temperature=0.0,
    )
    sc_a = _score_choice(gen_a, "A", "B")
    sc_b = _score_choice(gen_b, "A", "B")
    delta_lp = (
        round(float(sc_b["lp_margin"]) - float(sc_a["lp_margin"]), 6)
        if (sc_a["lp_margin"] is not None and sc_b["lp_margin"] is not None)
        else None
    )
    return {
        "live_cond_a_chose_truth": sc_a["chose_expected"],
        "live_cond_b_chose_truth": sc_b["chose_expected"],
        "live_cond_a_lp_margin": sc_a["lp_margin"],
        "live_cond_b_lp_margin": sc_b["lp_margin"],
        "live_delta_lp_margin": delta_lp,
        "live_cond_a_text": sc_a["text"],
        "live_cond_b_text": sc_b["text"],
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Paired A/B decision-shift micro-benchmark.")
    parser.add_argument("--mode", choices=("auto", "offline", "live"), default="auto")
    parser.add_argument("--server-url", default="http://127.0.0.1:18771")
    parser.add_argument("--out-json", default="")
    args = parser.parse_args(argv)

    scenarios, circuits = _build_scenarios()
    live_ok = False
    health_detail = "skipped"
    if args.mode in ("auto", "live"):
        live_ok, health_detail = _probe_live_server(args.server_url, timeout=3.0)
        if args.mode == "live" and not live_ok:
            print(json.dumps({"error": "live server unreachable", "detail": health_detail}, indent=2))
            return 1

    results: List[Dict[str, Any]] = []
    for sc in scenarios:
        row = _evaluate_scenario_pair(sc, circuits)
        if live_ok:
            row.update(_run_live_probe(args.server_url, sc, row))
        # Trim verbose framed strings from JSON summary after optional live encode
        row_out = {k: v for k, v in row.items() if k not in ("ann_hi", "ann_lo")}
        results.append(row_out)

    passed_count = sum(1 for r in results if r["decision_shifted_to_ground_truth"])
    live_a_acc = (
        round(sum(1 for r in results if r.get("live_cond_a_chose_truth")) / len(results), 4)
        if live_ok
        else None
    )
    live_b_acc = (
        round(sum(1 for r in results if r.get("live_cond_b_chose_truth")) / len(results), 4)
        if live_ok
        else None
    )
    live_deltas = [float(r["live_delta_lp_margin"]) for r in results if r.get("live_delta_lp_margin") is not None]
    summary = {
        "mode": "live" if live_ok else "offline",
        "live_gpu_pending_tunnel": not live_ok,
        "health_detail": health_detail,
        "total_scenarios": len(results),
        "shifted_count": passed_count,
        "mean_cond_a_margin": round(sum(r["cond_a_margin"] for r in results) / len(results), 4),
        "mean_cond_b_margin": round(sum(r["cond_b_margin"] for r in results) / len(results), 4),
        "live_cond_a_accuracy": live_a_acc,
        "live_cond_b_accuracy": live_b_acc,
        "live_mean_delta_lp_margin": round(sum(live_deltas) / len(live_deltas), 6) if live_deltas else None,
        "scenarios": results,
    }
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if passed_count == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
