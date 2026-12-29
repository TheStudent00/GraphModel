"""Colab tower-submit verification suite for `leaf_solver_witness_bridge` (4 tests)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List

THIS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
RESEARCH_DIR = Path(os.path.dirname(str(THIS_DIR)))
REPO_ROOT = Path(os.path.dirname(str(RESEARCH_DIR)))
DEPS_DIR = Path(
    os.environ.get(
        "GRAPHMODEL_DEPS_DIR",
        str(Path.home() / "VMs" / "vm_manager" / "mailbox" / "state" / "five_module_mind_runs"),
    )
)
for _p in (str(REPO_ROOT), str(RESEARCH_DIR), str(DEPS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from Research.ported_solvers.shared_board.cyclic_coordinator import DEFAULT_SOLVER_ORDER
from Research.proto_graph_model.m4_lab_toolset import extract_worked_examples_from_tests
from Research.pyramid_graph_model.leaf_solver_witness_bridge import (
    LeafWitness,
    build_handle_comparison_hole_spec,
    decode_exception_sentinel,
    encode_exception_sentinel,
    extract_branch_hole_for_solver,
    format_structured_witness_report,
    parse_structured_witness_report,
    probe_callable_against_witnesses,
    solve_leaf_or_branch_with_mechanical_board,
)


def test_01_structured_witness_roundtrip_and_m4_extraction() -> None:
    print("[TOWER_STEP 1/4] Structured witness roundtrip & M4 extraction")
    spec = build_handle_comparison_hole_spec()
    sent = encode_exception_sentinel("QueryEvalError", "incompatible_types")
    assert sent == "__RCG_RAISE__:QueryEvalError:incompatible_types"
    assert decode_exception_sentinel(sent) == ("QueryEvalError", "incompatible_types")
    assert decode_exception_sentinel("normal") is None

    def _buggy_handle_comparison(left: Any, operator: Any, right: Any) -> Any:
        if operator == "==":
            return left == right  # Bug: conflates True == 1
        if operator == "<":
            return left < right
        raise ValueError("unexpected")

    probed = probe_callable_against_witnesses(_buggy_handle_comparison, spec.seed_witnesses[:15])
    assert any(w.args == (True, "==", 1) and w.observed is True and w.passed is False for w in probed)
    assert any(w.expected_exc == "QueryEvalError" and w.args == (True, "<", 2) and w.passed is False for w in probed)

    report = format_structured_witness_report("handle_comparison", spec.seed_witnesses)
    roundtripped = parse_structured_witness_report(report)
    assert len(roundtripped) == len(spec.seed_witnesses)

    bool_eq = [
        w
        for w in roundtripped
        if type(w.args[0]) is bool and w.args[0] is True and w.args[1] == "==" and type(w.args[2]) is bool and w.args[2] is True
    ][0]
    int_eq = [
        w
        for w in roundtripped
        if type(w.args[0]) is int and w.args[0] == 1 and w.args[1] == "==" and type(w.args[2]) is int and w.args[2] == 1
    ][0]
    bool_int_mismatch = [
        w
        for w in roundtripped
        if type(w.args[0]) is bool and w.args[0] is True and w.args[1] == "==" and type(w.args[2]) is int and w.args[2] == 1
    ][0]
    assert type(bool_eq.args[0]) is bool and type(bool_eq.args[2]) is bool and bool_eq.expected is True
    assert type(int_eq.args[0]) is int and type(int_eq.args[2]) is int and int_eq.expected is True
    assert type(bool_int_mismatch.args[0]) is bool and type(bool_int_mismatch.args[2]) is int
    assert bool_int_mismatch.expected is False

    extracted = extract_worked_examples_from_tests(
        report,
        ["handle_comparison"],
        raw_report=report,
    )
    exs = extracted.get("handle_comparison", [])
    assert len(exs) >= 8, f"Expected >= 8 extracted worked examples, got {len(exs)}"
    print(f"  -> extracted_worked_examples={len(exs)}, bool/int strict roundtrip OK")
    print("[TOWER_PROGRESS 1/4 tests]")


def test_02_live_5_solver_handle_comparison_zero_llm() -> None:
    print("[TOWER_STEP 2/4] Live 5-solver handle_comparison synthesis (m3_calls == 0)")
    spec = build_handle_comparison_hole_spec()
    assert len(spec.abundant_pool) >= 130
    res = solve_leaf_or_branch_with_mechanical_board(
        spec,
        solver_order=DEFAULT_SOLVER_ORDER,
        max_cegis_rounds=4,
        timeout_s=35.0,
    )
    assert res.solved is True, f"Unsolved: pool={res.pool_passed}/{res.pool_total}"
    assert res.m3_calls == 0
    assert res.pool_passed == res.pool_total >= 130
    assert res.nested_call_count == 0
    assert res.certainty.direct_u == 1.0
    assert res.certainty.direct_tier == "PROVEN_OBSERVATION"
    assert res.certainty.axiom_u == 1.0
    assert res.certainty.axiom_tier == "PROVABLE_SOLVER_SOLUTION"
    assert res.certainty.coverage_tier in ("EXHAUSTIVE_PROVEN", "VERSION_SPACE_COLLAPSED")
    assert res.certainty.attention_gain >= 2.45

    ns: Dict[str, Any] = {}
    exec(compile(res.normalized_atomic_code, "<live_handle_cmp>", "exec"), ns)
    fn = ns["handle_comparison"]
    qeval = ns["QueryEvalError"]
    assert fn(True, "==", 1) is False
    assert fn(True, "IN", [1, 2]) is False
    assert fn("ops", "IN", ["admin", "ops"]) is True
    raised = False
    try:
        fn(True, ">", 0)
    except qeval:
        raised = True
    assert raised, "Expected QueryEvalError for (True, '>', 0)"
    print(
        f"  -> PROOF1 winning_solver={res.winning_solver} pool={res.pool_passed}/{res.pool_total} "
        f"handoffs={res.handoff_events_count} nested={res.nested_call_count} "
        f"m3_calls={res.m3_calls} elapsed_s={res.elapsed_s}"
    )
    print("[TOWER_PROGRESS 2/4 tests]")


def test_03_live_5_solver_tokenize_operator_prefix_subhole() -> None:
    print("[TOWER_STEP 3/4] Live 5-solver tokenize_query::operator_prefix sub-hole")
    spec = extract_branch_hole_for_solver("tokenize_query", hole_kind="operator_prefix")
    assert len(spec.abundant_pool) >= 100
    res = solve_leaf_or_branch_with_mechanical_board(
        spec,
        solver_order=DEFAULT_SOLVER_ORDER,
        max_cegis_rounds=4,
        timeout_s=35.0,
    )
    assert res.solved is True, f"Unsolved: pool={res.pool_passed}/{res.pool_total}"
    assert res.m3_calls == 0
    assert res.pool_passed == res.pool_total >= 100
    assert res.nested_call_count == 0
    assert res.handoff_events_count >= 2

    ns: Dict[str, Any] = {}
    exec(compile(res.normalized_atomic_code, "<live_op_prefix>", "exec"), ns)
    fn = ns["classify_operator_prefix"]
    qsyn = ns["QuerySyntaxError"]
    assert fn("=", "=") == (2, "==")
    assert fn("!", "=") == (2, "!=")
    assert fn("<", "=") == (2, "<=")
    assert fn(">", "=") == (2, ">=")
    assert fn("<", "5") == (1, "<")
    assert fn(">", "") == (1, ">")
    for bad in (("=", " "), ("!", "x"), ("@", "a")):
        got_err = False
        try:
            fn(*bad)
        except qsyn:
            got_err = True
        assert got_err, f"Expected QuerySyntaxError for {bad!r}"
    print(
        f"  -> PROOF2 winning_solver={res.winning_solver} pool={res.pool_passed}/{res.pool_total} "
        f"handoffs={res.handoff_events_count} nested={res.nested_call_count} "
        f"m3_calls={res.m3_calls} elapsed_s={res.elapsed_s}"
    )
    print("[TOWER_PROGRESS 3/4 tests]")


def test_04_splice_proven_subhole_into_tokenizer_loop() -> None:
    print("[TOWER_STEP 4/4] Splice solver-proven operator classifier into tokenizer loop")
    spec = extract_branch_hole_for_solver("tokenize_query", hole_kind="operator_prefix")
    res = solve_leaf_or_branch_with_mechanical_board(
        spec,
        solver_order=DEFAULT_SOLVER_ORDER,
        max_cegis_rounds=4,
        timeout_s=35.0,
    )
    assert res.solved is True

    ns: Dict[str, Any] = {}
    exec(compile(res.normalized_atomic_code, "<splice_op_prefix>", "exec"), ns)
    classify_op = ns["classify_operator_prefix"]
    qsyn = ns["QuerySyntaxError"]

    def tokenize_with_proven_subhole(text: str) -> List[tuple]:
        tokens: List[tuple] = []
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            if ch.isspace():
                i += 1
                continue
            if ch in ("(", ")"):
                tokens.append(("PAREN", ch))
                i += 1
                continue
            if ch in ('"', "'"):
                quote = ch
                j = i + 1
                while j < n and text[j] != quote:
                    j += 1
                if j >= n:
                    raise qsyn("unterminated_string")
                tokens.append(("STR", text[i + 1 : j]))
                i = j + 1
                continue
            if ch.isdigit() or (ch == "-" and i + 1 < n and text[i + 1].isdigit()):
                j = i + 1
                while j < n and (text[j].isdigit() or text[j] == "."):
                    j += 1
                raw_num = text[i:j]
                tokens.append(("NUM", float(raw_num) if "." in raw_num else int(raw_num)))
                i = j
                continue
            if ch.isalpha() or ch == "_":
                j = i + 1
                while j < n and (text[j].isalnum() or text[j] in ("_", ".")):
                    j += 1
                ident = text[i:j]
                if ident in ("AND", "OR", "NOT", "IN"):
                    tokens.append(("KW", ident))
                elif ident == "true":
                    tokens.append(("BOOL", True))
                elif ident == "false":
                    tokens.append(("BOOL", False))
                else:
                    tokens.append(("IDENT", ident))
                i = j
                continue
            ch1 = text[i + 1] if i + 1 < n else ""
            step, op_tok = classify_op(ch, ch1)
            tokens.append(("OP", op_tok))
            i += step
        return tokens

    sample = 'user.age >= -5 AND active == true AND score < 80 AND tier != "free"'
    toks = tokenize_with_proven_subhole(sample)
    assert ("OP", ">=") in toks
    assert ("NUM", -5) in toks
    assert ("OP", "==") in toks
    assert ("BOOL", True) in toks
    assert ("OP", "<") in toks
    assert ("OP", "!=") in toks
    assert ("STR", "free") in toks

    for bad_q in ("score = 5", "price == $10"):
        got_err = False
        try:
            tokenize_with_proven_subhole(bad_q)
        except qsyn:
            got_err = True
        assert got_err, f"Expected QuerySyntaxError for {bad_q!r}"

    print("  -> spliced tokenizer loop passed positive + negative syntax checks")
    print("[TOWER_PROGRESS 4/4 tests]")


def main() -> int:
    test_01_structured_witness_roundtrip_and_m4_extraction()
    test_02_live_5_solver_handle_comparison_zero_llm()
    test_03_live_5_solver_tokenize_operator_prefix_subhole()
    test_04_splice_proven_subhole_into_tokenizer_loop()
    print("ALL 4 TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
