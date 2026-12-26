"""Comprehensive Cloud Tower verification suite for Research.ported_solvers.hoogle_plus_py.

Verifies BOTH:
  1. Literal upstream Hoogle+ / TYGAR algorithms (UtilsSpec, AbstractType unification & cover meet closure,
     PNEncoder Z3 incremental & nonincremental solving, TYGAR0/TYGARQ abstraction refinement on spurious
     polymorphic paths, pair_match, higher-order mustFirers, FilterTest crash & duplicate witness filtering), AND
  2. Python target-side API synthesis via python_adapter audited by PseudoCoup_v4 PythonCoverageRecorder.
"""

from __future__ import annotations

import base64
import inspect
import math
import unittest
import urllib.parse
from typing import Any, List, Tuple

from Research.ported_solvers.hoogle_plus_py.database.util import TYCLASS_ARG_BASE, TYCLASS_INSTANCE_PREFIX, TYCLASS_PREFIX
from Research.ported_solvers.hoogle_plus_py.hoogle_plus.filter_test import (
    check_duplicates,
    check_solution_not_crash,
    validate_solution,
)
from Research.ported_solvers.hoogle_plus_py.hoogle_plus.refinement import update_cover
from Research.ported_solvers.hoogle_plus_py.hoogle_plus.synthesize import synthesize_collect
from Research.ported_solvers.hoogle_plus_py.hoogle_plus.utils import (
    mk_function_sig_str,
    mk_lambda_str,
    remove_typeclasses,
)
from Research.ported_solvers.hoogle_plus_py.petrinet.abstract_type import (
    all_types_of,
    apply_semantic,
    current_abst,
    is_subtype_of,
    to_abstract_type,
)
from Research.ported_solvers.hoogle_plus_py.python_adapter import (
    PythonCoverageRecorder,
    PythonSynthesisProblem,
    dt,
    expand_callable_overloads,
    fn_type,
    python_annotation_to_rtypes,
    python_value_to_rtype,
    quantify_free_vars,
    register_python_callable,
    solve_python_task,
    synthesize_python_api,
    tv,
)
from Research.ported_solvers.hoogle_plus_py.synquid.logic import FTRUE
from Research.ported_solvers.hoogle_plus_py.synquid.pretty import pretty_program
from Research.ported_solvers.hoogle_plus_py.synquid.program import add_argument, add_poly_variable, add_type_var, add_variable
from Research.ported_solvers.hoogle_plus_py.types.abstract import ADatatypeT, AScalar, ATypeVarT
from Research.ported_solvers.hoogle_plus_py.types.environment import empty_env
from Research.ported_solvers.hoogle_plus_py.types.experiments import CoalesceStrategy, RefineStrategy, SearchParams
from Research.ported_solvers.hoogle_plus_py.types.filtering import FunctionCrashKind, empty_filter_state
from Research.ported_solvers.hoogle_plus_py.types.program import Goal, PApp, PHole, PSymbol, Program
from Research.ported_solvers.hoogle_plus_py.types.solver import ROOT_NODE, empty_solver_state
from Research.ported_solvers.hoogle_plus_py.types.type import ANY_T, DatatypeT, ForallT, FunctionT, Monotype, ScalarT, TypeVarT


class _CustomWidget:
    def __init__(self, label: str) -> None:
        self.label = label

    def normalized(self) -> str:
        return self.label.strip().upper()


class TestHooglePlusPy(unittest.TestCase):
    def test_1_upstream_utils_spec_verbatim(self) -> None:
        """Ported verbatim from upstream test/HooglePlus/UtilsSpec.hs."""
        # mkFunctionSigStr: Int -> a
        sig1 = mk_function_sig_str([dt("Int"), tv("a")])
        self.assertEqual(sig1, "(Int) -> (a)")

        # mkFunctionSigStr: Show a => a -> String
        show_a = ScalarT(DatatypeT(f"{TYCLASS_PREFIX}Show", (tv("a"),), ()), FTRUE)
        sig2 = mk_function_sig_str([show_a, tv("a"), dt("String")])
        self.assertEqual(sig2, "(Show a) => (a) -> (String)")

        # mkFunctionSigStr: (Show a, Ord a) => a -> String
        ord_a = ScalarT(DatatypeT(f"{TYCLASS_PREFIX}Ord", (tv("a"),), ()), FTRUE)
        sig3 = mk_function_sig_str([show_a, ord_a, tv("a"), dt("String")])
        self.assertEqual(sig3, "(Show a, Ord a) => (a) -> (String)")

        # mkLambdaStr: (\arg0 -> arg0 0)
        p1 = Program(PApp("arg0", (Program(PSymbol("0"), ANY_T),)), ANY_T)
        self.assertEqual(mk_lambda_str(["arg0"], p1), "(\\arg0 -> arg0 0)")

        # mkLambdaStr upgrades typeclass arg
        p2 = Program(PApp("show", (Program(PSymbol(f"{TYCLASS_ARG_BASE}0"), ANY_T), Program(PSymbol("arg0"), ANY_T))), ANY_T)
        self.assertEqual(mk_lambda_str([f"{TYCLASS_ARG_BASE}0", "arg0"], p2), "(\\arg0 -> show arg0)")

        # removeTypeclasses
        s1 = f"Text.Show.show ({TYCLASS_INSTANCE_PREFIX}01Show {TYCLASS_ARG_BASE}0 {TYCLASS_ARG_BASE}1) arg0"
        self.assertEqual(remove_typeclasses(s1), "Text.Show.show arg0")
        s2 = f"Prelude.show {TYCLASS_INSTANCE_PREFIX}01Show arg0"
        self.assertEqual(remove_typeclasses(s2), "Prelude.show arg0")

    def test_2_abstract_type_unification_and_cover_meet_closure(self) -> None:
        """Verify PetriNet/AbstractType.hs unification + HooglePlus/Refinement.hs updateCover meet closure."""
        pair_int_v = AScalar(ADatatypeT("Pair", (AScalar(ADatatypeT("Int", ())), AScalar(ATypeVarT("a")))))
        pair_v_str = AScalar(ADatatypeT("Pair", (AScalar(ATypeVarT("b")), AScalar(ADatatypeT("Str", ())))))
        pair_int_str = AScalar(ADatatypeT("Pair", (AScalar(ADatatypeT("Int", ())), AScalar(ADatatypeT("Str", ())))))

        self.assertTrue(is_subtype_of([], pair_int_str, pair_int_v))
        self.assertTrue(is_subtype_of([], pair_int_str, pair_v_str))
        self.assertFalse(is_subtype_of([], pair_int_v, pair_v_str))

        # updateCover MUST compute the meet (Pair Int Str) automatically when inserting incomparable types
        cover = {ROOT_NODE: set()}
        cover = update_cover([], pair_int_v, cover)
        cover = update_cover([], pair_v_str, cover)
        all_t = all_types_of(cover)
        self.assertIn(pair_int_v, all_t)
        self.assertIn(pair_v_str, all_t)
        self.assertTrue(
            any(is_subtype_of([], x, pair_int_str) and is_subtype_of([], pair_int_str, x) for x in all_t),
            f"Expected meet (Pair Int Str) in cover, got {all_t}",
        )

        # currentAbst maps concrete Pair Int Str to the deepest node (Pair Int Str)
        st = empty_solver_state()
        st.abstraction_cover = cover
        abst = current_abst(st, [], cover, pair_int_str)
        self.assertEqual(abst, pair_int_str)

    def test_3_tygar0_refinement_loop_solves_polymorphic_chain_with_z3(self) -> None:
        """End-to-end literal TYGAR0 refinement loop in Z3 (both non-incremental and incremental).

        Starts from single coarse place `_v` (TyGar0), hits ill-typed polymorphic candidate,
        triggers `bottom_up_check` -> `propagate` -> `update_cover` -> `split_transition` -> `encoder_refine`,
        and synthesizes the exact polymorphic chain `head (reverse arg0)` or `snd (head arg0)`.
        """
        env = empty_env()
        # Add polymorphic components + distractors that trigger spurious paths at coarse `_v`
        env = add_poly_variable("str_len", Monotype(fn_type([dt("Str")], dt("Int"))), env)
        env = add_poly_variable("int_to_str", Monotype(fn_type([dt("Int")], dt("Str"))), env)
        env = add_poly_variable("wrap_list", quantify_free_vars(fn_type([tv("a")], dt("List", tv("a")))), env)
        env = add_poly_variable("head", quantify_free_vars(fn_type([dt("List", tv("a"))], tv("a"))), env)
        env = add_poly_variable("mk_box", quantify_free_vars(fn_type([tv("a")], dt("Box", tv("a")))), env)
        env = add_poly_variable("unbox", quantify_free_vars(fn_type([dt("Box", tv("a"))], tv("a"))), env)

        # Goal: List (Box Str) -> Int  (requires unbox (head arg0) -> Str -> str_len)
        arg_ty = dt("List", dt("Box", dt("Str")))
        ret_ty = dt("Int")
        env = add_argument("arg0", arg_ty, env)
        env = add_variable("arg0", arg_ty, env)
        goal = Goal(
            g_name="goal",
            g_environment=env,
            g_spec=Monotype(FunctionT("arg0", arg_ty, ret_ty)),
            g_impl=Program(PHole, ANY_T),
        )

        for incr in (False, True):
            params = SearchParams(
                max_application_depth=4,
                solution_cnt=1,
                refine_strategy=RefineStrategy.TYGAR0,
                incremental_solving=incr,
                disable_black=True,
                coalesce_types=True,
                coalesce_strategy=CoalesceStrategy.LEAST_INSTANTIATED,
            )
            progs, stats, st = synthesize_collect(params, goal)
            self.assertEqual(len(progs), 1, f"TYGAR0 (incremental={incr}) failed to synthesize")
            pretty = pretty_program(progs[0])
            self.assertEqual(pretty, "str_len (unbox (head arg0))")
            # Starting from TyGar0 (`_v`), at least 1 refinement iteration must occur!
            self.assertGreaterEqual(stats.iterations, 1, f"Expected TYGAR0 refinement iterations >= 1, got {stats}")
            self.assertGreater(len(all_types_of(st.abstraction_cover)), 1)

    def test_4_pair_match_and_higher_order_must_firers(self) -> None:
        """Verify literal `pair_match` (fst/snd split) AND higher-order query argument `mustFirers`."""
        # (a) pair_match: Pair Int Str -> Pair Str Int via fst/snd + mk_pair
        env = empty_env()
        pair_ab = dt("Pair", tv("a"), tv("b"))
        env = add_poly_variable("fst", quantify_free_vars(fn_type([pair_ab], tv("a"))), env)
        env = add_poly_variable("snd", quantify_free_vars(fn_type([pair_ab], tv("b"))), env)
        env = add_poly_variable("mk_pair", quantify_free_vars(fn_type([tv("a"), tv("b")], dt("Pair", tv("a"), tv("b")))), env)

        arg_ty = dt("Pair", dt("Int"), dt("Str"))
        ret_ty = dt("Pair", dt("Str"), dt("Int"))
        env = add_argument("p", arg_ty, env)
        env = add_variable("p", arg_ty, env)
        goal = Goal("swap_pair", env, Monotype(FunctionT("p", arg_ty, ret_ty)), Program(PHole, ANY_T))
        params = SearchParams(
            max_application_depth=3,
            solution_cnt=1,
            refine_strategy=RefineStrategy.TYGARQ,
            disable_black=True,
            disable_copy=True,
        )
        progs, _, _ = synthesize_collect(params, goal)
        self.assertEqual(len(progs), 1)
        self.assertEqual(pretty_program(progs[0]), "mk_pair (snd p) (fst p)")

        # (b) Higher-order query arg: (Int -> Str) -> List Int -> List Str using map_list
        env_ho = empty_env()
        fun_ab = FunctionT("_", tv("a"), tv("b"))
        env_ho = add_poly_variable(
            "map_list",
            quantify_free_vars(fn_type([fun_ab, dt("List", tv("a"))], dt("List", tv("b")))),
            env_ho,
        )
        env_ho = add_poly_variable("const_list", Monotype(fn_type([dt("List", dt("Int"))], dt("List", dt("Str")))), env_ho)
        f_arg = FunctionT("x", dt("Int"), dt("Str"))
        xs_arg = dt("List", dt("Int"))
        ret_ho = dt("List", dt("Str"))
        env_ho = add_argument("f", f_arg, env_ho)
        env_ho = add_variable("f", f_arg, env_ho)
        env_ho = add_argument("xs", xs_arg, env_ho)
        env_ho = add_variable("xs", xs_arg, env_ho)
        goal_ho = Goal(
            "apply_map",
            env_ho,
            Monotype(FunctionT("f", f_arg, FunctionT("xs", xs_arg, ret_ho))),
            Program(PHole, ANY_T),
        )
        params_ho = SearchParams(
            max_application_depth=3,
            solution_cnt=1,
            use_ho=True,
            refine_strategy=RefineStrategy.TYGARQ,
            disable_black=True,
            disable_relevancy=False,
        )
        progs_ho, _, _ = synthesize_collect(params_ho, goal_ho)
        self.assertEqual(len(progs_ho), 1)
        self.assertEqual(pretty_program(progs_ho[0]), "map_list f xs")

    def test_5_filter_test_crash_and_duplicate_witness_filtering(self) -> None:
        """Verify ported HooglePlus/FilterTest.hs crash detection & duplicate witness extraction."""
        test_inputs = [(0,), (1,), (5,), (-2,)]

        def always_crash(x: int) -> int:
            raise ZeroDivisionError("boom")

        def partial_div(x: int) -> float:
            return 10 / x

        def double_a(x: int) -> int:
            return x + x

        def double_b(x: int) -> int:
            return 2 * x

        def inc_fn(x: int) -> int:
            return x + 1

        self.assertEqual(validate_solution(always_crash, test_inputs), FunctionCrashKind.ALWAYS_FAIL)
        self.assertEqual(validate_solution(partial_div, test_inputs), FunctionCrashKind.PARTIAL_FUNCTION)
        self.assertEqual(validate_solution(double_a, test_inputs), FunctionCrashKind.ALWAYS_SUCCEED)
        self.assertFalse(check_solution_not_crash(always_crash, test_inputs))
        self.assertTrue(check_solution_not_crash(partial_div, test_inputs))

        fstate = empty_filter_state()
        accepted: List[Any] = []
        self.assertTrue(check_duplicates(fstate, "x + x", double_a, accepted, test_inputs))
        # Observationally identical duplicate `2 * x` MUST be rejected!
        self.assertFalse(check_duplicates(fstate, "2 * x", double_b, accepted, test_inputs))
        # Distinct function `x + 1` MUST be accepted with a distinguishing witness!
        self.assertTrue(check_duplicates(fstate, "x + 1", inc_fn, accepted, test_inputs))
        self.assertEqual(len(fstate.solutions), 2)
        self.assertEqual(len(fstate.inputs), 2)

    def test_6_python_adapter_real_stdlib_custom_obj_7arg_and_pseudocoup_coverage(self) -> None:
        """End-to-end Python API synthesis through literal Hoogle+ TYGAR + PseudoCoup CoverageRecorder."""
        # (a) Real Python stdlib + custom object chain:
        #     _CustomWidget -> normalized() -> urllib.parse.quote -> encode('utf-8') -> base64.b64encode
        cov = PythonCoverageRecorder()
        cov.start_scope("python_api_stdlib_chain")
        env = empty_env()
        ns: dict[str, Any] = {}
        tmpls: dict[str, str] = {}

        def widget_norm(w: _CustomWidget) -> str:
            return w.normalized()

        def url_quote(s: str) -> str:
            return urllib.parse.quote(s, safe="")

        def to_utf8(s: str) -> bytes:
            return s.encode("utf-8")

        def b64_enc(b: bytes) -> bytes:
            return base64.b64encode(b)

        def b64_dec(b: bytes) -> bytes:
            return base64.b64decode(b)

        def seven_arg_combine(a: int, b: int, c: int, d: int, e: int, f: int, g: int) -> int:
            return a + b + c + d + e + f + g

        callables = [
            ("widget_norm", widget_norm, None),
            ("url_quote", url_quote, None),
            ("to_utf8", to_utf8, None),
            ("b64_enc", b64_enc, None),
            ("b64_dec", b64_dec, None),
            ("math_gcd", math.gcd, quantify_free_vars(fn_type([dt("Int"), dt("Int")], dt("Int")))),
            ("seven_arg_combine", seven_arg_combine, None),
        ]
        for cname, cfn, csch in callables:
            env = register_python_callable(env, ns, tmpls, cov, cname, cfn, schema=csch)
        cov.finish_callable_audit([(n, f) for n, f, _ in callables])
        self.assertEqual(cov.summary()["total_dropped"], 0)
        self.assertEqual(cov.summary()["total_unvisited"], 0)

        w1, w2 = _CustomWidget("  hello world  "), _CustomWidget(" a/b ")
        worked = [
            ((w1,), base64.b64encode(urllib.parse.quote(w1.normalized(), safe="").encode("utf-8"))),
            ((w2,), base64.b64encode(urllib.parse.quote(w2.normalized(), safe="").encode("utf-8"))),
        ]
        prob = PythonSynthesisProblem(
            fn_name="encode_widget",
            param_names=["w"],
            param_types=[python_value_to_rtype(w1)],
            return_type=dt("Bytes"),
            env=env,
            exec_namespace=ns,
            symbol_templates=tmpls,
            worked_io=worked,
            coverage=cov,
        )
        res = synthesize_python_api(
            prob,
            params=SearchParams(
                max_application_depth=5,
                solution_cnt=12,
                refine_strategy=RefineStrategy.TYGARQ,
                incremental_solving=True,
                disable_black=True,
                disable_copy=True,
            ),
        )
        self.assertGreaterEqual(len(res["verified_solutions"]), 1, f"Expected verified Python solution, got {res}")
        sol_fn = res["verified_solutions"][0]["callable"]
        self.assertIsNotNone(sol_fn)
        w_unseen = _CustomWidget("  Test/Path 123 ")
        self.assertEqual(
            sol_fn(w_unseen),
            base64.b64encode(urllib.parse.quote(w_unseen.normalized(), safe="").encode("utf-8")),
        )

        # (b) Verify 7-argument Python callable (ZERO 6-arg cap!) synthesizes cleanly in literal TYGAR
        env7 = empty_env()
        ns7: dict[str, Any] = {}
        tmpls7: dict[str, str] = {}
        cov7 = PythonCoverageRecorder()
        cov7.start_scope("seven_arg")
        env7 = register_python_callable(env7, ns7, tmpls7, cov7, "seven_arg_combine", seven_arg_combine)
        cov7.finish_callable_audit([("seven_arg_combine", seven_arg_combine)])
        self.assertEqual(cov7.summary()["total_dropped"], 0)

        prob7 = PythonSynthesisProblem(
            fn_name="sum7",
            param_names=["x0", "x1", "x2", "x3", "x4", "x5", "x6"],
            param_types=[dt("Int")] * 7,
            return_type=dt("Int"),
            env=env7,
            exec_namespace=ns7,
            symbol_templates=tmpls7,
            worked_io=[((1, 2, 3, 4, 5, 6, 7), 28), ((10, 0, 1, 2, 3, 4, 5), 25)],
            coverage=cov7,
        )
        res7 = synthesize_python_api(
            prob7,
            params=SearchParams(
                max_application_depth=2,
                solution_cnt=1,
                refine_strategy=RefineStrategy.TYGARQ,
                disable_black=True,
                disable_copy=False,
            ),
        )
        self.assertGreaterEqual(len(res7["verified_solutions"]), 1)
        self.assertEqual(res7["verified_solutions"][0]["callable"](2, 3, 4, 5, 6, 7, 8), 35)

    def test_7_all_upstream_refine_strategies_and_real_oss_stdlib_chain(self) -> None:
        """Verify SypetClone, TyGar0, TyGarQ, and NoGar strategies + real stdlib Python API synthesis."""
        # (a) All 4 upstream strategies on polymorphic Box/List task
        for strat in (RefineStrategy.SYPET_CLONE, RefineStrategy.TYGAR0, RefineStrategy.TYGARQ, RefineStrategy.NOGAR):
            env = empty_env()
            env = add_poly_variable("str_len", Monotype(fn_type([dt("Str")], dt("Int"))), env)
            env = add_poly_variable("unbox", quantify_free_vars(fn_type([dt("Box", tv("a"))], tv("a"))), env)
            env = add_poly_variable("head", quantify_free_vars(fn_type([dt("List", tv("a"))], tv("a"))), env)
            arg_ty = dt("List", dt("Box", dt("Str")))
            ret_ty = dt("Int")
            env = add_argument("arg0", arg_ty, env)
            env = add_variable("arg0", arg_ty, env)
            goal = Goal("goal", env, Monotype(FunctionT("arg0", arg_ty, ret_ty)), Program(PHole, ANY_T))
            params = SearchParams(
                max_application_depth=4,
                solution_cnt=1,
                refine_strategy=strat,
                disable_black=True,
                disable_copy=True,
            )
            progs, _, _ = synthesize_collect(params, goal)
            self.assertEqual(len(progs), 1, f"Strategy {strat} failed")
            self.assertEqual(pretty_program(progs[0]), "str_len (unbox (head arg0))")

        # (b) Real open-source stdlib synthesis: packaging-style extra normalization (strip -> lower -> regex sub -> dedup sort)
        import re

        pat = re.compile(r"[-_.]+")

        def norm_one(s: str) -> str:
            return pat.sub("-", s.strip()).lower()

        def map_str_list(xs: List[str]) -> List[str]:
            return [norm_one(x) for x in xs]

        def to_unique_sorted(xs: List[str]) -> List[str]:
            return sorted(set(xs))

        cov = PythonCoverageRecorder()
        cov.start_scope("oss_packaging_extras")
        env_p = empty_env()
        ns_p: dict[str, Any] = {}
        tmpls_p: dict[str, str] = {}
        for nm, fn in [("map_str_list", map_str_list), ("to_unique_sorted", to_unique_sorted)]:
            env_p = register_python_callable(env_p, ns_p, tmpls_p, cov, nm, fn)
        cov.finish_callable_audit([("map_str_list", map_str_list), ("to_unique_sorted", to_unique_sorted)])
        self.assertEqual(cov.summary()["total_dropped"], 0)
        self.assertEqual(cov.summary()["total_unvisited"], 0)

        prob_p = PythonSynthesisProblem(
            fn_name="normalize_extras",
            param_names=["extras"],
            param_types=[dt("List", dt("Str"))],
            return_type=dt("List", dt("Str")),
            env=env_p,
            exec_namespace=ns_p,
            symbol_templates=tmpls_p,
            worked_io=[
                ((["Foo_Bar", "foo-bar", "  Baz.Qux "],), ["baz-qux", "foo-bar"]),
                ((["Z_1", "a.b", "A_B"],), ["a-b", "z-1"]),
            ],
            coverage=cov,
        )
        res_p = synthesize_python_api(
            prob_p,
            params=SearchParams(
                max_application_depth=3,
                solution_cnt=8,
                refine_strategy=RefineStrategy.TYGARQ,
                incremental_solving=True,
                disable_black=True,
                disable_copy=True,
            ),
        )
        self.assertGreaterEqual(len(res_p["verified_solutions"]), 1)
        fn_p = res_p["verified_solutions"][0]["callable"]
        self.assertEqual(fn_p(["Dev_Tools", "dev--tools", "Alpha.Beta"]), ["alpha-beta", "dev-tools"])

    def test_8_python_union_optional_default_kwonly_varargs_overload_expansion(self) -> None:
        """Verify PEP-604/Union, Optional/default, keyword-only `*`, `*args`, `**kwargs`, and multi-arg probing."""
        # 1. PEP-604 live UnionType + stringified union expansion
        arms_live = python_annotation_to_rtypes(str | bytes | None)
        self.assertEqual(len(arms_live), 3)
        self.assertIn(dt("Str"), arms_live)
        self.assertIn(dt("Bytes"), arms_live)
        self.assertIn(dt("NoneType"), arms_live)

        arms_str = python_annotation_to_rtypes("str | bytes | bytearray | None")
        self.assertEqual(len(arms_str), 3)  # bytes & bytearray deduplicate to Bytes

        # 2. Union + default positional + keyword-only `*` overload expansion & live TYGAR synthesis
        def tag_val(x: str | bytes, prefix: str = "p", *, upper: bool = False) -> str:
            s = x.decode("utf-8") if isinstance(x, bytes) else x
            out = f"{prefix}:{s}"
            return out.upper() if upper else out

        ovs = expand_callable_overloads("tag_val", tag_val, max_overloads=12)
        kinds = {o.kind for o in ovs}
        self.assertIn("union_arm", kinds)
        self.assertIn("default_opt", kinds)
        self.assertIn("kwonly", kinds)
        self.assertTrue(any("upper={" in o.template for o in ovs))

        # Synthesize `tag_val(b, upper=flag)` over a `bytes` input + `bool` keyword-only arg!
        cov = PythonCoverageRecorder()
        cov.start_scope("union_kwonly")
        env = empty_env()
        ns: dict[str, Any] = {}
        tmpls: dict[str, str] = {}
        env = register_python_callable(env, ns, tmpls, cov, "tag_val", tag_val, max_overloads=12)
        cov.finish_callable_audit([("tag_val", tag_val)])
        self.assertEqual(cov.summary()["total_dropped"], 0)
        self.assertEqual(cov.summary()["total_unvisited"], 0)

        prob = PythonSynthesisProblem(
            fn_name="format_bytes_flag",
            param_names=["raw", "flag"],
            param_types=[dt("Bytes"), dt("Bool")],
            return_type=dt("Str"),
            env=env,
            exec_namespace=ns,
            symbol_templates=tmpls,
            worked_io=[((b"abc", True), "P:ABC"), ((b"xyz", False), "p:xyz")],
            coverage=cov,
        )
        res = synthesize_python_api(
            prob,
            params=SearchParams(
                max_application_depth=2,
                solution_cnt=8,
                refine_strategy=RefineStrategy.TYGARQ,
                incremental_solving=True,
                disable_black=True,
                disable_copy=True,
            ),
        )
        self.assertGreaterEqual(len(res["verified_solutions"]), 1, f"Union+kwonly failed: {res}")
        sol_fn = res["verified_solutions"][0]["callable"]
        self.assertEqual(sol_fn(b"hello", True), "P:HELLO")
        self.assertEqual(sol_fn(b"hello", False), "p:hello")

        # 3. Variadic `*args` + `**kwargs` overload expansion
        def join_many(*parts: str) -> str:
            return "-".join(parts)

        def fmt_kv(base: str, **opts: int) -> str:
            return base + ":" + ",".join(f"{k}={v}" for k, v in sorted(opts.items()))

        v_ovs = expand_callable_overloads("join_many", join_many, max_overloads=8)
        self.assertTrue(any(o.kind == "varargs" and "{1}" in o.template for o in v_ovs))
        kw_ovs = expand_callable_overloads("fmt_kv", fmt_kv, max_overloads=8)
        self.assertTrue(any(o.kind == "varkwargs" and "**{" in o.template for o in kw_ovs))

        # 4. Multi-arg unannotated live probing (infers concrete 2-arg Int/Str overloads)
        def unann_comb(a, b):
            return a + b

        p_ovs = expand_callable_overloads("unann_comb", unann_comb, sample_values=[2, 3, "hi", "!"])
        self.assertTrue(any(o.kind == "probed" for o in p_ovs))
        self.assertGreaterEqual(len(p_ovs), 2)

    def test_9_timeout_enforcement_and_standalone_solve_python_task(self) -> None:
        """Verify strict SearchParams.timeout_s enforcement + standalone solve_python_task & anti-cheat."""
        import datetime
        import time

        # (a) Strict timeout check on an impossible deep goal
        env_t = empty_env()
        for i in range(6):
            env_t = add_poly_variable(f"id_{i}", Monotype(fn_type([dt("Int")], dt("Int"))), env_t)
        env_t = add_argument("x", dt("Int"), env_t)
        env_t = add_variable("x", dt("Int"), env_t)
        goal_t = Goal("impossible", env_t, Monotype(FunctionT("x", dt("Int"), dt("Str"))), Program(PHole, ANY_T))
        t0 = time.monotonic()
        progs_t, _, _ = synthesize_collect(
            SearchParams(
                max_application_depth=6,
                solution_cnt=1,
                refine_strategy=RefineStrategy.TYGARQ,
                incremental_solving=True,
                timeout_s=0.3,
            ),
            goal_t,
        )
        self.assertEqual(progs_t, [])
        self.assertLess(time.monotonic() - t0, 3.0)

        # (b) End-to-end standalone solve_python_task with 1-hop context + anti-cheat guard
        task_spec = {
            "fn_name": "clean_b64",
            "param_names": ["s"],
            "signature": "def clean_b64(s: str) -> bytes:",
            "one_hop_context": (
                "import base64\n"
                "def clean_b64(s):\n    return b'CHEAT_SHOULD_BE_BLOCKED'\n"
            ),
            "verified_train_io": [
                {"inputs": {"s": "aGVsbG8="}, "output": {"__type__": "bytes", "latin1": "hello"}},
                {"inputs": {"s": "d29ybGQ="}, "output": {"__type__": "bytes", "latin1": "world"}},
            ],
        }
        out = solve_python_task(task_spec, timeout_s=8.0)
        self.assertEqual(out["status"], "solved", f"Standalone solve failed: {out}")
        self.assertEqual(out["coverage_summary"]["total_dropped"], 0)
        self.assertEqual(out["coverage_summary"]["total_unvisited"], 0)
        self.assertNotIn("CHEAT_SHOULD_BE_BLOCKED", out["code"])
        # Verify synthesized code runs cleanly in fresh namespace
        ns_eval: dict[str, Any] = {"base64": base64}
        exec(out["code"], ns_eval)
        self.assertEqual(ns_eval["clean_b64"]("cHl0aG9u"), b"python")

        # (c) Standalone solve on timedelta object (humanize._abs_timedelta shape)
        td_task = {
            "fn_name": "_abs_timedelta",
            "param_names": ["delta"],
            "signature": "def _abs_timedelta(delta):",
            "one_hop_context": "import datetime as dt\n",
            "verified_train_io": [
                {"inputs": {"delta": datetime.timedelta(seconds=-5)}, "output": datetime.timedelta(seconds=5)},
                {"inputs": {"delta": datetime.timedelta(seconds=12)}, "output": datetime.timedelta(seconds=12)},
            ],
        }
        out_td = solve_python_task(td_task, timeout_s=8.0)
        self.assertEqual(out_td["status"], "solved", f"Timedelta solve failed: {out_td}")
        ns_td: dict[str, Any] = {}
        exec(out_td["code"], ns_td)
        self.assertEqual(ns_td["_abs_timedelta"](datetime.timedelta(days=-3)), datetime.timedelta(days=3))


if __name__ == "__main__":
    unittest.main()
