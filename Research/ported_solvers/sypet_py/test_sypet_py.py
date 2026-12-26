"""Comprehensive Cloud Tower verification suite for the 1-to-1 Python port of SyPet
(`utopia-group/sypet`, commit `82cbf47`).

Verifies:
  1. `PetrinetEncoding` + `Solver` + `PathFinder` (Isil's theorem maxToken, clone transitions,
     multiset vs sequence `blockPath()`, `voidBlocker` unsat-core relaxation k=0->1).
  2. `ReachabilityGraph` + `JGraph` + `SootUtil.getCompactGraph` (exact upstream graph algorithms).
  3. `SketchSolver` + `Sketcher` (multi-hole argument-swap enumeration + Java/Python codegen parity).
  4. `Experiment.synthesize_benchmark` on SyPet-style multi-step OOP/Geometry API chain with
     input cloning + MRO subtype polymorphism (4+ components).
  5. Void-originating 0-arg constructor (`voidBlocker` relaxation) + 5-argument Python callable
     (verifying removal of Java's hardcoded >4-arg cap) + `PseudoCoupCoverageRecorder` audit.
  6. Real Python stdlib multi-step synthesis (`base64`, `urllib.parse`, `str`/`bytes`) +
     `Experiment` Round-Robin mode.
  7. `SyPetService` + `SynthesisService.typeConversion` (base & 1D container loop conversion).
"""

from __future__ import annotations

import base64
import math
import unittest
import urllib.parse
from typing import List

from Research.ported_solvers.sypet_py import (
    CustomMethod,
    Experiment,
    Option,
    PathFinder,
    PetriNet,
    PetrinetEncoding,
    PseudoCoupCoverageRecorder,
    PythonReflectionHarvester,
    Sketcher,
    SootUtil,
    SyPetService,
    SynthesisService,
)
from Research.ported_solvers.sypet_py.apt_pn import Marking
from Research.ported_solvers.sypet_py.synthesis.model import (
    Benchmark,
    JGraph,
    Pair,
    ReachabilityGraph,
)


# ---- Domain classes mirroring SyPet's classic Java AWT / Math benchmarks ----

class Shape:
    def area(self) -> float:
        return 0.0


class Rectangle2D(Shape):
    def __init__(self, w: float, h: float) -> None:
        self.w = w
        self.h = h

    def area(self) -> float:
        return self.w * self.h

    def scale(self, factor: float) -> "Rectangle2D":
        return Rectangle2D(self.w * factor, self.h * factor)


class AreaMeasurer:
    @staticmethod
    def double_area(s: Shape) -> float:
        return 2.0 * s.area()


class Point2D:
    def __init__(self, x: float, y: float) -> None:
        self.x = x
        self.y = y

    def get_x(self) -> float:
        return self.x

    def get_y(self) -> float:
        return self.y


class Vec2:
    def __init__(self, dx: float, dy: float) -> None:
        self.dx = dx
        self.dy = dy

    def norm_sq(self) -> float:
        return self.dx * self.dx + self.dy * self.dy


class GeomOps:
    @staticmethod
    def sub_points(a: Point2D, b: Point2D) -> Vec2:
        return Vec2(a.x - b.x, a.y - b.y)

    @staticmethod
    def sqrt_val(v: float) -> float:
        return math.sqrt(v)


class SeedContext:
    def __init__(self) -> None:
        self.bias = 10

    def combine5(self, a: int, b: int, c: int, d: int, e: int) -> int:
        return self.bias + a + 2 * b + 3 * c + 4 * d + 5 * e


class TestSyPetPythonPort(unittest.TestCase):
    def setUp(self) -> None:
        SootUtil.reset_state()
        SyPetService.sdkTypes.clear()

    def test_1_petrinet_encoding_blockpath_and_void_relaxation(self) -> None:
        pn = PetriNet("t1")
        SootUtil.createPlace(pn, "void")
        SootUtil.createPlace(pn, "A")
        SootUtil.createPlace(pn, "B")
        SootUtil.createPlace(pn, "C")
        SootUtil.createPlace(pn, "D")

        # void -> B (0-arg factory; initially blocked by voidBlocker k=0, then relaxed to k=1!)
        SootUtil.createTransition(pn, "mk_B")
        pn.createFlow("void", "mk_B")
        pn.createFlow("mk_B", "B")

        # A + B -> C
        SootUtil.createTransition(pn, "combine_AB")
        pn.createFlow("A", "combine_AB")
        pn.createFlow("B", "combine_AB")
        pn.createFlow("combine_AB", "C")

        # C -> D (two alternative transitions to test blockPath enumeration!)
        SootUtil.createTransition(pn, "finish_1")
        pn.createFlow("C", "finish_1")
        pn.createFlow("finish_1", "D")

        SootUtil.createTransition(pn, "finish_2")
        pn.createFlow("C", "finish_2")
        pn.createFlow("finish_2", "D")

        pf = PathFinder(
            pn,
            [pn.getPlace("A"), pn.getPlace("void")],
            pn.getPlace("D"),
            timeline=4,  # t0 init, t1..t3 = 3 transitions
            tokens=6,
            clones=[],
            obj_option=Option.AT_LEAST_ONE,
            solver_limit=5,
        )
        p1 = pf.get()
        self.assertEqual(len(p1), 3)
        self.assertIn("mk_B", p1)
        self.assertIn("combine_AB", p1)
        self.assertTrue("finish_1" in p1 or "finish_2" in p1)
        # Confirm voidBlocker actually relaxed from 0 -> 1
        self.assertGreaterEqual(pf.getEncoding().getVoidLimit(), 1)

        # Second call must block the first multiset and find the alternative finish transition
        p2 = pf.get()
        self.assertEqual(len(p2), 3)
        self.assertNotEqual(set(p1), set(p2))
        self.assertEqual({"finish_1", "finish_2"}, (set(p1) | set(p2)) & {"finish_1", "finish_2"})

        # Third call must be UNSAT (all distinct transition multisets blocked!)
        p3 = pf.get()
        self.assertEqual(p3, [])

    def test_2_reachability_graph_jgraph_and_compact_graph(self) -> None:
        pn = PetriNet("rg_test")
        SootUtil.setClone(False)
        try:
            SootUtil.createPlace(pn, "P0")
            SootUtil.createPlace(pn, "P1")
            SootUtil.createPlace(pn, "P2")
            SootUtil.createTransition(pn, "t01")
            pn.createFlow("P0", "t01")
            pn.createFlow("t01", "P1")
            SootUtil.createTransition(pn, "t12")
            pn.createFlow("P1", "t12")
            pn.createFlow("t12", "P2")
            pn.setInitialMarking({"P0": 1, "P1": 0, "P2": 0})

            rg = ReachabilityGraph.getReachabilityGraph(pn, k_bound=3)
            num_nodes = rg.calculateNodes()
            self.assertEqual(num_nodes, 3)

            nodes = list(rg.getNodes())
            start = rg.getInitialNode()
            target = next(n for n in nodes if n.getMarking().getToken("P2") == 1)
            self.assertTrue(rg.isReachable(start, target))
            sp = rg.shortestPath(start, target)
            self.assertEqual([[t.getId() for t in s] for s in sp], [["t01"], ["t12"]])
            lts = rg.toReachabilityLTS()
            self.assertEqual(len(lts.get_states()), 3)

            compact = SootUtil.getCompactGraph(pn)
            self.assertTrue(compact.containsPlace("P0_0"))
            self.assertTrue(compact.containsTransition("t01_0"))
        finally:
            SootUtil.setClone(True)

        # JGraph upstream methods
        g = JGraph()
        g.addEdge("A", "B")
        g.addEdge("B", "C")
        self.assertTrue(g.isReachable(g.getNode("A"), g.getNode("C")))
        self.assertEqual(g.backwardReach("C"), {"A", "B", "C"})
        self.assertEqual(g.backwardReach2("C"), {"A", "B", "C"})

    def test_3_sketcher_argument_swap_and_java_python_parity(self) -> None:
        # Subtractive asymmetric 2-arg function: f(a, b) = a - b
        cm = CustomMethod(
            name="sub",
            declared_class="Ops",
            ret_type="int",
            params=["int", "int"],
            signature="<Ops: int sub(int,int)>",
            is_static_method=True,
        )
        SootUtil.addHunterMethod(cm.signature, cm)

        # Python codegen enumerates BOTH argument orderings (a, b) and (b, a)
        sk_py = Sketcher([cm.signature], [Pair("int", "a"), Pair("int", "b")], "int", target_lang="python")
        self.assertTrue(sk_py.initSketch())
        snippets = []
        while True:
            s = sk_py.fillHoles()
            if s == "UNSAT":
                break
            snippets.append(s)
        self.assertEqual(len(snippets), 2)
        self.assertTrue(any("Ops.sub(a, b)" in s for s in snippets))
        self.assertTrue(any("Ops.sub(b, a)" in s for s in snippets))

        # Java codegen parity check
        sk_java = Sketcher([cm.signature], [Pair("int", "a"), Pair("int", "b")], "int", target_lang="java")
        self.assertTrue(sk_java.initSketch())
        j_snip = sk_java.fillHoles()
        self.assertIn("Ops.sub(", j_snip)
        self.assertIn("return ", j_snip)

    def test_4_sypet_multistep_oop_geometry_and_polymorphism(self) -> None:
        # Task 4a: Distance between two Point2D inputs (requires sub_points -> norm_sq -> sqrt_val)
        qb_dist = Benchmark(
            id=101,
            methodName="point_distance",
            srcTypes=[f"{__name__}.Point2D", f"{__name__}.Point2D"],
            paramNames=["p1", "p2"],
            tgtType="float",
            test_cases=[
                {"inputs": {"p1": Point2D(0.0, 0.0), "p2": Point2D(3.0, 4.0)}, "expected": 5.0},
                {"inputs": {"p1": Point2D(1.0, 2.0), "p2": Point2D(4.0, 6.0)}, "expected": 5.0},
            ],
        )
        rep = Experiment.synthesize_benchmark(
            qb_dist,
            classes=[Point2D, Vec2, GeomOps],
            low=4,
            max_timeline=5,
            timeout_ms=20000.0,
        )
        self.assertTrue(rep.solved, f"Failed to synthesize point_distance: {rep}")
        self.assertIn("sub_points", rep.solution_body)
        self.assertIn("norm_sq", rep.solution_body)
        self.assertIn("sqrt_val", rep.solution_body)

        # Task 4b: Polymorphic MRO upcast Rectangle2D -> Shape + scale + AreaMeasurer.double_area
        qb_poly = Benchmark(
            id=102,
            methodName="scaled_double_area",
            srcTypes=[f"{__name__}.Rectangle2D", "float"],
            paramNames=["rect", "k"],
            tgtType="float",
            test_cases=[
                {"inputs": {"rect": Rectangle2D(2.0, 3.0), "k": 2.0}, "expected": 48.0},
                {"inputs": {"rect": Rectangle2D(1.0, 5.0), "k": 3.0}, "expected": 90.0},
            ],
        )
        rep_poly = Experiment.synthesize_benchmark(
            qb_poly,
            classes=[Shape, Rectangle2D, AreaMeasurer],
            low=3,
            max_timeline=5,
            timeout_ms=20000.0,
        )
        self.assertTrue(rep_poly.solved, f"Failed polymorphic Rectangle2D->Shape synthesis: {rep_poly}")
        self.assertIn("scale", rep_poly.solution_body)
        self.assertIn("double_area", rep_poly.solution_body)

    def test_5_void_constructor_and_five_arg_callable_no_cap(self) -> None:
        # Requires 0-arg SeedContext() (void -> SeedContext, triggers voidBlocker relaxation!)
        # AND 5-arg combine5(a,b,c,d,e) (proves Java's >4-arg cap is lifted!)
        qb = Benchmark(
            id=103,
            methodName="weighted_five_sum",
            srcTypes=["int", "int", "int", "int", "int"],
            paramNames=["a", "b", "c", "d", "e"],
            tgtType="int",
            test_cases=[
                {"inputs": {"a": 1, "b": 0, "c": 0, "d": 0, "e": 0}, "expected": 11},
                {"inputs": {"a": 0, "b": 1, "c": 0, "d": 0, "e": 0}, "expected": 12},
                {"inputs": {"a": 0, "b": 0, "c": 1, "d": 0, "e": 0}, "expected": 13},
                {"inputs": {"a": 0, "b": 0, "c": 0, "d": 1, "e": 0}, "expected": 14},
                {"inputs": {"a": 0, "b": 0, "c": 0, "d": 0, "e": 1}, "expected": 15},
            ],
        )
        rep = Experiment.synthesize_benchmark(
            qb,
            classes=[SeedContext],
            low=3,
            max_timeline=4,
            timeout_ms=25000.0,
        )
        self.assertTrue(rep.solved, f"Failed 0-arg ctor + 5-arg callable synthesis: {rep}")
        self.assertIn("SeedContext()", rep.solution_body)
        self.assertIn("combine5", rep.solution_body)
        # PseudoCoup coverage audit confirms zero unvisited constructs
        self.assertEqual(rep.coverage_summary.get("unvisited_total"), 0)
        self.assertGreaterEqual(rep.coverage_summary.get("handled_total", 0), 2)

    def test_6_stdlib_base64_and_round_robin(self) -> None:
        # Synthesize str -> bytes -> base64.b64encode -> str using real stdlib base64 + builtin str/bytes methods!
        hv = PythonReflectionHarvester(PseudoCoupCoverageRecorder())
        b64_methods = hv.harvest_callable(
            base64.b64encode,
            name="b64encode",
            declared_class="base64",
            module_name="base64",
            is_static=True,
            is_module_fn=True,
            explicit_params=["bytes"],
            explicit_ret="bytes",
            kind="stdlib_function",
        )
        qb = Benchmark(
            id=104,
            methodName="encode_b64_text",
            srcTypes=["str"],
            paramNames=["text"],
            tgtType="str",
            test_cases=[
                {"inputs": {"text": "hello"}, "expected": "aGVsbG8="},
                {"inputs": {"text": "SyPet"}, "expected": "U3lQZXQ="},
            ],
            exec_namespace={"base64": base64},
        )
        rep = Experiment.synthesize_benchmark(
            qb,
            extra_methods=b64_methods,
            include_builtins=True,
            low=4,
            max_timeline=5,
            round_robin=True,
            round_robin_range=2,
            round_robin_iterations_limit=20,
            timeout_ms=25000.0,
        )
        self.assertTrue(rep.solved, f"Failed stdlib base64 round-robin synthesis: {rep}")
        self.assertIn("b64encode", rep.solution_body)

    def test_7_sypet_service_and_synthesis_service_container_conversion(self) -> None:
        svc = SyPetService(target_lang="python", load_default_graph=True)
        synth = SynthesisService(sy_pet=svc)
        # Convert list[str] -> list[int] using SynthesisService 1D loop + python_sdk_graph.json!
        code_pair = synth.typeConversion(Pair("list[str]", "xs"), "list[int]")
        self.assertNotEqual(code_pair.val1, SynthesisService.INVALID)
        # Execute the synthesized Python conversion code on real inputs!
        ns = {"xs": ["10", "20", "30"]}
        exec(code_pair.val0, ns)
        self.assertEqual(ns[code_pair.val1], [10, 20, 30])

    def test_8_unannotated_dynamic_probe_and_urllib_stdlib_chain(self) -> None:
        # Unannotated Python helper probed dynamically via sample_values_by_type + stdlib urllib.parse.quote
        def strip_slashes(s):
            return s.strip("/")

        hv = PythonReflectionHarvester(PseudoCoupCoverageRecorder())
        extra = hv.harvest_callable(
            strip_slashes,
            name="strip_slashes",
            declared_class="",
            module_name="",
            is_static=True,
            is_module_fn=True,
            py_call_target="",
            sample_values_by_type={"str": ["/hello world/"]},
            kind="unannotated_fn",
        )
        extra.extend(
            hv.harvest_callable(
                urllib.parse.quote,
                name="quote",
                declared_class="urllib_parse",
                module_name="urllib_parse",
                is_static=True,
                is_module_fn=True,
                py_call_target="urllib_parse",
                explicit_params=["str"],
                explicit_ret="str",
                kind="stdlib_function",
            )
        )
        qb = Benchmark(
            id=105,
            methodName="clean_and_quote_path",
            srcTypes=["str"],
            paramNames=["raw"],
            tgtType="str",
            test_cases=[
                {"inputs": {"raw": "/hello world/"}, "expected": "hello%20world"},
                {"inputs": {"raw": "///a b///"}, "expected": "a%20b"},
            ],
            exec_namespace={"strip_slashes": strip_slashes, "urllib_parse": urllib.parse},
        )
        rep = Experiment.synthesize_benchmark(
            qb,
            extra_methods=extra,
            low=3,
            max_timeline=4,
            timeout_ms=20000.0,
        )
        self.assertTrue(rep.solved, f"Failed unannotated + urllib.parse.quote synthesis: {rep}")
        self.assertIn("strip_slashes", rep.solution_body)
        self.assertIn("urllib_parse.quote", rep.solution_body)


if __name__ == "__main__":
    unittest.main(verbosity=2)
