"""1-to-1 Python translation of `edu/utexas/sypet/Experiment.java` (388 lines, commit 82cbf47).

Preserves the exact upstream synthesis loop:
  1. Build PetriNet from target libraries/modules/classes via `SootUtil.process_python_scope`
     + `SootUtil.handlePolymorphism` + `SootUtil.getClones`
  2. Iterative deepening (`localMax = low, low+1, ...`) with optional Round-Robin over
     `roundRobinRange` concurrent `PathFinder` timelines (`roundRobinIterationsLimit` per timeline)
  3. For each SAT Petri-net firing path `res = pf.get()`:
     - Strip `sypet_clone_*` transitions
     - Construct `Sketcher(solution, pf.getVars(), pf.getTgt())` and call `sk.initSketch()`
     - Loop `snippet = sk.fillHoles()` until `"UNSAT"`, compiling & testing each candidate
       via `SypetTestUtil.runTest(qb)` until tests pass or `TIMEOUT` expires!
"""

from __future__ import annotations

import dataclasses
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .apt_pn import PetriNet, Place
from .cli import Cli
from .hunter_model import CustomMethod, CustomType
from .python_reflection import PseudoCoupCoverageRecorder, PythonReflectionHarvester
from .synthesis.model.benchmark import Benchmark
from .synthesis.model.tuples import Pair
from .synthesis.path_finder import PathFinder
from .synthesis.sat4j.petrinet_encoding import Option
from .synthesis.sketcher import Sketcher
from .synthesis.sypet_test_util import SypetTestUtil
from .util.soot_util import SootUtil
from .util.time_util import TimeUtil


@dataclasses.dataclass
class SynthesisReport:
    solved: bool
    benchmark_id: int
    method_name: str
    solution_body: str
    full_python_source: str
    num_components: int
    num_holes: int
    num_completed_programs: int
    num_sketches: int
    time_get_path_ms: float
    time_init_sketch_ms: float
    time_fill_holes_ms: float
    time_compile_ms: float
    time_run_test_ms: float
    time_total_ms: float
    timed_out: bool = False
    coverage_summary: Dict[str, Any] = dataclasses.field(default_factory=dict)
    dedup_skipped: int = 0
    petri_places: int = 0
    petri_transitions: int = 0
    distinct_obs_sigs: int = 0


class Experiment:
    """Exact port of `edu.utexas.sypet.Experiment` adapted for Python target synthesis."""

    VERBOSE: bool = False
    benchLoc: Optional[str] = None
    TIMEOUT: float = 600000.0  # ms
    maxTokens: int = 10
    objectiveOption: Option = Option.AT_LEAST_ONE
    maxIterations: int = 5
    clones: List[str] = []

    @classmethod
    def initPetriNet(
        cls,
        qb: Benchmark,
        p_net_list: List[PetriNet],
        pn: int,
        local: int,
        allow_unused_inputs: bool = False,
    ) -> PathFinder:
        if len(p_net_list) == 1:
            pn = 0
        p_net = p_net_list[pn]
        if cls.VERBOSE:
            print(
                f"PetriNet for path length: {local} "
                f"[places: {len(p_net.getPlaces())} ; transitions: {len(p_net.getTransitions())} ; "
                f"edges: {len(p_net.getEdges())}]"
            )

        inits: List[Place] = []
        vars_list: List[Pair[str, str]] = []
        for idx, src in enumerate(qb.getSrcTypes()):
            if not p_net.containsPlace(src):
                SootUtil.createPlace(p_net, src)
            src_place = p_net.getPlace(src)
            inits.append(src_place)
            var_name = qb.getParamNames()[idx]
            vars_list.append(Pair(src, var_name))

        if not p_net.containsPlace("void"):
            SootUtil.createPlace(p_net, "void")
        inits.append(p_net.getPlace("void"))

        tgt = qb.getTgtType()
        if not p_net.containsPlace(tgt):
            SootUtil.createPlace(p_net, tgt)
        tgt_place = p_net.getPlace(tgt)

        pf = PathFinder(
            p_net,
            inits,
            tgt_place,
            local,
            cls.maxTokens,
            clones=cls.clones,
            obj_option=cls.objectiveOption,
            solver_limit=cls.maxIterations,
            allow_unused_inputs=allow_unused_inputs,
        )
        pf.setVars(vars_list)
        pf.setTgt(tgt)
        return pf

    @staticmethod
    def genMethodHeader(bench: Benchmark, target_lang: str = "python") -> str:
        if target_lang == "python":
            params = ", ".join(bench.getParamNames())
            return f"def {bench.getMethodName()}({params}):"
        param_types = bench.getSrcTypes()
        param_names = bench.getParamNames()
        assert len(param_types) == len(param_names)
        args = ", ".join(f"{t} {n}" for t, n in zip(param_types, param_names))
        return f"{bench.getTgtType().replace('$', '.')} {bench.getMethodName()}({args})"

    @classmethod
    def synthesize_benchmark(
        cls,
        qb: Benchmark,
        *,
        modules: Sequence[types.ModuleType | str] = (),
        classes: Sequence[type] = (),
        custom_types: Sequence[CustomType] = (),
        extra_methods: Sequence[CustomMethod] = (),
        sample_values_by_type: Optional[Dict[str, List[Any]]] = None,
        include_builtins: bool = False,
        builtin_active_types: Optional[set] = None,
        include_operators: bool = True,
        context_source: str = "",
        exclude_fn_name: str = "",
        module_obj: Optional[types.ModuleType] = None,
        extra_polymorphism_edges: Sequence[tuple] = (),
        allow_unused_inputs: bool = False,
        deduplicate_observational: bool = True,
        max_completions_per_sketch: Optional[int] = None,
        low: int = 2,
        max_timeline: int = 8,
        round_robin: bool = False,
        round_robin_range: int = 3,
        round_robin_iterations_limit: int = 40,
        timeout_ms: float = 30000.0,
        objective_option: Option = Option.AT_LEAST_ONE,
        solver_limit: int = 5,
        verbose: bool = False,
        target_lang: str = "python",
        reset_soot_state: bool = True,
        excluded_callables: Sequence[str] = (),
    ) -> SynthesisReport:
        """Full programmatic entry point executing `Experiment.main`'s exact synthesis loop."""
        cls.VERBOSE = verbose
        cls.TIMEOUT = float(timeout_ms)
        cls.objectiveOption = objective_option
        cls.maxIterations = int(solver_limit)

        if reset_soot_state:
            SootUtil.reset_state()

        if not qb.getMethodHeader():
            qb.setMethodHeader(cls.genMethodHeader(qb, target_lang=target_lang))

        p_net = PetriNet(name=f"bench_{qb.getId()}_{qb.getMethodName()}")
        harvester = SootUtil.process_python_scope(
            p_net,
            modules=modules,
            classes=classes,
            custom_types=custom_types,
            extra_methods=extra_methods,
            sample_values_by_type=sample_values_by_type,
            include_builtins=include_builtins,
            builtin_active_types=builtin_active_types,
            include_operators=include_operators,
            context_source=context_source,
            exclude_fn_name=exclude_fn_name,
            module_obj=module_obj,
            extra_polymorphism_edges=extra_polymorphism_edges,
            harvester=PythonReflectionHarvester(PseudoCoupCoverageRecorder()),
        )
        # Merge harvested exec namespace into benchmark execution environment
        merged_ns = dict(harvester.exec_namespace)
        merged_ns.update(qb.exec_namespace)
        qb.exec_namespace = merged_ns

        # Optional board-imported negative constraint pruning: remove excluded transitions before Z3
        excl_set = {str(x) for x in excluded_callables if x}
        if excl_set:
            to_drop = [
                t.getId()
                for t in list(p_net.getTransitions())
                if not t.getId().startswith("sypet_clone_")
                and any(
                    (ex == t.getId())
                    or (f" {ex}(" in t.getId())
                    or (f".{ex}(" in t.getId())
                    or (ex == getattr(SootUtil.hunterMap.get(t.getId()), "name", ""))
                    for ex in excl_set
                )
            ]
            for tid in to_drop:
                p_net.transitions.pop(tid, None)
                p_net.edges = [e for e in p_net.edges if e.getSource().getId() != tid and e.getTarget().getId() != tid]
                SootUtil.hunterMap.pop(tid, None)
                SootUtil.consumeMap.pop(tid, None)

        p_net_list: List[PetriNet] = [p_net]
        cls.clones = SootUtil.getClones(qb.getSrcTypes())

        time_get_path = 0.0
        time_init_sketch = 0.0
        time_fill_holes = 0.0
        time_compile = 0.0
        time_run_test = 0.0
        cnt_fill_holes = 0
        cnt_sketches = 0
        dedup_skipped = 0
        seen_snippets: set = set()
        seen_obs_sigs: set = set()
        n_places = len(p_net.getPlaces())
        n_trans = len(p_net.getTransitions())

        petri_iter = 0
        local_max = max(2, int(low))
        start0 = time.perf_counter_ns()

        round_robin_list: List[PathFinder] = []
        rr_pos = 0
        rr_iters = 0
        if round_robin:
            assert round_robin_range < 7
            for _ in range(round_robin_range):
                if local_max > max_timeline:
                    break
                round_robin_list.append(
                    cls.initPetriNet(qb, p_net_list, petri_iter, local_max, allow_unused_inputs=allow_unused_inputs)
                )
                petri_iter += 1
                local_max += 1

        while True:
            if round_robin:
                if not round_robin_list:
                    break
                pf = round_robin_list[rr_pos]
            else:
                if local_max > max_timeline:
                    break
                pf = cls.initPetriNet(qb, p_net_list, petri_iter, local_max, allow_unused_inputs=allow_unused_inputs)
                petri_iter += 1

            while (not round_robin) or (rr_iters < round_robin_iterations_limit):
                if TimeUtil.computeTime(start0, time.perf_counter_ns()) > cls.TIMEOUT:
                    return SynthesisReport(
                        solved=False,
                        benchmark_id=qb.getId(),
                        method_name=qb.getMethodName(),
                        solution_body="",
                        full_python_source="",
                        num_components=0,
                        num_holes=0,
                        num_completed_programs=cnt_fill_holes,
                        num_sketches=cnt_sketches,
                        time_get_path_ms=time_get_path,
                        time_init_sketch_ms=time_init_sketch,
                        time_fill_holes_ms=time_fill_holes,
                        time_compile_ms=time_compile,
                        time_run_test_ms=time_run_test,
                        time_total_ms=TimeUtil.computeTime(start0, time.perf_counter_ns()),
                        timed_out=True,
                        coverage_summary=harvester.coverage.summary(),
                        dedup_skipped=dedup_skipped,
                        petri_places=n_places,
                        petri_transitions=n_trans,
                        distinct_obs_sigs=len(seen_obs_sigs),
                    )
                t1 = time.perf_counter_ns()
                res = pf.get()
                t2 = time.perf_counter_ns()
                time_get_path += TimeUtil.computeTime(t1, t2)

                if not res:
                    break

                cnt_sketches += 1
                solution = [m for m in res if not m.startswith("sypet_clone_")]

                t3 = time.perf_counter_ns()
                sk = Sketcher(
                    solution,
                    pf.getVars(),
                    pf.getTgt(),
                    target_lang=target_lang,
                    allow_unused_params=allow_unused_inputs,
                )
                has_sketch = sk.initSketch()
                t4 = time.perf_counter_ns()
                time_init_sketch += TimeUtil.computeTime(t3, t4)

                if has_sketch:
                    sketch_completions = 0
                    while True:
                        if max_completions_per_sketch is not None and sketch_completions >= max_completions_per_sketch:
                            break
                        cnt_fill_holes += 1
                        sketch_completions += 1
                        t5 = time.perf_counter_ns()
                        snippet = sk.fillHoles()
                        t6 = time.perf_counter_ns()
                        time_fill_holes += TimeUtil.computeTime(t5, t6)

                        if snippet == "UNSAT":
                            break

                        norm_snip = snippet.strip()
                        if deduplicate_observational and norm_snip in seen_snippets:
                            dedup_skipped += 1
                            continue
                        seen_snippets.add(norm_snip)

                        qb.setBody(snippet)
                        passed, obs_sig = SypetTestUtil.run_test_with_obs(qb)
                        if obs_sig is not None:
                            if deduplicate_observational and obs_sig in seen_obs_sigs:
                                dedup_skipped += 1
                            else:
                                seen_obs_sigs.add(obs_sig)
                        time_compile += SypetTestUtil.getCompilationTime()
                        time_run_test += SypetTestUtil.getRunningTime()
                        time_total = TimeUtil.computeTime(start0, time.perf_counter_ns())

                        if passed:
                            return SynthesisReport(
                                solved=True,
                                benchmark_id=qb.getId(),
                                method_name=qb.getMethodName(),
                                solution_body=snippet,
                                full_python_source=SypetTestUtil.gen_python_program(qb),
                                num_components=len(res),
                                num_holes=sk.getHolesNum(),
                                num_completed_programs=cnt_fill_holes,
                                num_sketches=cnt_sketches,
                                time_get_path_ms=time_get_path,
                                time_init_sketch_ms=time_init_sketch,
                                time_fill_holes_ms=time_fill_holes,
                                time_compile_ms=time_compile,
                                time_run_test_ms=time_run_test,
                                time_total_ms=time_total,
                                timed_out=False,
                                coverage_summary=harvester.coverage.summary(),
                                dedup_skipped=dedup_skipped,
                                petri_places=n_places,
                                petri_transitions=n_trans,
                                distinct_obs_sigs=len(seen_obs_sigs),
                            )

                        if time_total > cls.TIMEOUT:
                            return SynthesisReport(
                                solved=False,
                                benchmark_id=qb.getId(),
                                method_name=qb.getMethodName(),
                                solution_body="",
                                full_python_source="",
                                num_components=0,
                                num_holes=0,
                                num_completed_programs=cnt_fill_holes,
                                num_sketches=cnt_sketches,
                                time_get_path_ms=time_get_path,
                                time_init_sketch_ms=time_init_sketch,
                                time_fill_holes_ms=time_fill_holes,
                                time_compile_ms=time_compile,
                                time_run_test_ms=time_run_test,
                                time_total_ms=time_total,
                                timed_out=True,
                                coverage_summary=harvester.coverage.summary(),
                                dedup_skipped=dedup_skipped,
                                petri_places=n_places,
                                petri_transitions=n_trans,
                                distinct_obs_sigs=len(seen_obs_sigs),
                            )
                rr_iters += 1

            time_total = TimeUtil.computeTime(start0, time.perf_counter_ns())
            if time_total > cls.TIMEOUT:
                return SynthesisReport(
                    solved=False,
                    benchmark_id=qb.getId(),
                    method_name=qb.getMethodName(),
                    solution_body="",
                    full_python_source="",
                    num_components=0,
                    num_holes=0,
                    num_completed_programs=cnt_fill_holes,
                    num_sketches=cnt_sketches,
                    time_get_path_ms=time_get_path,
                    time_init_sketch_ms=time_init_sketch,
                    time_fill_holes_ms=time_fill_holes,
                    time_compile_ms=time_compile,
                    time_run_test_ms=time_run_test,
                    time_total_ms=time_total,
                    timed_out=True,
                    coverage_summary=harvester.coverage.summary(),
                    dedup_skipped=dedup_skipped,
                    petri_places=n_places,
                    petri_transitions=n_trans,
                    distinct_obs_sigs=len(seen_obs_sigs),
                )

            if round_robin:
                if rr_iters != round_robin_iterations_limit:
                    if local_max <= max_timeline:
                        round_robin_list[rr_pos] = cls.initPetriNet(
                            qb, p_net_list, petri_iter, local_max, allow_unused_inputs=allow_unused_inputs
                        )
                        petri_iter += 1
                        local_max += 1
                    else:
                        round_robin_list.pop(rr_pos)
                        if not round_robin_list:
                            break
                        rr_pos %= len(round_robin_list)
                        rr_iters = 0
                        continue
                rr_pos = (rr_pos + 1) % len(round_robin_list)
                rr_iters = 0
            else:
                local_max += 1

        return SynthesisReport(
            solved=False,
            benchmark_id=qb.getId(),
            method_name=qb.getMethodName(),
            solution_body="",
            full_python_source="",
            num_components=0,
            num_holes=0,
            num_completed_programs=cnt_fill_holes,
            num_sketches=cnt_sketches,
            time_get_path_ms=time_get_path,
            time_init_sketch_ms=time_init_sketch,
            time_fill_holes_ms=time_fill_holes,
            time_compile_ms=time_compile,
            time_run_test_ms=time_run_test,
            time_total_ms=TimeUtil.computeTime(start0, time.perf_counter_ns()),
            timed_out=False,
            coverage_summary=harvester.coverage.summary(),
            dedup_skipped=dedup_skipped,
            petri_places=n_places,
            petri_transitions=n_trans,
            distinct_obs_sigs=len(seen_obs_sigs),
        )

    @classmethod
    def main(cls, args: Sequence[str]) -> int:
        cli = Cli(args)
        cli.parse()
        cli.printOptions()
        fname = cli.getFilename()
        if not fname or not Path(fname).exists():
            print(f"Cannot find json file: {fname}")
            return 2
        qb = Benchmark.from_json_file(fname)
        if qb.getTestPath() and Path(qb.getTestPath()).exists():
            qb.setTestBody(Path(qb.getTestPath()).read_text(encoding="utf-8"))
        rep = cls.synthesize_benchmark(
            qb,
            modules=sorted(qb.getPackages()),
            round_robin=cli.getRoundRobin(),
            round_robin_range=cli.getRobinRange(),
            round_robin_iterations_limit=cli.getRobinLimit(),
            timeout_ms=float(cli.getTimeout()),
            solver_limit=cli.getSolverLimit(),
            verbose=cli.getVerbose(),
        )
        print("Solved:", rep.solved)
        if rep.solved:
            print("Solution:\n", rep.full_python_source)
        return 0 if rep.solved else 1
