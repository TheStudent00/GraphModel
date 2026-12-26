# SyPet Python Port — 1-to-1 Upstream Source Provenance

- **Upstream Repository:** `https://github.com/utopia-group/sypet`
- **Pinned Upstream Commit:** `82cbf47` (`Research/upstream_solvers/sypet/`)
- **Total Upstream Java Source Files:** `43` (`8,191` lines) — **43 of 43 translated 1-to-1**
- **Python Target Completeness Audit:** Adapted `PseudoCoup_v4/pseudocoup/ingress/coverage.py` (`CoverageRecorder`) into `python_reflection.py` (`PseudoCoupCoverageRecorder`) so every Python callable construct in scope is partitioned into `handled`, `dropped` (with explicit reason), or `unvisited` (zero silent drops).

## Complete 43-File 1-to-1 Translation Map

| # | Upstream Java File (`src/edu/utexas/sypet/...`) | Lines | Translated Python File (`sypet_py/...`) | Notes / Platform Adaptations |
| ---: | --- | ---: | --- | --- |
| 1 | `Cli.java` | 154 | `cli.py` | Apache Commons CLI -> stdlib `argparse`; identical flags & defaults |
| 2 | `Experiment.java` | 388 | `experiment.py` | Exact round-robin + sequential iterative-deepening PetriNet -> PathFinder -> Sketcher -> Test loop; Java Soot/Gson -> `SootUtil.process_python_scope` + `Benchmark.from_json_file` |
| 3 | `SypetEnv.java` | 22 | `sypet_env.py` | Direct 1:1 port |
| 4 | `synthesis/PathFinder.java` | 163 | `synthesis/path_finder.py` | Direct 1:1 port (`isHyper`, `get()`, `blockPath()` integration) |
| 5 | `synthesis/Sketcher.java` | 325 | `synthesis/sketcher.py` | Direct 1:1 port (`initSketch`, `fillHoles`, hole/DefVar matrix, `llTransitions`, `BinTransitions`, `_sdk`, `_upper`, Python + Java codegen) |
| 6 | `synthesis/SketchSolver.java` | 208 | `synthesis/sketch_solver.py` | Direct 1:1 port (row `addExactly(1)`, column primitive `addExactly(1)` / non-primitive `addAtLeast(1)`, `blockLastSketch`) backed by `Z3PBSolver` |
| 7 | `synthesis/SyPetService.java` | 384 | `synthesis/sypet_service.py` | Direct 1:1 port (`python_sdk_graph.json` mirroring `JDK.json`, `doQuery`, `buildPetri`, `addToPetriNet`) |
| 8 | `synthesis/SynthesisService.java` | 409 | `synthesis/synthesis_service.py` | Direct 1:1 port (all 3 `typeConversion` overloads, 1D/2D container loops, `querySAT`, `nextSolution`) |
| 9 | `synthesis/SypetTestUtil.java` | 246 | `synthesis/sypet_test_util.py` | Java `JavaCompiler`/`URLClassLoader` -> Python `ast.parse`/`compile`/`exec` + `test_cases`/`test_callable`; identical timing API |
| 10 | `synthesis/sat4j/Variable.java` | 44 | `synthesis/sat4j/variable.py` | Direct 1:1 port |
| 11 | `synthesis/sat4j/PlaceVar.java` | 61 | `synthesis/sat4j/place_var.py` | Direct 1:1 port |
| 12 | `synthesis/sat4j/FunctionVar.java` | 50 | `synthesis/sat4j/function_var.py` | Direct 1:1 port |
| 13 | `synthesis/sat4j/Constraint.java` | 156 | `synthesis/sat4j/constraint.py` | Direct 1:1 port (`ConstraintType`, `EncodingType`, PB literals & coefficients) |
| 14 | `synthesis/sat4j/Encoding.java` | 82 | `synthesis/sat4j/encoding.py` | Direct 1:1 abstract base port |
| 15 | `synthesis/sat4j/PetrinetEncoding.java` | 1,244 | `synthesis/sat4j/petrinet_encoding.py` | Direct 1:1 port (Isil's theorem `maxToken`, `eq_fv` equivalence vars, `createVoidConstraint`, init/goal/one-transition/firing/self-loop/precondition/overflow/frame axioms, all 5 `Option` objectives, `domainHeuristics`, `saveModel`, `blockPath`) |
| 16 | `synthesis/sat4j/Solver.java` | 371 | `synthesis/sat4j/solver.py` | Direct 1:1 port (`MAX_ITERATIONS` iterative PB optimization, `assumption_var`, `voidBlocker` `unsatExplanation` relaxation `k=0->1->2`, `getOptimum`) backed by `Z3PBSolver` |
| 17 | `synthesis/model/Benchmark.java` | 142 | `synthesis/model/benchmark.py` | Direct 1:1 port + Python `test_cases`/`exec_namespace`/`test_callable` |
| 18 | `synthesis/model/BinTree.java` | 63 | `synthesis/model/bin_tree.py` | Direct 1:1 port |
| 19 | `synthesis/model/Config.java` | 39 | `synthesis/model/config.py` | Direct 1:1 port |
| 20 | `synthesis/model/DefVar.java` | 63 | `synthesis/model/def_var.py` | Direct 1:1 port |
| 21 | `synthesis/model/DefVarFactory.java` | 51 | `synthesis/model/def_var.py` | Direct 1:1 port |
| 22 | `synthesis/model/Hole.java` | 58 | `synthesis/model/hole.py` | Direct 1:1 port |
| 23 | `synthesis/model/HoleFactory.java` | 38 | `synthesis/model/hole.py` | Direct 1:1 port |
| 24 | `synthesis/model/JEdge.java` | 58 | `synthesis/model/jgraph.py` | Direct 1:1 port |
| 25 | `synthesis/model/JGraph.java` | 320 | `synthesis/model/jgraph.py` | Direct 1:1 port (`addEdge`, `backwardReach`, `backwardReach2`, `isReachable`, `Dijkstra`, `buildDependency`, `upperCastSet`) |
| 26 | `synthesis/model/JNode.java` | 91 | `synthesis/model/jgraph.py` | Direct 1:1 port |
| 27 | `synthesis/model/Pair.java` | 60 | `synthesis/model/tuples.py` | Direct 1:1 port |
| 28 | `synthesis/model/Pent.java` | 84 | `synthesis/model/tuples.py` | Direct 1:1 port |
| 29 | `synthesis/model/Quad.java` | 84 | `synthesis/model/tuples.py` | Direct 1:1 port |
| 30 | `synthesis/model/Trio.java` | 76 | `synthesis/model/tuples.py` | Direct 1:1 port |
| 31 | `synthesis/model/ReachabilityGraph.java` | 663 | `synthesis/model/reachability_graph.py` | Direct 1:1 port (`K`-bounded coverability/reachability, `checkCover`, `toReachabilityLTS`, `toCoverabilityLTS`, `allPaths`, `isReachable`, `shortestPath`, `partialOrderReduce`) |
| 32 | `synthesis/model/ReachabilityGraphEdge.java` | 78 | `synthesis/model/reachability_graph.py` | Direct 1:1 port |
| 33 | `synthesis/model/ReachabilityGraphEdgesIterator.java` | 73 | `synthesis/model/reachability_graph.py` | Direct 1:1 port |
| 34 | `synthesis/model/ReachabilityGraphNode.java` | 180 | `synthesis/model/reachability_graph.py` | Direct 1:1 port |
| 35 | `synthesis/model/SigWrapper.java` | 88 | `synthesis/model/sig_wrapper.py` | Direct 1:1 port |
| 36 | `synthesis/model/Statement.java` | 292 | `synthesis/model/statement.py` | Direct 1:1 port (both `target_lang="python"` and `target_lang="java"` codegen) |
| 37 | `synthesis/model/StatementHyper.java` | 209 | `synthesis/model/statement.py` | Direct 1:1 port (both `target_lang="python"` and `target_lang="java"` codegen) |
| 38 | `synthesis/model/StmtFactory.java` | 54 | `synthesis/model/statement.py` | Direct 1:1 port |
| 39 | `synthesis/model/Variable.java` | 77 | `synthesis/model/variable.py` | Direct 1:1 port |
| 40 | `synthesis/model/VariableFactory.java` | 42 | `synthesis/model/variable.py` | Direct 1:1 port |
| 41 | `util/SootUtil.java` | 608 | `util/soot_util.py` + `python_reflection.py` | Direct 1:1 port (`sumTokens4Type`, `getClones`, `createPlace`, `isLinkedlist`, `isBinaryTree`, `getCompactGraph`, `handlePolymorphism`, etc.); Java Soot JAR reflection replaced by `PythonReflectionHarvester` + `PseudoCoupCoverageRecorder`; removed arbitrary `>4` parameter cap (`max_param_count=None` by default) |
| 42 | `util/SynthUtil.java` | 263 | `util/synth_util.py` | Direct 1:1 port + Python container/builtin compatibility |
| 43 | `util/TimeUtil.java` | 30 | `util/time_util.py` | Direct 1:1 port |

## Replaced Java External Dependencies (Explicitly Scoped)

| Upstream Java Library | Python Replacement |
| --- | --- |
| `uniol.apt.adt.pn.*` & `uniol.apt.adt.ts.*` | `apt_pn.py` (`PetriNet`, `Place`, `Transition`, `Flow`, `Marking`, `TransitionSystem`) |
| `org.sat4j.pb.IPBSolver` (`OptToPBSATAdapter`) | `synthesis/sat4j/pb_backend.py` (`Z3PBSolver` backed by Z3 5.1.0 `PbEq`/`PbGe`/`PbLe`, CNF clauses, assumptions, `unsat_core`) |
| `edu.utexas.hunter.model.*` | `hunter_model.py` (`CustomType`, `CustomMethod`, `CustomField`, `DbItem`) |
| `soot.*` (JAR bytecode loader) | `python_reflection.py` (`PythonReflectionHarvester` using `inspect`, `get_type_hints`, MRO inheritance, live sample probing, and `PseudoCoupCoverageRecorder`) |
| `javax.tools.JavaCompiler` / `URLClassLoader` | `synthesis/sypet_test_util.py` (`ast.parse` + `compile` + isolated `exec` + strict Python type matching & canonical observational signatures) |
| `synthesis/JDK.json` & `CONFIG.json` | `python_sdk_graph.json` & `config.json` |

## Operational Python-Target Additions (Preserving 1:1 Upstream Defaults)

| File | Purpose |
| --- | --- |
| `python_solver_api.py` | Uniform standalone entrypoint `solve_python_task(task_spec, timeout_s=...)` with JSON `__type__` decoding, 1-hop context & enclosing-module non-target reflection, `allow_unused_inputs=True`, observational/AST dedup, and `PseudoCoupCoverageRecorder` audit |
| `test_sypet_operational.py` | Operational readiness tests (unused optional params, 1-hop regex/helper/constant/import reflection, `*args`/defaults, strict `bool != int` & multi-type matching, zero-gold-leakage guard) |
| `run_standalone_30.py` | Pure zero-LLM standalone 30-task open-source Cloud Tower benchmark runner (`ProcessPoolExecutor`, strict train/heldout separation, locked 6-column `report_table.py` output) |
