"""Gate B Step 1 — Live Frozen-14B FiveModulePyramidMind Benchmark on mini_query_dsl (10 checks).

Runs on Colab L4 (http://127.0.0.1:18771) with all code verification executed inside
sandboxed Colab `tower-submit --quick-probe` containers (zero laptop test execution,
zero held-out assertion leakage into M1/M2/M3A/initial M3B synthesis).
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

THIS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
RESEARCH_DIR = THIS_DIR.parent
REPO_ROOT = RESEARCH_DIR.parent
DEPS_DIR = Path(
    os.environ.get(
        "GRAPHMODEL_DEPS_DIR",
        str(Path.home() / "VMs" / "vm_manager" / "mailbox" / "state" / "five_module_mind_runs"),
    )
)
TOWER_SUBMIT_BIN = os.environ.get(
    "TOWER_SUBMIT_BIN",
    str(Path.home() / "VMs" / "vm_manager" / "tower" / "tower-submit"),
)
TOWER_IMG = "localhost/sandbox-runner:latest"
RELAY_URL = os.environ.get("COLAB_RELAY_URL", "http://127.0.0.1:18771")

for _p in (str(REPO_ROOT), str(RESEARCH_DIR), str(DEPS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gradual_depth_coding_benchmark import GRADUAL_DEPTH_TASKS  # type: ignore[import-not-found]
from Research.functional_v1.report_table import (  # noqa: E402
    render_progress_table,
    row_from_task_results,
)
from Research.functional_v1.v1_orchestrator import GatedColabLatentClient  # noqa: E402
from Research.pyramid_graph_model import (  # noqa: E402
    FiveModulePyramidMind,
    TwoRCGBridge,
)


class _CountingBackendProxy:
    """Transparent proxy tracking live encode_batch / mix_batch / generate call telemetry."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.counts: Dict[str, int] = {
            "encode_batch_calls": 0,
            "encode_batch_items": 0,
            "mix_batch_calls": 0,
            "mix_batch_ops": 0,
            "generate_calls": 0,
            "generate_tokens_out": 0,
        }

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def encode_batch(self, items: List[Dict[str, Any]], **kwargs: Any) -> Any:
        self.counts["encode_batch_calls"] += 1
        self.counts["encode_batch_items"] += len(items or [])
        return self._inner.encode_batch(items, **kwargs)

    def mix_batch(self, ops: List[Dict[str, Any]], **kwargs: Any) -> Any:
        self.counts["mix_batch_calls"] += 1
        self.counts["mix_batch_ops"] += len(ops or [])
        return self._inner.mix_batch(ops, **kwargs)

    def generate(self, **kwargs: Any) -> Any:
        self.counts["generate_calls"] += 1
        out = self._inner.generate(**kwargs)
        if isinstance(out, dict):
            txt = str(out.get("text", "") or "")
            self.counts["generate_tokens_out"] += max(1, len(txt.split())) if txt else 0
        return out


def _safe_rel_path(path: Path) -> str:
    """Return path relative to REPO_ROOT if inside it, otherwise str(path)."""
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path)


def _sanitize_for_json(obj: Any) -> Any:
    """Replace home-directory paths with `<HOME>` so saved artifacts never leak host usernames."""
    home_str = str(Path.home())
    if isinstance(obj, str):
        return obj.replace(home_str, "<HOME>")
    if isinstance(obj, list):
        return [_sanitize_for_json(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    return obj


def _run_tower_quick_probe(script_text: str, job_name: str, timeout_s: int = 120) -> Tuple[int, str, str]:
    """Execute a sandboxed verification script via Colab `tower-submit`."""
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "-", job_name).strip("-")[:48] or "gate-b-probe"
    is_mech5 = safe_name.startswith("mech5-")
    if is_mech5 and timeout_s < 240:
        timeout_s = 240
    needs_repo_mount = any(
        tok in script_text
        for tok in ("Research.", "ported_solvers", "leaf_solver_witness_bridge", "/repo_research")
    )
    with tempfile.TemporaryDirectory(prefix="gate_b_tower_") as tmpdir:
        td = Path(tmpdir)
        (td / "run_probe.py").write_text(script_text, encoding="utf-8")
        if needs_repo_mount:
            import shutil
            res_dst = td / "Research"
            res_dst.mkdir(parents=True, exist_ok=True)
            (res_dst / "__init__.py").write_text("", encoding="utf-8")
            for sub_pkg in ("pyramid_graph_model", "ported_solvers", "proto_graph_model", "functional_v1"):
                host_pkg = RESEARCH_DIR / sub_pkg
                if host_pkg.is_dir():
                    shutil.copytree(
                        host_pkg,
                        res_dst / sub_pkg,
                        ignore=shutil.ignore_patterns("runs", "saved_*", "__pycache__", "*.pyc", ".git*"),
                    )
            for dep_py in DEPS_DIR.glob("*.py"):
                if dep_py.is_file():
                    shutil.copy2(dep_py, td / dep_py.name)
        cmd = [
            TOWER_SUBMIT_BIN,
            "--name",
            safe_name,
        ]
        if not is_mech5:
            cmd.append("--quick-probe")
        cmd.extend([
            "--rm",
            "-v",
            f"{tmpdir}:/work:ro",
            "-w",
            "/work",
            TOWER_IMG,
            "python3",
            "/work/run_probe.py",
        ])
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
            return proc.returncode, proc.stdout or "", proc.stderr or ""
        except subprocess.TimeoutExpired as exc:
            out_s = (exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))
            err_s = (exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or ""))
            return 124, out_s, f"{err_s}\n[TIMEOUT] tower-submit timed out after {timeout_s}s".strip()


def _make_smoke_node_check(symbol_name: str, kind_hint: str) -> Any:
    """Build a task-agnostic Colab tower-submit smoke check (AST + import + non-stub callable/subclass)."""

    def _check(eval_code: str, _isolated_code: Optional[str] = None) -> Tuple[bool, str]:
        code_json = json.dumps(eval_code)
        sym_json = json.dumps(symbol_name)
        kind_json = json.dumps(kind_hint)
        probe_script = f"""import ast, json
CODE = {code_json}
SYM = {sym_json}
KIND = {kind_json}

def _is_stub_stmt(stmt):
    if isinstance(stmt, ast.Pass):
        return True
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
        val = stmt.value.value
        if isinstance(val, str) or val is Ellipsis:
            return True
    if isinstance(stmt, ast.Return):
        if stmt.value is None:
            return True
        if isinstance(stmt.value, ast.Constant) and stmt.value.value is None:
            return True
    if isinstance(stmt, ast.Raise):
        exc = stmt.exc
        if isinstance(exc, ast.Name) and exc.id == "NotImplementedError":
            return True
        if isinstance(exc, ast.Call) and isinstance(exc.func, ast.Name) and exc.func.id == "NotImplementedError":
            return True
    return False

try:
    tree = ast.parse(CODE)
    ns = {{}}
    exec(compile(CODE, "<node_smoke>", "exec"), ns)
    if SYM not in ns:
        print("SMOKE_JSON:" + json.dumps({{"ok": False, "report": f"Missing symbol {{SYM}}"}}))
    else:
        obj = ns[SYM]
        if KIND == "exception":
            if not (isinstance(obj, type) and issubclass(obj, BaseException)):
                print("SMOKE_JSON:" + json.dumps({{"ok": False, "report": f"{{SYM}} must subclass BaseException"}}))
            else:
                try:
                    raise obj("smoke")
                except BaseException:
                    print("SMOKE_JSON:" + json.dumps({{"ok": True, "report": f"{{SYM}} BaseException subclass smoke ok"}}))
        else:
            fn_defs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == SYM]
            if not callable(obj):
                ok = False
                rep = f"{{SYM}} is not callable"
            elif fn_defs and all(_is_stub_stmt(s) for s in fn_defs[-1].body):
                ok = False
                rep = f"{{SYM}} is an unimplemented stub"
            else:
                ok = True
                rep = f"{{SYM}} structural callable smoke ok"
            print("SMOKE_JSON:" + json.dumps({{"ok": ok, "report": rep}}))
except Exception as exc:
    print("SMOKE_JSON:" + json.dumps({{"ok": False, "report": f"{{type(exc).__name__}}: {{exc}}"}}))
"""
        rc, out, err = _run_tower_quick_probe(probe_script, f"gateb-smoke-{symbol_name}")
        combined = out + "\n" + err
        for ln in reversed(combined.splitlines()):
            if "SMOKE_JSON:" in ln:
                raw = ln.split("SMOKE_JSON:", 1)[1].strip()
                data = json.loads(raw)
                return bool(data.get("ok")), str(data.get("report", ""))
        return False, f"Tower smoke failed (rc={rc}): {combined[-400:]}"

    return _check


def _eval_full_task_on_tower(
    candidate_code: str,
    tower_test_runner: str,
    job_name: str = "gateb-mini-query-dsl",
) -> Tuple[bool, str, Dict[str, Any]]:
    """Evaluate assembled module against all 10 mini_query_dsl checks inside Colab tower-submit."""
    runner_script = tower_test_runner.replace("__CANDIDATE_JSON__", json.dumps(candidate_code))
    rc, out, err = _run_tower_quick_probe(runner_script, job_name, timeout_s=60)
    combined = out + "\n" + err
    for ln in reversed(combined.splitlines()):
        if "TOWER_VERIFY_JSON_BEGIN:" in ln:
            payload_str = ln.split("TOWER_VERIFY_JSON_BEGIN:", 1)[1].strip()
            if "TOWER_VERIFY_JSON_END" in payload_str:
                payload_str = payload_str.split("TOWER_VERIFY_JSON_END", 1)[0].strip()
            parsed, _ = json.JSONDecoder().raw_decode(payload_str)
            parsed["tower_rc"] = int(rc)
            if err.strip():
                parsed["tower_stderr"] = err.strip()[-1500:]
            passed = bool(parsed.get("passed"))
            report = str(parsed.get("report") or f"{parsed.get('pass_count', 0)}/{parsed.get('total_count', 10)} PASS")
            return passed, report, parsed
    fallback = {
        "passed": False,
        "pass_count": 0,
        "total_count": 10,
        "passed_tests": [],
        "failed_tests": [],
        "tower_rc": int(rc),
        "tower_stderr": err.strip()[-1500:],
        "report": f"Tower runner produced no JSON (rc={rc}): {combined[-500:]}",
    }
    return False, fallback["report"], fallback


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Gate B Step 1 mini_query_dsl L4 benchmark")
    parser.add_argument(
        "--out-subdir",
        default="gate_b_mini_query_dsl_l4_v1",
        help="Subdirectory under runs/ for outputs (preserves prior runs)",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Explicit output directory path (overrides --out-subdir when set)",
    )
    parser.add_argument(
        "--clear-server-latents",
        action="store_true",
        help="POST /v1/admin/clear_latents before running so L4 starts with clean VRAM",
    )
    parser.add_argument(
        "--resume-from-stage",
        choices=["m1_input", "m2_coord", "m3a_pass1", "m3a_pass2", "waves"],
        default=None,
        help="Resume from a saved stage checkpoint inside runs/<out-subdir>/stages",
    )
    parser.add_argument(
        "--reuse-all-saved-waves",
        action="store_true",
        help="When resuming at waves, reload all saved stage_04_wave_*.json files including passed=False without re-running",
    )
    parser.add_argument(
        "--stop-after",
        choices=["m1_input", "m2_coord", "m3a", "full"],
        default="full",
        help="Stop after M1, M2, M3A (Checkpoint A), or run the full pipeline + blind grading",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    t0 = time.perf_counter()
    run_dir = Path(args.out_dir) if args.out_dir else (THIS_DIR / "runs" / str(args.out_subdir))
    run_dir.mkdir(parents=True, exist_ok=True)
    live_progress_path = run_dir / "live_progress.json"
    summary_path = run_dir / "summary.json"
    task = next(t for t in GRADUAL_DEPTH_TASKS if t.task_id == "mini_query_dsl")
    spec_sha256 = hashlib.sha256(task.task_spec.encode("utf-8")).hexdigest()
    plan_dir = run_dir / "rcg1" / task.task_id / "Planning"
    if args.resume_from_stage not in ("m3a_pass2", "waves") and plan_dir.exists():
        import shutil
        shutil.rmtree(plan_dir)

    ep_path = DEPS_DIR / "colab_endpoint.json"
    ep = json.loads(ep_path.read_text(encoding="utf-8"))
    if args.clear_server_latents:
        headers = {"Content-Type": "application/json"}
        if ep.get("token"):
            headers["Authorization"] = f"Bearer {ep['token']}"
        req = urllib.request.Request(f"{RELAY_URL}/v1/admin/clear_latents", data=b"{}", headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=15) as clr_resp:
            clr_resp.read()
    with urllib.request.urlopen(f"{RELAY_URL}/health", timeout=10) as resp:
        health = json.loads(resp.read().decode("utf-8"))
    model_name = str(ep.get("model_name") or health.get("model") or "Qwen/Qwen2.5-Coder-14B-Instruct")

    raw_backend = GatedColabLatentClient(
        api_url=RELAY_URL,
        api_key=ep.get("token"),
        model_name=model_name,
        vault_dir=run_dir / "vault",
        timeout_s=180,
    )
    backend = _CountingBackendProxy(raw_backend)
    bridge = TwoRCGBridge(archive_root=run_dir / "rcg1" / task.task_id, vault_dir=run_dir / "bridge_vault")
    mind = FiveModulePyramidMind(backend=backend, bridge=bridge)

    progress_events: List[Dict[str, Any]] = []

    def _progress(stage: str, payload: Dict[str, Any]) -> None:
        ev = {
            "t_rel_s": round(time.perf_counter() - t0, 2),
            "stage": stage,
            "payload": _sanitize_for_json(payload),
            "llm_counts": dict(backend.counts),
        }
        progress_events.append(ev)
        live_progress_path.write_text(
            json.dumps({"task_id": task.task_id, "events": progress_events}, indent=2),
            encoding="utf-8",
        )
        print(f"[GATE_B +{ev['t_rel_s']}s] {stage}: {json.dumps(ev['payload'])}", flush=True)

    stages_dir = run_dir / "stages"
    stages_dir.mkdir(parents=True, exist_ok=True)
    run_sig_params = inspect.signature(mind.run).parameters
    res: Any = None
    m1_fallback_res: Any = None
    ont_fallback_res: Any = None

    if args.stop_after != "full" and "stop_after" not in run_sig_params:
        m1_fallback_res = mind.m1.analyze(task.task_spec, backend, bridge)
        svc_pyr = m1_fallback_res["core_results"]["service"]
        _progress(
            "m1_done",
            {
                "apex_latent_id": str(getattr(getattr(svc_pyr, "apex_handle", None), "latent_id", "") or ""),
                "leaf_count": len(getattr(svc_pyr, "leaf_handles", None) or []),
                "resumed": bool(m1_fallback_res.get("cache_hit")),
            },
        )
        if args.stop_after in ("m2_coord", "m3a"):
            m2_dispatch = mind.m2.plan_and_dispatch(m1_fallback_res, ["coder_liaison", "lab_liaison"], backend)
            _progress("m2_done", {"chronology_gate_g": m2_dispatch.get("chronology_gate_g")})
        if args.stop_after == "m3a":
            ont_fallback_res = mind.m3a.run(
                task_name=task.task_id,
                spec_text=task.task_spec,
                required_symbols=task.required_symbols,
                m1_pyramid_input=svc_pyr,
                planplan_dir=plan_dir,
                stage_checkpoint_dir=stages_dir,
                resume_from_pass1=(args.resume_from_stage == "m3a_pass1"),
            )
            _progress(
                "m3a_done",
                {
                    "final_total_nodes": ont_fallback_res.stats.final_total_nodes,
                    "final_leaf_nodes": ont_fallback_res.stats.final_leaf_nodes,
                    "waves": len(ont_fallback_res.waves_bottom_up),
                },
            )
    else:
        run_kwargs: Dict[str, Any] = {
            "root_name": task.task_id,
            "required_symbols": task.required_symbols,
            "node_checks_map": {},
            "root_checks_fn": None,
            "planplan_out_dir": plan_dir,
            "progress_callback": _progress,
            "allow_partial_delivery": True,
            "stage_checkpoint_dir": stages_dir,
            "resume_from_stage": args.resume_from_stage,
            "reuse_saved_failed_waves": bool(args.reuse_all_saved_waves),
            "leaf_probe_runner": None,
        }
        if "run_dir" in run_sig_params:
            run_kwargs["run_dir"] = run_dir
        if "stop_after" in run_sig_params:
            run_kwargs["stop_after"] = args.stop_after
        res = mind.run(task.task_spec, **run_kwargs)

    # Persist stage logistics bus transcripts & stage overviews when available.
    bus = (getattr(res, "logistics_bus", None) if res is not None else None) or getattr(mind, "logistics_bus", None)
    if bus is not None:
        if hasattr(bus, "export_messages"):
            try:
                (run_dir / "stage_messages.json").write_text(
                    json.dumps(_sanitize_for_json(bus.export_messages()), indent=2),
                    encoding="utf-8",
                )
            except Exception:
                pass
        transcript_path = run_dir / "stage_messages_transcript.md"
        if hasattr(bus, "write_transcript"):
            try:
                bus.write_transcript(transcript_path)
            except Exception:
                pass
        elif hasattr(bus, "render_plain_transcript"):
            try:
                transcript_path.write_text(
                    _sanitize_for_json(str(bus.render_plain_transcript() or "")),
                    encoding="utf-8",
                )
            except Exception:
                pass

    m1_src = (getattr(res, "m1_result", None) if res is not None else None) or m1_fallback_res
    if m1_src is None and (stages_dir / "stage_01_m1.json").is_file():
        try:
            m1_src = json.loads((stages_dir / "stage_01_m1.json").read_text(encoding="utf-8"))
        except Exception:
            m1_src = None

    m1_overview_fields: Dict[str, Any] = {}
    if isinstance(m1_src, dict):
        svc = (m1_src.get("core_results") or {}).get("service")
        sections = list(getattr(svc, "sections", None) or m1_src.get("sections") or [])
        m1_overview_fields = {
            "cache_hit": bool(m1_src.get("cache_hit", False)),
            "sections_count": len(sections),
            "basis": str(getattr(svc, "basis", None) or m1_src.get("basis") or "2d"),
            "local_depth_used": int(getattr(svc, "local_depth_used", None) or m1_src.get("local_depth_used", 0) or 0),
            "global_depth_used": int(getattr(svc, "global_depth_used", None) or m1_src.get("global_depth_used", 0) or 0),
            "scan": m1_src.get("scan", {}),
        }
        for key in (
            "overview",
            "concepts",
            "extracted_concepts",
            "certainty_7axis",
            "seven_axis_certainty",
            "input_certainty",
            "prompt_preservation",
        ):
            if key in m1_src:
                m1_overview_fields[key] = m1_src[key]

    m1_overview_doc = _sanitize_for_json(
        {
            "task_id": task.task_id,
            "task_prompt_length_chars": len(task.task_spec),
            "task_prompt_length_lines": len(task.task_spec.splitlines()),
            "task_prompt_sha256": spec_sha256,
            "m1_result": m1_overview_fields,
        }
    )
    (run_dir / "stage_01_m1_overview.json").write_text(
        json.dumps(m1_overview_doc, indent=2), encoding="utf-8"
    )

    ont_res = (getattr(res, "ontology_result", None) if res is not None else None) or ont_fallback_res
    m3a_plan_stats: Dict[str, Any] = {
        "total_nodes_count": 0,
        "non_blank_contracts_count": 0,
        "non_blank_signatures_count": 0,
    }
    if ont_res is not None:
        planned_nodes = [
            {
                "node_id": nid,
                "name": str(getattr(n, "name", "") or ""),
                "kind": str(getattr(n, "kind", "") or ""),
                "level": int(getattr(n, "level", 0) or 0),
                "in_file": bool(getattr(n, "in_file", False)),
                "signature": str(getattr(n, "signature", "") or ""),
                "inputs": list(getattr(n, "inputs", None) or []),
                "outputs": list(getattr(n, "outputs", None) or []),
                "dependencies": list(getattr(n, "dependencies", None) or []),
                "co_node_contracts": dict(getattr(n, "co_node_contracts", None) or {}),
                "summary": str(getattr(n, "summary", "") or ""),
                "sub_node_ids": list(getattr(n, "sub_node_ids", None) or []),
            }
            for nid, n in ont_res.nodes.items()
        ]
        non_blank_sigs = sum(1 for item in planned_nodes if bool(item["signature"].strip()))
        non_blank_contracts = sum(
            1
            for item in planned_nodes
            if (
                bool(item["signature"].strip())
                or bool(item["co_node_contracts"])
                or (bool(item["inputs"]) and bool(item["outputs"]))
            )
        )
        m3a_plan_stats = {
            "total_nodes_count": len(planned_nodes),
            "non_blank_contracts_count": non_blank_contracts,
            "non_blank_signatures_count": non_blank_sigs,
        }
        m3a_plan_doc = _sanitize_for_json(
            {
                "task_id": task.task_id,
                "root_id": getattr(ont_res, "root_id", ""),
                **m3a_plan_stats,
                "nodes": planned_nodes,
            }
        )
        (run_dir / "stage_03_m3a_plan.json").write_text(
            json.dumps(m3a_plan_doc, indent=2), encoding="utf-8"
        )

    plan_sh = Path.home() / "VMs" / "vm_manager" / "mailbox" / "agent_memory_framework" / "plan.sh"
    plan_check = {"available": False, "check_rc": None, "hygiene_rc": None, "output": ""}
    if plan_sh.is_file() and plan_dir.exists():
        chk = subprocess.run(["bash", str(plan_sh), "check", str(plan_dir), "--strict"], capture_output=True, text=True)
        hyg = subprocess.run(["bash", str(plan_sh), "hygiene", str(plan_dir), "--strict"], capture_output=True, text=True)
        plan_check = {
            "available": True,
            "check_rc": chk.returncode,
            "hygiene_rc": hyg.returncode,
            "output": _sanitize_for_json((chk.stdout + chk.stderr + "\n" + hyg.stdout + hyg.stderr).strip()),
        }

    if args.stop_after != "full":
        ckpt_summary = _sanitize_for_json(
            {
                "task_id": task.task_id,
                "stop_after": args.stop_after,
                "model": model_name,
                "wall_time_s": round(time.perf_counter() - t0, 2),
                "llm_call_breakdown": dict(backend.counts),
                "m1_prompt_preservation": {
                    "prompt_length_chars": len(task.task_spec),
                    "prompt_length_lines": len(task.task_spec.splitlines()),
                    "prompt_sha256": spec_sha256,
                    **m1_overview_fields,
                },
                "m3a_contract_completeness": m3a_plan_stats,
                "plan_dir": str(plan_dir),
                "plan_check_strict": plan_check,
            }
        )
        ckpt_path = run_dir / "checkpoint_a_summary.json"
        ckpt_path.write_text(json.dumps(ckpt_summary, indent=2), encoding="utf-8")
        print("\n=== GATE B CHECKPOINT A SUMMARY ===")
        print(
            f"stop_after={args.stop_after} wall={ckpt_summary['wall_time_s']}s "
            f"nodes={m3a_plan_stats['total_nodes_count']} "
            f"contracts={m3a_plan_stats['non_blank_contracts_count']} "
            f"plan_check_rc={plan_check['check_rc']}"
        )
        print(f"Checkpoint A summary saved to: {_safe_rel_path(ckpt_path)}")
        return

    # Save assembled module artifact strictly after mind.run(...) completes, then run post-hoc Tower grading.
    assembled_path = run_dir / "assembled_code.py"
    assembled_path.write_text(str(res.assembled_code or ""), encoding="utf-8")

    # Final authoritative blind Tower evaluation on res.assembled_code (post-hoc only).
    final_ok, final_report, final_eval = _eval_full_task_on_tower(
        res.assembled_code,
        task.tower_test_runner,
        job_name="gateb-mini-query-final",
    )

    pass_count = int(final_eval.get("pass_count", 0))
    total_count = int(final_eval.get("total_count", 10))
    passed_tests = list(final_eval.get("passed_tests") or [])
    failed_tests = list(final_eval.get("failed_tests") or [])
    fail_detail_by_test: Dict[str, str] = {}
    failure_tracebacks: List[str] = []
    for rep_ln in str(final_report or "").splitlines():
        st = rep_ln.strip()
        if st.startswith("FAIL ") and ":" in st:
            t_nm = st[5:].split(":", 1)[0].strip()
            fail_detail_by_test[t_nm] = st
            failure_tracebacks.append(st)
        elif any(tok in st for tok in ("STRUCTURAL_ERROR:", "Traceback", "Error:")):
            failure_tracebacks.append(st)
    if final_eval.get("tower_stderr"):
        failure_tracebacks.append(f"TOWER_STDERR: {final_eval['tower_stderr']}")
    per_test_results: Dict[str, Dict[str, str]] = {}
    for t_nm in passed_tests:
        per_test_results[t_nm] = {"status": "PASS", "detail": "passed"}
    for t_nm in failed_tests:
        per_test_results[t_nm] = {
            "status": "FAIL",
            "detail": fail_detail_by_test.get(t_nm, "failed"),
        }
    depth_breakdown = {
        tier: {
            "passed": [t for t in tnames if t in passed_tests],
            "failed": [t for t in tnames if t in failed_tests],
        }
        for tier, tnames in task.depth_tier_tests.items()
    }

    row = row_from_task_results(
        "Gate B Step 1 (Frozen 14B + FiveModuleMind)",
        [{"heldout_passed": pass_count, "heldout_total": total_count}],
    )
    scoreboard_md = render_progress_table([row])

    ont_stats = res.ontology_result.stats
    summary = {
        "task_id": task.task_id,
        "task_spec_sha256": spec_sha256,
        "model": model_name,
        "resume_from_stage": args.resume_from_stage,
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "root_verified": bool(res.root_verified),
        "final_tower_passed": bool(final_ok),
        "pass_count": pass_count,
        "total_count": total_count,
        "passed_tests": passed_tests,
        "failed_tests": failed_tests,
        "per_test_results": per_test_results,
        "failure_tracebacks": failure_tracebacks,
        "depth_tier_breakdown": depth_breakdown,
        "final_report": final_report,
        "monolithic_debug_calls": int(res.monolithic_debug_calls),
        "m5_delivered": bool(getattr(res, "m5_delivered", res.m5_package is not None)),
        "m5_delivery_status": str(getattr(res, "m5_delivery_status", "") or ""),
        "m5_report_json_path": _safe_rel_path(Path(res.m5_report_json_path)) if getattr(res, "m5_report_json_path", None) else None,
        "m5_report_md_path": _safe_rel_path(Path(res.m5_report_md_path)) if getattr(res, "m5_report_md_path", None) else None,
        "m5_boundary_audit": dict(getattr(res, "m5_boundary_audit", None) or {}),
        "general_lab_summary": dict(getattr(res, "general_lab_summary", None) or {}),
        "assembled_code_path": _safe_rel_path(assembled_path),
        "ontology_stats": {
            "levels_reached": ont_stats.levels_reached,
            "pass1_draft_nodes": ont_stats.pass1_draft_nodes,
            "pass1_dense_subpyramids_spawned": ont_stats.pass1_dense_subpyramids_spawned,
            "pass2_collapsed_merges": ont_stats.pass2_collapsed_merges,
            "pass2_conode_links_aligned": ont_stats.pass2_conode_links_aligned,
            "final_total_nodes": ont_stats.final_total_nodes,
            "final_leaf_nodes": ont_stats.final_leaf_nodes,
            "final_non_leaf_nodes": ont_stats.final_non_leaf_nodes,
            "nodes": [
                {
                    "node_id": nid,
                    "name": n.name,
                    "kind": n.kind,
                    "level": n.level,
                    "in_file": n.in_file,
                    "signature": n.signature,
                    "sub_node_ids": n.sub_node_ids,
                }
                for nid, n in res.ontology_result.nodes.items()
            ],
        },
        "node_outcomes": {
            nid: {
                "symbol_name": o.symbol_name,
                "passed": o.passed,
                "repair_rounds_used": o.repair_rounds_used,
                "focal_3d_escalations": o.focal_3d_escalations,
                "copy_inertia_strikes": o.copy_inertia_strikes,
                "resplit_requested": o.resplit_requested,
                "lines": len(o.code.splitlines()),
                "certainty_u": o.certainty_u,
            }
            for nid, o in res.node_outcomes.items()
        },
        "llm_call_breakdown": dict(backend.counts),
        "plan_check_strict": plan_check,
        "scoreboard_markdown": scoreboard_md,
        "assembled_code": res.assembled_code,
    }
    summary_clean = _sanitize_for_json(summary)
    summary_path.write_text(json.dumps(summary_clean, indent=2), encoding="utf-8")

    print("\n=== GATE B STEP 1 RESULT ===")
    print(f"Score: {pass_count}/{total_count} (wall={summary['wall_time_s']}s, mono_dbg={res.monolithic_debug_calls})")
    print(scoreboard_md)
    print(f"Summary saved to: {_safe_rel_path(summary_path)}")


if __name__ == "__main__":
    main()
