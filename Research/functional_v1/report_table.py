"""Locked 6-column fixed-header progress table formatter for Functional v1 runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

LOCKED_HEADERS: List[str] = [
    "[[Run::Experiment version or baseline name]]",
    "[[N::Total tasks evaluated in this run, or completed of total while running]]",
    "[[Pass %::Percentage of all locked unseen test cases passed across all tasks]]",
    "[[Full::Number of tasks passing every locked unseen test]]",
    "[[Part::Number of tasks passing some, but not all, locked unseen tests]]",
    "[[Zero::Number of tasks passing zero locked unseen tests]]",
]


def row_from_task_results(
    run_name: str,
    task_records: Sequence[Dict[str, Any]],
    result_key: Optional[str] = None,
    target_total: Optional[int] = None,
) -> Dict[str, Any]:
    """Build one standardized progress row from per-task evaluation records."""
    completed = len(task_records)
    ho_passed = 0
    ho_total = 0
    full = 0
    part = 0
    zero = 0

    for rec in task_records:
        res = rec[result_key] if (result_key is not None and result_key in rec) else rec
        p = int(res.get("heldout_passed", 0))
        t = int(res.get("heldout_total", 0))
        ho_passed += p
        ho_total += t
        if t > 0 and p == t:
            full += 1
        elif p == 0:
            zero += 1
        else:
            part += 1

    assert full + part + zero == completed, (
        f"Task bucket sum mismatch for {run_name}: {full}+{part}+{zero} != {completed}"
    )

    n_label = (
        f"{completed} of {target_total}"
        if (target_total is not None and completed < target_total)
        else str(completed)
    )
    pass_pct = round(100.0 * ho_passed / max(1, ho_total), 1) if ho_total > 0 else 0.0

    return {
        "run": str(run_name),
        "n": n_label,
        "pass_pct": f"{pass_pct:.1f}%",
        "full": full,
        "part": part,
        "zero": zero,
        "_meta": {
            "completed": completed,
            "target_total": target_total if target_total is not None else completed,
            "heldout_passed": ho_passed,
            "heldout_total": ho_total,
        },
    }


def check_run_integrity(
    summary: Dict[str, Any],
    result_key: Optional[str] = None,
    require_healthy_pools: bool = False,
    min_healthy_pool_size: int = 50,
) -> List[str]:
    """Run automated out-of-table integrity and pool-health assertions; returns alert strings."""
    alerts: List[str] = []
    if summary.get("all_verifier_pools_disjoint_from_heldout") is False:
        alerts.append("INTEGRITY ALERT: verifier pool overlapped locked unseen held-out tests.")
    if summary.get("all_reload_encode_calls_zero") is False:
        alerts.append("INTEGRITY ALERT: non-zero reload encode calls detected (cache violation).")

    tasks = summary.get("tasks") or []
    if require_healthy_pools and tasks:
        collapsed: List[str] = []
        for rec in tasks:
            res = rec[result_key] if (result_key is not None and result_key in rec) else rec
            if "verifier_pool_size" in res and int(res["verifier_pool_size"]) < min_healthy_pool_size:
                collapsed.append(str(rec.get("fn_id", "unknown")))
        if collapsed:
            alerts.append(
                f"POOL ALERT: {len(collapsed)} task(s) collapsed below {min_healthy_pool_size} cases "
                f"({', '.join(collapsed[:8])}{'...' if len(collapsed) > 8 else ''})."
            )
    return alerts


def render_progress_table(
    rows: Sequence[Dict[str, Any]],
    alerts: Optional[Sequence[str]] = None,
) -> str:
    """Render the exact locked 6-column Markdown table plus optional out-of-table loud alerts."""
    lines: List[str] = [
        "| " + " | ".join(LOCKED_HEADERS) + " |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['run']} | {r['n']} | {r['pass_pct']} | {r['full']} | {r['part']} | {r['zero']} |"
        )
    table_md = "\n".join(lines)
    if alerts:
        alert_block = "\n".join(f"WARNING: {a}" for a in alerts)
        return f"{table_md}\n\n{alert_block}"
    return table_md


def render_sweep_summary(
    summary_path: str | Path,
    include_vanilla: bool = True,
    run_label: Optional[str] = None,
    result_key: str = "v1_4",
    require_healthy_pools: bool = False,
) -> str:
    """Load a sweep_summary.json and render its locked 6-column progress table."""
    data = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    tasks = list(data.get("tasks") or [])
    target_total = int(data.get("target_tasks") or len(tasks))
    rows: List[Dict[str, Any]] = []
    if include_vanilla and tasks and "vanilla_14b" in tasks[0]:
        rows.append(
            row_from_task_results(
                f"Vanilla 14B ({run_label or data.get('benchmark', 'set')})",
                tasks,
                result_key="vanilla_14b",
                target_total=target_total,
            )
        )
    rows.append(
        row_from_task_results(
            run_label or str(data.get("benchmark") or result_key),
            tasks,
            result_key=result_key,
            target_total=target_total,
        )
    )
    alerts = check_run_integrity(
        data,
        result_key=result_key,
        require_healthy_pools=require_healthy_pools,
    )
    return render_progress_table(rows, alerts=alerts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render locked 6-column Functional v1 progress table.")
    parser.add_argument("summary_json", type=str, help="Path to sweep_summary.json or probe_summary.json")
    parser.add_argument("--run-label", type=str, default=None)
    parser.add_argument("--result-key", type=str, default="v1_4")
    parser.add_argument("--no-vanilla", action="store_true")
    parser.add_argument("--require-healthy-pools", action="store_true")
    args = parser.parse_args()

    data = json.loads(Path(args.summary_json).read_text(encoding="utf-8"))
    if "table_rows" in data:
        alerts = check_run_integrity(data, require_healthy_pools=args.require_healthy_pools)
        print(render_progress_table(data["table_rows"], alerts=alerts))
    else:
        print(
            render_sweep_summary(
                args.summary_json,
                include_vanilla=not args.no_vanilla,
                run_label=args.run_label,
                result_key=args.result_key,
                require_healthy_pools=args.require_healthy_pools,
            )
        )


if __name__ == "__main__":
    main()
