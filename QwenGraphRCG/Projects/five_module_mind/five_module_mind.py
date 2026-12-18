"""Standardized 5-Module Mind + Paradigm 1B Section Pyramid.

Implements:
- Paradigm 1B Pyramid:
  - Way Up (Local): `d = min(local_depth, max(0, K - 1))` stride-1 overlapping layers (`K -> K-1 -> ... -> K-d`).
  - Way Up (Global): `g` stride-2 halving layers down to `Apex` (odd trailing node promoted cleanly).
  - Way Down (Global): `1 -> 2` triple infusion `(upper_down, left_up, right_up) -> (left_down, right_down)`.
  - Way Down (Local, Paradigm 1B `2 -> 1` mirror): each lower section `i` reads its covering downward
    nodes above (`(above[i-1], above[i])` for `0 < i < M`, `above[0]` for `i == 0`, `above[M-1]` for `i == M`)
    plus its stored upward `local_up[l-1][i]` in ONE call -> `local_down[l-1][i]` (`M+1` calls, zero `1L/1R` duplicates).
- Standardized `Core`, `Trinity`, `Module`, and `FiveModuleMind` (`input_module`, `logistics_module`,
  `coder_module`, `lab_module`, `output_module`) communicating via plain-language `Message` envelopes.
- Dual backends: `MockDeterministicBackend` (offline self-test) and `QwenBackend` (HF 4-bit or OpenAI HTTP).
"""

from __future__ import annotations

import ast
import concurrent.futures
import http.client
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple, Union


class LLMBackend(Protocol):
    def complete(self, role: str, system_prompt: str, user_prompt: str, max_new_tokens: int = 512) -> str:
        ...

    def complete_batch(self, items: List[Tuple[str, str, str, int]]) -> List[str]:
        ...


def _run_batch(backend: LLMBackend, items: List[Tuple[str, str, str, int]]) -> List[str]:
    """Execute a layer batch via `backend.complete_batch` if available, else fall back to sequential `complete`."""
    if not items:
        return []
    batch_fn = getattr(backend, "complete_batch", None)
    if callable(batch_fn):
        return list(batch_fn(items))
    return [backend.complete(*it) for it in items]



try:
    from tqdm.auto import tqdm as _tqdm_auto
except Exception:  # pragma: no cover - fallback when tqdm is absent
    _tqdm_auto = None


class _FallbackBar:
    """Minimal stderr progress bar when tqdm is unavailable."""

    def __init__(self, total: Optional[int] = None, desc: str = "", unit: str = "it", **_kw: Any) -> None:
        self.total = total
        self.desc = desc
        self.unit = unit
        self.n = 0
        self.postfix = ""
        self.t0 = time.monotonic()

    def set_description(self, desc: str, refresh: bool = True) -> None:
        self.desc = desc
        if refresh:
            self.refresh()

    def set_postfix_str(self, s: str, refresh: bool = True) -> None:
        self.postfix = s
        if refresh:
            self.refresh()

    def update(self, n: int = 1) -> None:
        self.n += n
        self.refresh()

    def refresh(self) -> None:
        elapsed = time.monotonic() - self.t0
        tot = f"/{self.total}" if self.total else ""
        pct = f" ({100.0 * self.n / self.total:5.1f}%)" if self.total and self.total > 0 else ""
        eta = ""
        if self.total and self.n > 0 and self.total > self.n:
            rem = elapsed * (self.total - self.n) / self.n
            eta = f" ETA {rem:.0f}s"
        extra = f" | {self.postfix}" if self.postfix else ""
        sys.stderr.write(f"\r{self.desc}: {self.n}{tot} {self.unit}{pct} [{elapsed:.1f}s{eta}]{extra}   ")
        sys.stderr.flush()

    def close(self) -> None:
        sys.stderr.write("\n")
        sys.stderr.flush()


def _make_bar(**kwargs: Any) -> Any:
    if _tqdm_auto is not None:
        is_tty = bool(getattr(sys.stderr, "isatty", lambda: False)())
        in_nb = "ipykernel" in sys.modules or "google.colab" in sys.modules
        if not is_tty and not in_nb:
            kwargs.setdefault("ascii", True)
            kwargs.setdefault("mininterval", 2.0)
            kwargs.setdefault("ncols", 100)
        else:
            kwargs.setdefault("dynamic_ncols", True)
        return _tqdm_auto(**kwargs)
    return _FallbackBar(**kwargs)


_LEGACY_MODULE_ALIASES: Dict[str, str] = {
    "worker_module": "coder_module",
    "worker_cluster_liaison": "coder_cluster_liaison",
}


def _normalize_module_name(name: str) -> str:
    """Normalize legacy `worker_*` module identifiers to `coder_*`."""
    s = str(name or "").strip()
    return _LEGACY_MODULE_ALIASES.get(s, s)


class LiveMindStreamRecorder:
    """Atomically emits live Mind execution telemetry to `mind_flow_live.json`."""

    def __init__(
        self,
        run_id: Optional[str] = None,
        title: str = "5-Module Mind Live Run",
        model: str = "",
        out_path: Optional[Path] = None,
        enabled: bool = True,
    ) -> None:
        self.enabled = enabled
        self.out_path = out_path or Path(
            "./state/five_module_mind_runs/mind_flow_live.json"
        )
        now = time.time()
        self.run_id = run_id or f"live_{int(now)}"
        self.title = title
        self.model = model
        self.started_epoch = now
        self.updated_epoch = now
        self.status = "running"
        self.error: str = ""
        self.active_tick = 0
        self.active_module = "input_module"
        self.active_phase = "init"
        self.active_node = "init"
        self.total_calls_est = 47
        self.completed_calls = 0
        self.modules_visited: List[str] = []
        self.sub_modules: Dict[str, List[str]] = {}
        self.pyramid_shapes: Dict[str, Dict[str, Any]] = {}
        self.pathways: List[Dict[str, Any]] = []
        self.events: List[Dict[str, Any]] = []

    def __enter__(self) -> "LiveMindStreamRecorder":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if self.status == "running":
            if exc is not None:
                self.finish(status="failed", error=f"{type(exc).__name__}: {exc}")
            else:
                self.finish(status="completed")
        return False

    def _flush(self) -> None:
        if not self.enabled:
            return
        self.updated_epoch = time.time()
        payload: Dict[str, Any] = {
            "run_id": self.run_id,
            "title": self.title,
            "status": self.status,
            "model": self.model,
            "started_epoch": round(self.started_epoch, 3),
            "updated_epoch": round(self.updated_epoch, 3),
            "elapsed_s": round(max(0.0, self.updated_epoch - self.started_epoch), 3),
            "active_tick": self.active_tick,
            "active_module": self.active_module,
            "active_phase": self.active_phase,
            "active_node": self.active_node,
            "total_calls_est": self.total_calls_est,
            "completed_calls": self.completed_calls,
            "modules_visited": list(self.modules_visited),
            "sub_modules": dict(self.sub_modules),
            "pyramid_shapes": self.pyramid_shapes,
            "pathways": self.pathways[-64:],
            "events": self.events,
        }
        if self.error:
            payload["error"] = self.error
        try:
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.out_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.out_path)
        except Exception:
            pass

    def start(self, total_calls_est: int = 47) -> None:
        self.total_calls_est = max(1, int(total_calls_est))
        self.status = "running"
        self.error = ""
        self._flush()

    def set_active(
        self,
        tick: int,
        module: str,
        phase: str = "",
        node: str = "",
        total_calls_est: Optional[int] = None,
    ) -> None:
        self.active_tick = int(tick)
        base_mod = _normalize_module_name(module.split("/", 1)[0] if "/" in module else module)
        self.active_module = base_mod
        if base_mod and base_mod not in self.modules_visited:
            self.modules_visited.append(base_mod)
        if phase:
            self.active_phase = phase
        if node:
            self.active_node = node
        if total_calls_est is not None and total_calls_est > self.total_calls_est:
            self.total_calls_est = int(total_calls_est)
        self._flush()

    def record_pathway(
        self,
        tick: int,
        from_mod: str,
        to_mod: str,
        kind: str,
        chars: int,
        preview: str = "",
        doc_form: str = "",
    ) -> None:
        entry: Dict[str, Any] = {
            "tick": int(tick),
            "from": _normalize_module_name(from_mod),
            "to": _normalize_module_name(to_mod),
            "kind": kind,
            "chars": int(chars),
            "preview": (preview or "")[:360],
            "full_text": preview or "",
        }
        if doc_form:
            entry["doc_form"] = doc_form
        self.pathways.append(entry)
        self._flush()

    def record_pyramid_shape(self, module: str, pyr_res: "PyramidResult") -> None:
        leaves_down = pyr_res.local_down[0] if pyr_res.local_down else []
        norm_mod = _normalize_module_name(module)
        self.pyramid_shapes[norm_mod] = {
            "K": len(pyr_res.sections),
            "overlap_ratio": getattr(pyr_res, "overlap_ratio", 0.5),
            "local_depth": pyr_res.local_depth_used,
            "global_depth": pyr_res.global_depth_used,
            "local_up": [len(layer) for layer in pyr_res.local_up],
            "global_up": [len(layer) for layer in pyr_res.global_up],
            "global_down": [len(layer) for layer in pyr_res.global_down],
            "local_down": [len(layer) for layer in pyr_res.local_down],
            "section_chars": [len(s) for s in pyr_res.sections],
            "leaf_down_chars": [len(s) for s in leaves_down],
        }
        self._flush()

    def record_call(
        self,
        tick: int,
        module: str,
        phase: str,
        node: str,
        level: Any,
        index: Any,
        elapsed_s: float,
        in_chars: int,
        out_chars: int,
        preview: str,
        sub_module: str = "",
    ) -> None:
        self.completed_calls += 1
        if self.completed_calls > self.total_calls_est:
            self.total_calls_est = self.completed_calls + 4
        if "/" in module:
            module, inferred_sub = module.split("/", 1)
            if not sub_module:
                sub_module = inferred_sub
        module = _normalize_module_name(module)
        sub_module = _normalize_module_name(sub_module)
        if not sub_module and "." in node:
            head = _normalize_module_name(node.split(".", 1)[0])
            if head.endswith("_cluster_liaison"):
                sub_module = head
                node = f"{sub_module}.{node.split('.', 1)[1]}"
        if sub_module and not node.startswith(f"{sub_module}."):
            node = f"{sub_module}.{node}"
        if module and module not in self.modules_visited:
            self.modules_visited.append(module)
        self.active_tick = int(tick)
        self.active_module = module
        self.active_phase = phase
        self.active_node = node
        ev: Dict[str, Any] = {
            "seq": len(self.events) + 1,
            "tick": int(tick),
            "module": module,
            "phase": phase,
            "node": node,
            "level": level,
            "index": index,
            "elapsed_s": round(float(elapsed_s), 3),
            "in_chars": int(in_chars),
            "out_chars": int(out_chars),
            "preview": (preview or "")[:360],
            "full_text": preview or "",
        }
        if sub_module:
            ev["sub_module"] = sub_module
        self.events.append(ev)
        self._flush()

    def finish(self, status: str = "completed", error: str = "") -> None:
        self.status = status
        if error:
            self.error = str(error)
        self._flush()


def _infer_call_telemetry(role: str, user_prompt: str, batch_idx: int = 0) -> Tuple[str, str, str, int, int]:
    """Infer `(module, phase, node, level, index)` from role & prompt metadata."""
    segs = role.split(".")
    canon_mods = ("input_module", "logistics_module", "coder_module", "lab_module", "output_module")
    if len(segs) >= 3 and _normalize_module_name(segs[0]) in canon_mods:
        mod = _normalize_module_name(segs[0])
        sub_mod = _normalize_module_name(segs[1])
        phase = segs[2]
        return f"{mod}/{sub_mod}", phase, f"{sub_mod}.{phase}", 0, batch_idx
    if segs[0].endswith("_cluster_liaison"):
        sub_mod = _normalize_module_name(segs[0])
        phase = segs[1] if len(segs) > 1 else "service"
        return f"logistics_module/{sub_mod}", phase, f"{sub_mod}.{phase}", 0, batch_idx
    parts = role.split(".", 1)
    norm0 = _normalize_module_name(parts[0])
    if norm0 in canon_mods:
        mod = norm0
        phase = parts[1] if len(parts) > 1 else "service"
        return mod, phase, phase, 0, batch_idx
    if role == "pyramid.local_mixer":
        m = re.search(r"Level\s+(\d+)\s+node\s+(\d+)", user_prompt)
        lvl = int(m.group(1)) if m else 1
        idx = int(m.group(2)) if m else batch_idx
        return "", "local_up", f"L{lvl}[{idx}]", lvl, idx
    if role == "pyramid.global_mixer":
        m = re.search(r"Global\s+level\s+(\d+)\s+node\s+(\d+)", user_prompt)
        lvl = int(m.group(1)) if m else 1
        idx = int(m.group(2)) if m else batch_idx
        return "", "global_up", f"G{lvl}[{idx}]", lvl, idx
    if role == "pyramid.global_infuser":
        m = re.search(r"Target\s+Global\s+Node:\s*L(\d+)\[(\d+)\]", user_prompt)
        lvl = int(m.group(1)) if m else 0
        idx = int(m.group(2)) if m else batch_idx
        return "", "global_down", f"G{lvl}_down[{idx}]", lvl, idx
    if role == "pyramid.local_infuser":
        m = re.search(r"Target\s+Local\s+Node:\s*L(\d+)\[(\d+)\]", user_prompt)
        lvl = int(m.group(1)) if m else 0
        idx = int(m.group(2)) if m else batch_idx
        return "", "local_down", f"L{lvl}_down[{idx}]", lvl, idx
    return "", role.split(".")[-1], role, 0, batch_idx


class _LiveProgressTracker:
    """Dual live progress bars (Module/Tick + LLM Calls/Pyramid Layers) for FiveModuleMind."""

    def __init__(self, max_ticks: int, recorder: Optional[LiveMindStreamRecorder] = None) -> None:
        self.max_ticks = max_ticks
        self.calls = 0
        self.est_calls = 40
        self.tests_status = "pending"
        self.current_module = "init"
        self.current_tick = 0
        self.recorder = recorder
        self.tick_bar = _make_bar(
            total=max_ticks,
            desc="5M Mind | Starting",
            unit="tick",
            position=0,
            leave=True,
        )
        self.call_bar = _make_bar(
            total=self.est_calls,
            desc="LLM Calls | idle",
            unit="call",
            position=1,
            leave=True,
        )

    def start_module(self, tick: int, module_name: str, local_depth: int) -> None:
        self.current_tick = tick
        self.current_module = module_name
        self.tick_bar.set_description(f"5M Mind | Tick {tick}/{self.max_ticks} | {module_name} (d={local_depth})")
        self.call_bar.set_description(f"LLM Calls | {module_name}")
        if self.recorder is not None:
            self.recorder.set_active(tick, module_name, phase="state", node="state", total_calls_est=self.est_calls)

    def finish_module(self) -> None:
        self.tick_bar.update(1)
        self.tick_bar.set_postfix_str(f"calls={self.calls}, tests={self.tests_status}")

    def set_stage(self, stage: str, delta_est: int = 0) -> None:
        if delta_est > 0 and self.calls + delta_est > self.est_calls:
            self.est_calls = self.calls + delta_est
            self.call_bar.total = self.est_calls
        self.call_bar.set_description(f"LLM Calls | {self.current_module}: {stage}")

    def advance_calls(self, n: int = 1, stage: str = "") -> None:
        self.calls += n
        if self.calls >= self.est_calls:
            self.est_calls = self.calls + 8
            self.call_bar.total = self.est_calls
        if stage:
            self.call_bar.set_description(f"LLM Calls | {stage}")
        self.call_bar.update(n)
        self.tick_bar.set_postfix_str(f"calls={self.calls}, tests={self.tests_status}", refresh=False)

    def set_tests(self, status: str) -> None:
        self.tests_status = status
        self.tick_bar.set_postfix_str(f"calls={self.calls}, tests={self.tests_status}")

    def close(self, final_ticks: Optional[int] = None) -> None:
        if final_ticks is not None and self.tick_bar.n < self.max_ticks:
            self.tick_bar.total = max(self.tick_bar.n, final_ticks)
            self.tick_bar.refresh()
        self.call_bar.total = max(self.calls, 1)
        self.call_bar.n = self.calls
        self.call_bar.set_description(f"LLM Calls | done ({self.calls} total)")
        self.call_bar.refresh()
        self.call_bar.close()
        self.tick_bar.close()


class _ProgressBackendProxy:
    """Transparent LLMBackend proxy that updates _LiveProgressTracker on every call/batch."""

    def __init__(self, inner: LLMBackend, tracker: _LiveProgressTracker) -> None:
        self._inner = inner
        self._tracker = tracker

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def complete(self, role: str, system_prompt: str, user_prompt: str, max_new_tokens: int = 512) -> str:
        self._tracker.set_stage(role, delta_est=1)
        mod_inf, phase, node, lvl, idx = _infer_call_telemetry(role, user_prompt, 0)
        mod = mod_inf or self._tracker.current_module
        if self._tracker.recorder is not None:
            self._tracker.recorder.set_active(self._tracker.current_tick, mod, phase=phase, node=node)
        t0 = time.monotonic()
        out = self._inner.complete(role, system_prompt, user_prompt, max_new_tokens=max_new_tokens)
        elapsed = time.monotonic() - t0
        self._tracker.advance_calls(1, stage=role)
        if self._tracker.recorder is not None:
            self._tracker.recorder.record_call(
                tick=self._tracker.current_tick,
                module=mod,
                phase=phase,
                node=node,
                level=lvl,
                index=idx,
                elapsed_s=elapsed,
                in_chars=len(system_prompt) + len(user_prompt),
                out_chars=len(out),
                preview=out,
            )
        return out

    def complete_batch(self, items: List[Tuple[str, str, str, int]]) -> List[str]:
        n = len(items)
        if n == 0:
            return []
        roles = ",".join(sorted({it[0].split(".")[0] for it in items}))[:36]
        self._tracker.set_stage(f"batch x{n} ({roles})", delta_est=n)
        first_mod, first_phase, first_node, _, _ = _infer_call_telemetry(items[0][0], items[0][2], 0)
        if self._tracker.recorder is not None:
            self._tracker.recorder.set_active(
                self._tracker.current_tick,
                first_mod or self._tracker.current_module,
                phase=first_phase,
                node=first_node,
                total_calls_est=self._tracker.est_calls,
            )
        t0 = time.monotonic()
        batch_fn = getattr(self._inner, "complete_batch", None)
        if callable(batch_fn):
            res = list(batch_fn(items))
        else:
            res = [self._inner.complete(*it) for it in items]
        per_elapsed = (time.monotonic() - t0) / max(1, n)
        self._tracker.advance_calls(n, stage=f"batch x{n} ({roles})")
        if self._tracker.recorder is not None:
            for b_i, ((role, sys_p, usr_p, _), out) in enumerate(zip(items, res)):
                mod_inf, phase, node, lvl, idx = _infer_call_telemetry(role, usr_p, b_i)
                self._tracker.recorder.record_call(
                    tick=self._tracker.current_tick,
                    module=mod_inf or self._tracker.current_module,
                    phase=phase,
                    node=node,
                    level=lvl,
                    index=idx,
                    elapsed_s=per_elapsed,
                    in_chars=len(sys_p) + len(usr_p),
                    out_chars=len(out),
                    preview=out,
                )
        return res


@dataclass
class Message:
    sender: str
    receiver: str
    kind: str  # "state" | "context" | "service"
    response_recipients: List[str]
    payload: str
    tick: int = 0
    priority: float = 1.0
    eta_ticks: int = 1
    fund_share: float = 1.0
    suggested_contacts: List[str] = field(default_factory=list)
    doc_form: str = ""

    def to_plain(self) -> str:
        recips = ", ".join(self.response_recipients) if self.response_recipients else "none"
        lines = [
            f"FROM: {self.sender}",
            f"TO: {self.receiver}",
            f"KIND: {self.kind}",
        ]
        if self.doc_form:
            lines.append(f"DOC_FORM: {self.doc_form}")
        lines.extend([
            f"RESPOND_TO: {recips}",
            f"TICK: {self.tick}",
        ])
        if self.priority != 1.0:
            lines.append(f"PRIORITY: {self.priority}")
        if self.eta_ticks != 1:
            lines.append(f"ETA_TICKS: {self.eta_ticks}")
        if self.fund_share != 1.0:
            lines.append(f"FUND_SHARE: {self.fund_share}")
        if self.suggested_contacts:
            lines.append(f"SUGGESTED_CONTACTS: {', '.join(self.suggested_contacts)}")
        lines.append(f"PAYLOAD:\n{self.payload}")
        return "\n".join(lines)


_ANSWER_CANVAS_MARKER = "=== ANSWER_CANVAS ==="
_PROJECTED_LEAVES_MARKER = "=== PROJECTED_FACTOID_LEAVES ==="
_TRIAGE_PARCELS_MARKER = "=== TRIAGE_DISPATCH_PARCELS ==="


@dataclass
class AnswerCanvas:
    """Standardized compact task output form replacing raw unprojected prompt stapling."""

    mode: str = "blank"
    expected_format: str = "pure-stdlib Python module inside a single ```python ... ``` block"
    template: str = ""
    required_symbols: List[str] = field(default_factory=list)
    fields: Dict[str, str] = field(default_factory=dict)

    def to_plain(self) -> str:
        lines = [
            _ANSWER_CANVAS_MARKER,
            f"MODE: {self.mode}",
            f"EXPECTED_FORMAT: {self.expected_format}",
        ]
        if self.required_symbols:
            lines.append(f"REQUIRED_SYMBOLS: {', '.join(self.required_symbols)}")
        for k, v in self.fields.items():
            lines.append(f"FIELD[{k}]: {v}")
        if self.template.strip():
            lines.append("TEMPLATE:")
            lines.extend(self.template.strip().splitlines()[:8])
        return "\n".join(lines)


def _parse_module_list_line(text: str, label: str) -> List[str]:
    m = re.search(rf"(?im)^[ \t\*\-]*{re.escape(label)}[\*\s]*:[\*\s]*([^\n]+)", text or "")
    if not m:
        return []
    raw = m.group(1).strip()
    if not raw or raw.lower().strip("*` ") in ("none", "n/a", "nil", "[]"):
        return []
    raw = raw.strip("[]()*` ")
    out: List[str] = []
    for part in re.split(r"[,;]+", raw):
        tok = _normalize_module_name(part.strip().strip("`'\"*.").lower())
        if tok and tok not in ("none", "n/a", "nil") and tok not in out:
            out.append(tok)
    return out


def parse_suggested_contacts(text: str) -> List[str]:
    """Extract module names from a `SUGGESTED_CONTACTS:` line in `svc_out`."""
    return _parse_module_list_line(text, "SUGGESTED_CONTACTS")


def _parse_scalar_meta(text: str, label: str, cast_fn: Any, default: Any) -> Any:
    m = re.search(rf"(?im)^[ \t\*\-]*{re.escape(label)}[\*\s]*:[\*\s]*([^\n]+)", text or "")
    if not m:
        return default
    raw = m.group(1).strip()
    low = raw.lower()
    if label.upper() == "PRIORITY":
        if any(w in low for w in ("high", "urgent", "critical")):
            return cast_fn(1.0)
        if any(w in low for w in ("medium", "normal", "moderate")):
            return cast_fn(0.6)
        if "low" in low:
            return cast_fn(0.3)
    num_m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(%)?", raw)
    if not num_m:
        return default
    try:
        val = float(num_m.group(1))
        if label.upper() == "FUND_SHARE" and num_m.group(2) == "%":
            val = val / 100.0
        if cast_fn is int:
            return int(round(val))
        return cast_fn(val)
    except Exception:
        return default


def _split_atomic_lines(text: str, max_piece_size: int) -> List[str]:
    pieces: List[str] = []
    cap = max(1, max_piece_size)
    for line in text.splitlines(keepends=True):
        if len(line) > cap:
            for pos in range(0, len(line), cap):
                pieces.append(line[pos : pos + cap])
        else:
            pieces.append(line)
    return pieces


def _pack_line_blocks(pieces: List[str], block_size: int) -> List[str]:
    blocks: List[str] = []
    cur: List[str] = []
    cur_len = 0
    for piece in pieces:
        if cur and cur_len + len(piece) > block_size:
            blocks.append("".join(cur))
            cur = [piece]
            cur_len = len(piece)
        else:
            cur.append(piece)
            cur_len += len(piece)
    if cur:
        blocks.append("".join(cur))
    return blocks


def slice_sections(text: str, section_size: int, overlap_ratio: float = 0.5) -> List[str]:
    """Slice `text` on line boundaries with optional overlap ("electrical tape", default 50% half-lapped)."""
    if section_size <= 0 or len(text) <= section_size:
        return [text]
    if overlap_ratio <= 0.0:
        pieces = _split_atomic_lines(text, section_size)
        return _pack_line_blocks(pieces, section_size) or [text]

    ratio = min(0.95, float(overlap_ratio))
    if abs(ratio - 0.5) < 1e-9:
        half_size = max(1, section_size // 2)
        pieces = _split_atomic_lines(text, half_size)
        half_blocks = _pack_line_blocks(pieces, half_size)
        if len(half_blocks) >= 2:
            return [half_blocks[i] + half_blocks[i + 1] for i in range(len(half_blocks) - 1)]
        return [text]

    stride = max(1, int(round(section_size * (1.0 - ratio))))
    pieces = _split_atomic_lines(text, stride)
    sections: List[str] = []
    start = 0
    n_pieces = len(pieces)
    while start < n_pieces:
        end = start
        win_len = 0
        while end < n_pieces and (end == start or win_len + len(pieces[end]) <= section_size):
            win_len += len(pieces[end])
            end += 1
        sections.append("".join(pieces[start:end]))
        if end >= n_pieces:
            break
        adv = 0
        nxt = start
        while nxt < end and adv < stride:
            adv += len(pieces[nxt])
            nxt += 1
        start = max(start + 1, nxt)
    return sections or [text]


@dataclass
class PyramidResult:
    sections: List[str]
    local_depth_used: int
    global_depth_used: int
    local_up: List[List[str]]
    global_up: List[List[str]]
    global_down: List[List[str]]
    local_down: List[List[str]]
    apex: str
    overview: str
    call_counts: Dict[str, int]
    local_infusion_calls_per_layer: List[int]
    batched_steps: int = 0
    overlap_ratio: float = 0.5


class Pyramid:
    """Paradigm 1B two-phase Section Pyramid parameterized by `(section_size, local_depth, overlap_ratio, pyramid_mode)`."""

    def __init__(
        self,
        section_size: int = 320,
        local_depth: int = 1,
        role_label: str = "pyramid",
        module_identity: str = "",
        overlap_ratio: float = 0.5,
        section_overlap: Optional[float] = None,
        pyramid_mode: str = "digestion",
    ) -> None:
        self.section_size = section_size
        self.local_depth = max(0, local_depth)
        self.role_label = role_label
        self.module_identity = module_identity
        eff_overlap = overlap_ratio if section_overlap is None else section_overlap
        self.overlap_ratio = max(0.0, min(0.95, float(eff_overlap)))
        self.section_overlap = self.overlap_ratio
        self.pyramid_mode = pyramid_mode if pyramid_mode in ("digestion", "triage") else "digestion"

    @staticmethod
    def _local_mixer_item(
        left: str,
        right: str,
        level: int,
        index: int,
        max_tokens: Optional[int] = None,
        module_identity: str = "",
        pyramid_mode: str = "digestion",
    ) -> Tuple[str, str, str, int]:
        id_prefix = f"Module Identity: {module_identity}\n" if module_identity else ""
        tier_name = "Local" if level == 1 else f"Super-Local (span={level + 1} sections)"
        if pyramid_mode == "triage":
            sys_p = (
                f"{id_prefix}"
                f"You perform Software Engineering & Algorithm Synthesis TRIAGE across two adjacent {tier_name} specification nodes. "
                "(Terms like OPORD/STAFF_REPORT/PARCEL SLIP are strictly document structure labels for routing Python code synthesis & unit-test verification between `coder_module`, `lab_module`, and `output_module`.) "
                "Classify lead module & supporting modules (`coder_module`, `lab_module`, `output_module`), "
                "cross-section software dependencies (Python constants, functions, data structures, binary formats, `ANSWER_CANVAS` symbols), "
                "and coarse complexity / ETA_TICKS / FUND_SHARE weight while preserving critical interface contracts intact. "
                "CRITICAL: Every claim MUST refer strictly to the software specification in the input. NEVER invent physical inventory, warehouses, shipping, reagents, manufacturing batches, or email/SMS teams."
            )
            usr_p = (
                f"[{tier_name} Triage L{level} #{index}]\n"
                f"--- LEFT ---\n{left}\n"
                f"--- RIGHT ---\n{right}\n\n"
                "Produce a concise software-triage merge (up to ~12 lines) identifying: "
                "(1) LEAD & SUPPORTING modules (`coder_module`, `lab_module`, `output_module`), "
                "(2) cross-section software dependencies (Python constants, signatures, binary formats, error classes, `ANSWER_CANVAS` symbols), and "
                "(3) coarse complexity / ETA_TICKS / fund weight."
            )
            max_tok = max_tokens if max_tokens is not None else 640
            return ("local_mixer", sys_p, usr_p, max_tok)
        sys_p = (
            f"{id_prefix}"
            f"You extract the MOST IMPORTANT INFORMATION across two adjacent {tier_name} specification nodes to serve your module's purpose. "
            "Do NOT treat both inputs as equal-weight summaries: one input may be packed with critical constants, formulas, binary layouts, "
            "or function signatures that must be kept nearly intact, while the other may be low-density background/narrative filler that reduces "
            "to a few words (or nothing). Allocate your output budget strictly by information importance."
        )
        usr_p = (
            f"[{tier_name} Extract L{level} #{index}]\n"
            f"--- LEFT ---\n{left}\n"
            f"--- RIGHT ---\n{right}\n\n"
            "Extract the highest-value technical information across LEFT and RIGHT (up to ~12 lines). "
            "Weight the two sides asymmetrically by actual importance: preserve exact constants, formulas, types, signatures, "
            "and hard invariants verbatim from whichever side carries them, and compress narrative filler or rejected-idea prose to a brief phrase."
        )
        max_tok = max_tokens if max_tokens is not None else 640
        return ("local_mixer", sys_p, usr_p, max_tok)

    @staticmethod
    def _global_mixer_item(
        left: str,
        right: str,
        level: int,
        index: int,
        max_tokens: Optional[int] = None,
        module_identity: str = "",
        pyramid_mode: str = "digestion",
    ) -> Tuple[str, str, str, int]:
        id_prefix = f"Module Identity: {module_identity}\n" if module_identity else ""
        if pyramid_mode == "triage":
            sys_p = (
                f"{id_prefix}"
                "You synthesize Software Engineering & Algorithm Synthesis TRIAGE branches up toward the Apex operational dispatch plan. "
                "Consolidate lead/supporting module assignments (`coder_module`, `lab_module`, `output_module`), "
                "cross-section Python interface dependencies, and overall ETA_TICKS / fund-share weights without dropping critical contracts. "
                "CRITICAL: Every claim MUST refer strictly to the software specification, Python symbols, and `ANSWER_CANVAS` in the input. NEVER invent physical inventory, warehouses, shipping, reagents, manufacturing batches, or email/SMS teams."
            )
            usr_p = (
                f"[Global Triage G{level} #{index}]\n"
                f"--- LEFT ---\n{left}\n"
                f"--- RIGHT ---\n{right}\n\n"
                "Synthesize global software routing dependencies, lead/supporting modules, and coarse ETA_TICKS / fund weights "
                "across LEFT and RIGHT (<= 10 lines), preserving shared Python constants and interface contracts."
            )
            max_tok = max_tokens if max_tokens is not None else 512
            return ("global_mixer", sys_p, usr_p, max_tok)
        sys_p = (
            f"{id_prefix}"
            "You distill the MOST IMPORTANT GLOBAL INFORMATION across two structural branches up toward the Pyramid Apex. "
            "Do NOT summarize both branches symmetrically if one holds core architectural invariants, magic headers, data formats, "
            "or cross-cutting rules while the other holds secondary commentary — keep high-leverage global truths and cross-section couplings intact."
        )
        usr_p = (
            f"[Global Extract G{level} #{index}]\n"
            f"--- LEFT ---\n{left}\n"
            f"--- RIGHT ---\n{right}\n\n"
            "Extract the most important system-wide requirements, shared constants/formats, public APIs, and cross-cutting invariants "
            "across LEFT and RIGHT (<= 10 lines), weighting strictly by architectural importance rather than equal length."
        )
        max_tok = max_tokens if max_tokens is not None else 512
        return ("global_mixer", sys_p, usr_p, max_tok)

    @staticmethod
    def _global_infuser_item(
        parent_directive: str,
        branch_up: str,
        level: int,
        index: int,
        sibling_up: Optional[str] = None,
        max_tokens: Optional[int] = None,
        module_identity: str = "",
        pyramid_mode: str = "digestion",
    ) -> Tuple[str, str, str, int]:
        id_prefix = f"Module Identity: {module_identity}\n" if module_identity else ""
        sib_block = f"\nSIBLING_CONTEXT (for boundary awareness only — do NOT summarize sibling):\n{sibling_up}\n" if sibling_up else ""
        if pyramid_mode == "triage":
            sys_p = (
                f"{id_prefix}"
                "You infuse top-down software-engineering dispatch planning (`coder_module -> lab_module -> output_module`) "
                "and cross-section Python dependencies into ONE triage branch. Output ONLY the clean updated branch dispatch directive "
                "(never echo prompt headers such as PARENT_DIRECTIVE:, THIS_BRANCH_SUMMARY:, or SIBLING_CONTEXT:). "
                "CRITICAL: Refer strictly to the software specification and `ANSWER_CANVAS` symbols; NEVER invent physical warehouses, shipping, inventory, or reagents."
            )
            usr_p = (
                f"[Global Triage Infuse 1->1 G{level} #{index}]\n"
                f"PARENT_DIRECTIVE:\n{parent_directive}\n\n"
                f"THIS_BRANCH_SUMMARY:\n{branch_up}\n"
                f"{sib_block}\n"
                "Propagate the master software dispatch plan, `response_recipients` chain (`coder_module -> lab_module -> output_module`), "
                "cross-section Python dependencies, and ETA_TICKS / fund weights from PARENT_DIRECTIVE into THIS_BRANCH_SUMMARY."
            )
            max_tok = max_tokens if max_tokens is not None else 512
            return ("global_infuser", sys_p, usr_p, max_tok)
        sys_p = (
            f"{id_prefix}"
            "You infuse top-down architectural context from a parent Pyramid node into ONE child branch summary "
            "to serve your module's purpose. Output ONLY the clean updated directive/summary for this single branch "
            "(never echo prompt headers such as PARENT_DIRECTIVE:, THIS_BRANCH_SUMMARY:, or SIBLING_CONTEXT:)."
        )
        usr_p = (
            f"[Global Infuse 1->1 G{level} #{index}]\n"
            f"PARENT_DIRECTIVE:\n{parent_directive}\n\n"
            f"THIS_BRANCH_SUMMARY:\n{branch_up}\n"
            f"{sib_block}\n"
            "Infuse the relevant system-wide constants, shared magic headers/endianness, error classes, and cross-cutting invariants "
            "from PARENT_DIRECTIVE into THIS_BRANCH_SUMMARY so this branch carries everything downstream sections need. "
            "Preserve exact technical identifiers verbatim and do NOT duplicate unrelated sibling-only details."
        )
        max_tok = max_tokens if max_tokens is not None else 512
        return ("global_infuser", sys_p, usr_p, max_tok)

    @staticmethod
    def _local_infuser_item(
        left_above: Optional[str],
        right_above: Optional[str],
        self_up: str,
        level: int,
        index: int,
        max_tokens: Optional[int] = None,
        module_identity: str = "",
        pyramid_mode: str = "digestion",
    ) -> Tuple[str, str, str, int]:
        if left_above is not None and right_above is not None:
            above_block = f"ABOVE_LEFT:\n{left_above}\nABOVE_RIGHT:\n{right_above}"
        elif left_above is not None:
            above_block = f"ABOVE_EDGE:\n{left_above}"
        else:
            above_block = f"ABOVE_EDGE:\n{right_above or ''}"
        id_prefix = f"Module Identity: {module_identity}\n" if module_identity else ""
        if pyramid_mode == "triage":
            if level == 0:
                sys_p = (
                    f"{id_prefix}"
                    "You stamp one base software-specification section into a self-contained dispatch parcel (`PARCEL SLIP` is strictly a document structure label for software code synthesis & test routing). "
                    "Output ONLY the stamped parcel leaf itself — NEVER echo prompt headers "
                    "(ABOVE_LEFT:, ABOVE_RIGHT:, ABOVE_EDGE:, STORED_LOCAL_UP:) and NEVER wrap prose in ```python fences. "
                    "CRITICAL: Every claim MUST refer strictly to the software specification, Python functions, constants, data structures, binary formats, and `ANSWER_CANVAS` symbols in the input. NEVER invent physical inventory, warehouses, shipping, reagents, manufacturing batches, or email/SMS teams."
                )
                usr_p = (
                    f"[Local Triage Infuse 2->1 Parcel Leaf L0 #{index}]\n"
                    f"{above_block}\n\n"
                    f"STORED_LOCAL_UP:\n{self_up}\n\n"
                    "Start the output with a single parcel header line in the exact form:\n"
                    "[PARCEL SLIP | LEAD: <module> | VERIFY: <module> | DEPENDS_ON: <items or none> | ETA_TICKS: <int>]\n"
                    "followed immediately by this leaf's self-contained software technical specification (preserving all exact Python constants, "
                    "signatures, binary layouts, formulas, and cross-section invariants from above)."
                )
            else:
                sys_p = (
                    f"{id_prefix}"
                    "You synthesize covering software dispatch plans into one super-local triage node. "
                    "Output ONLY the clean infused triage node itself — NEVER echo input prompt labels, and NEVER invent physical warehouses/shipping/reagents."
                )
                usr_p = (
                    f"[Local Triage Infuse 2->1 L{level} #{index}]\n"
                    f"{above_block}\n\n"
                    f"STORED_LOCAL_UP:\n{self_up}\n\n"
                    "Combine the covering software dispatch plan (`coder_module -> lab_module -> output_module`), shared Python dependencies, "
                    "and ETA_TICKS weights with STORED_LOCAL_UP while preserving exact technical contracts."
                )
            max_tok = max_tokens if max_tokens is not None else max(768, min(1536, (len(self_up) // 2) + 384))
            return ("local_infuser", sys_p, usr_p, max_tok)
        if level == 0:
            sys_p = (
                f"{id_prefix}"
                "You turn one base section into an independent, self-contained factoid specification leaf. "
                "Output ONLY the clean factoid leaf itself — NEVER echo prompt headers "
                "(ABOVE_LEFT:, ABOVE_RIGHT:, ABOVE_EDGE:, STORED_LOCAL_UP:) and NEVER wrap prose in ```python fences."
            )
            usr_p = (
                f"[Local Infuse 2->1 Factoid Leaf L0 #{index}]\n"
                f"{above_block}\n\n"
                f"STORED_LOCAL_UP:\n{self_up}\n\n"
                "Turn STORED_LOCAL_UP into an independent, self-contained factoid specification unit: "
                "if STORED_LOCAL_UP contains concrete technical requirements (constants, formulas, structs, functions, invariants), "
                "preserve every single exact technical detail verbatim AND explicitly inline any global/super-local constants, types, "
                "endianness, or error classes from the covering context above that this section depends on so a reader given ONLY this leaf "
                "has complete context. If STORED_LOCAL_UP is mostly narrative filler with only 0-1 small rules, emit a compact, honest factoid "
                "stating only the retained rule (if any) plus relevant global context in a few crisp lines (do NOT pad filler or invent fake APIs). "
                "Never echo ABOVE_LEFT:/ABOVE_RIGHT:/ABOVE_EDGE:/STORED_LOCAL_UP: and never wrap prose in ```python fences."
            )
        else:
            sys_p = (
                f"{id_prefix}"
                "You synthesize covering architectural directives into one super-local specification node. "
                "Output ONLY the clean infused node itself — NEVER echo input prompt labels "
                "(such as ABOVE_LEFT:, ABOVE_RIGHT:, ABOVE_EDGE:, or STORED_LOCAL_UP:) and NEVER wrap prose in a ```python code fence."
            )
            usr_p = (
                f"[Local Infuse 2->1 L{level} #{index}]\n"
                f"{above_block}\n\n"
                f"STORED_LOCAL_UP:\n{self_up}\n\n"
                "Synthesize the covering context above with STORED_LOCAL_UP into one cohesive, self-contained super-local node. "
                "Preserve every exact constant, signature, formula, error class, and cross-section coupling verbatim, "
                "weave in relevant global invariants, and start directly with the content "
                "(do NOT repeat ABOVE_LEFT/ABOVE_RIGHT/ABOVE_EDGE/STORED_LOCAL_UP labels or wrap markdown prose in ```python fences)."
            )
        max_tok = max_tokens if max_tokens is not None else max(768, min(1536, (len(self_up) // 2) + 384))
        return ("local_infuser", sys_p, usr_p, max_tok)

    @staticmethod
    def _clean_local_infuser_output(raw: str) -> str:
        """Strip accidental prompt-label echoes or markdown-in-python wrappers from local_infuser output."""
        text = raw.strip()
        if not text:
            return text
        if text.startswith("```python\n") and text.endswith("\n```"):
            inner = text[len("```python\n") : -len("\n```")].strip()
            if re.search(r"(?m)^(?:##+ |\*\*|- )", inner) and not re.search(r"(?m)^(?:def |class |import |from )", inner):
                text = inner
        m_hdr = re.match(
            r"^(?:\*\*)?(?:Infused\s+(?:Section\s+)?Specification|Clean\s+Infused\s+Section)\s*:?(?:\*\*)?\s*\n+",
            text,
            flags=re.IGNORECASE,
        )
        if m_hdr:
            text = text[m_hdr.end() :].strip()
        if re.match(
            r"^(?:ABOVE_LEFT|ABOVE_RIGHT|ABOVE_EDGE|PARENT_DIRECTIVE|THIS_BRANCH_SUMMARY|SIBLING_CONTEXT):",
            text,
        ):
            parts = re.split(
                r"(?m)^(?:ABOVE_LEFT|ABOVE_RIGHT|ABOVE_EDGE|STORED_LOCAL_UP|PARENT_DIRECTIVE|THIS_BRANCH_SUMMARY|SIBLING_CONTEXT):\s*\n?",
                text,
            )
            non_empty = [p.strip() for p in parts if p.strip()]
            if non_empty:
                text = non_empty[-1]
        elif text.startswith("STORED_LOCAL_UP:"):
            text = text[len("STORED_LOCAL_UP:") :].strip()
        return text

    def local_mixer(self, left: str, right: str, backend: LLMBackend, level: int, index: int) -> str:
        role, sys_p, usr_p, max_tok = self._local_mixer_item(
            left, right, level, index, module_identity=self.module_identity, pyramid_mode=self.pyramid_mode
        )
        return backend.complete(role, sys_p, usr_p, max_new_tokens=max_tok).strip()

    def global_mixer(self, left: str, right: str, backend: LLMBackend, level: int, index: int) -> str:
        role, sys_p, usr_p, max_tok = self._global_mixer_item(
            left, right, level, index, module_identity=self.module_identity, pyramid_mode=self.pyramid_mode
        )
        return backend.complete(role, sys_p, usr_p, max_new_tokens=max_tok).strip()

    def global_infuser(
        self,
        parent_directive: str,
        branch_up: str,
        backend: LLMBackend,
        level: int,
        index: int,
        sibling_up: Optional[str] = None,
    ) -> str:
        role, sys_p, usr_p, max_tok = self._global_infuser_item(
            parent_directive,
            branch_up,
            level,
            index,
            sibling_up=sibling_up,
            module_identity=self.module_identity,
            pyramid_mode=self.pyramid_mode,
        )
        return self._clean_local_infuser_output(backend.complete(role, sys_p, usr_p, max_new_tokens=max_tok))

    def local_infuser(
        self,
        left_above: Optional[str],
        right_above: Optional[str],
        self_up: str,
        backend: LLMBackend,
        level: int,
        index: int,
    ) -> str:
        """Paradigm 1B `2 -> 1` lower-centered infuser: covering above node(s) + stored `self_up` -> 1 infused node."""
        role, sys_p, usr_p, max_tok = self._local_infuser_item(
            left_above,
            right_above,
            self_up,
            level,
            index,
            module_identity=self.module_identity,
            pyramid_mode=self.pyramid_mode,
        )
        return self._clean_local_infuser_output(backend.complete(role, sys_p, usr_p, max_new_tokens=max_tok))

    def forward(self, text: str, backend: LLMBackend, task_directive: str = "") -> PyramidResult:
        sections = slice_sections(text, self.section_size, overlap_ratio=self.overlap_ratio)
        k = len(sections)
        counts = {"local_up": 0, "global_up": 0, "global_down": 0, "local_down": 0}
        local_calls_per_layer: List[int] = []
        batched_steps = 0

        if k <= 1 or self.section_size <= 0:
            single = sections[0] if sections else ""
            infused_single = f"{task_directive}\n{single}".strip() if task_directive else single
            return PyramidResult(
                sections=sections,
                local_depth_used=0,
                global_depth_used=0,
                local_up=[list(sections)],
                global_up=[list(sections)],
                global_down=[[infused_single]],
                local_down=[[infused_single]],
                apex=single,
                overview=single,
                call_counts=counts,
                local_infusion_calls_per_layer=[],
                batched_steps=0,
                overlap_ratio=self.overlap_ratio,
            )

        # Way Up - Local Phase (stride 1, K -> K-1 -> ... -> K-d), 1 parallel batch per layer
        d = min(self.local_depth, max(0, k - 1))
        local_up: List[List[str]] = [list(sections)]
        for lvl in range(1, d + 1):
            prev = local_up[lvl - 1]
            items = [
                self._local_mixer_item(
                    prev[idx],
                    prev[idx + 1],
                    lvl,
                    idx,
                    module_identity=self.module_identity,
                    pyramid_mode=self.pyramid_mode,
                )
                for idx in range(len(prev) - 1)
            ]
            nxt = [r.strip() for r in _run_batch(backend, items)]
            counts["local_up"] += len(items)
            batched_steps += 1
            local_up.append(nxt)

        # Way Up - Global Phase (stride 2 halving; odd trailing element carried cleanly), 1 parallel batch per layer
        global_up: List[List[str]] = [list(local_up[d])]
        g_lvl = 0
        while len(global_up[-1]) > 1:
            g_lvl += 1
            cur = global_up[-1]
            n = len(cur)
            items = [
                self._global_mixer_item(
                    cur[2 * idx],
                    cur[2 * idx + 1],
                    g_lvl,
                    idx,
                    module_identity=self.module_identity,
                    pyramid_mode=self.pyramid_mode,
                )
                for idx in range(n // 2)
            ]
            nxt = [r.strip() for r in _run_batch(backend, items)]
            counts["global_up"] += len(items)
            batched_steps += 1
            if n % 2 == 1:
                nxt.append(cur[-1])
            global_up.append(nxt)

        g = len(global_up) - 1
        apex = global_up[g][0]
        overview_parts = [f"APEX: {apex}"]
        if g >= 1 and len(global_up[g - 1]) > 1:
            overview_parts.append("TOP_BRANCHES: " + " | ".join(global_up[g - 1]))
        overview = "\n".join(overview_parts)

        # Way Down - Global Infusion (1 -> 1 per branch with optional sibling context), 1 parallel batch per layer
        global_down: List[List[str]] = [[] for _ in range(g + 1)]
        top_seed = f"{task_directive}\n{apex}".strip() if task_directive else apex
        global_down[g] = [top_seed]
        for lvl in range(g, 0, -1):
            above = global_down[lvl]
            below_up = global_up[lvl - 1]
            n = len(below_up)
            items = []
            for child_idx in range(n):
                parent_node = above[child_idx // 2]
                sibling_node = (
                    below_up[child_idx + 1]
                    if (child_idx % 2 == 0 and child_idx + 1 < n)
                    else (below_up[child_idx - 1] if child_idx % 2 == 1 else None)
                )
                items.append(
                    self._global_infuser_item(
                        parent_node,
                        below_up[child_idx],
                        lvl - 1,
                        child_idx,
                        sibling_up=sibling_node,
                        module_identity=self.module_identity,
                        pyramid_mode=self.pyramid_mode,
                    )
                )
            below_down = [self._clean_local_infuser_output(r) for r in _run_batch(backend, items)]
            counts["global_down"] += len(items)
            batched_steps += 1
            global_down[lvl - 1] = below_down

        # Way Down - Local Infusion (Paradigm 1B 2 -> 1 lower-centered mirror), 1 parallel batch per layer
        local_down: List[List[str]] = [[] for _ in range(d + 1)]
        local_down[d] = list(global_down[0])
        for lvl in range(d, 0, -1):
            above = local_down[lvl]
            below_up = local_up[lvl - 1]
            m = len(above)
            assert len(below_up) == m + 1
            items = []
            for idx in range(m + 1):
                if idx == 0:
                    l_abv, r_abv = above[0], None
                elif idx == m:
                    l_abv, r_abv = None, above[m - 1]
                else:
                    l_abv, r_abv = above[idx - 1], above[idx]
                items.append(
                    self._local_infuser_item(
                        l_abv,
                        r_abv,
                        below_up[idx],
                        lvl - 1,
                        idx,
                        module_identity=self.module_identity,
                        pyramid_mode=self.pyramid_mode,
                    )
                )
            below_down = [self._clean_local_infuser_output(r) for r in _run_batch(backend, items)]
            counts["local_down"] += len(items)
            batched_steps += 1
            local_down[lvl - 1] = below_down
            local_calls_per_layer.append(len(items))

        return PyramidResult(
            sections=sections,
            local_depth_used=d,
            global_depth_used=g,
            local_up=local_up,
            global_up=global_up,
            global_down=global_down,
            local_down=local_down,
            apex=apex,
            overview=overview,
            call_counts=counts,
            local_infusion_calls_per_layer=local_calls_per_layer,
            batched_steps=batched_steps,
            overlap_ratio=self.overlap_ratio,
        )


@dataclass
class Core:
    name: str
    section_size: int = 0
    local_depth: int = 0
    module_identity: str = ""
    pyramid_mode: str = "digestion"
    overlap_ratio: float = 0.5
    private_stack: List[str] = field(default_factory=list)
    public_stack: List[str] = field(default_factory=list)
    pyramid: Pyramid = field(init=False)

    def __post_init__(self) -> None:
        self.pyramid = Pyramid(
            section_size=self.section_size,
            local_depth=self.local_depth,
            role_label=self.name,
            module_identity=self.module_identity,
            overlap_ratio=self.overlap_ratio,
            pyramid_mode=self.pyramid_mode,
        )


_TASK_SPEC_MARKER = "=== TASK_SPEC ==="


def _extract_marked_block(text: str, marker: str) -> str:
    """Extract a `=== MARKER ===` section up to the next `=== ... ===` section or message header."""
    if marker not in text:
        return ""
    after = text.split(marker, 1)[1]
    m_msg = re.search(r"\n\[From [^\n]+\|\s*respond_to=", after)
    if m_msg:
        after = after[: m_msg.start()]
    m_sec = re.search(r"\n=== [A-Z0-9_]+ ===", after)
    if m_sec:
        after = after[: m_sec.start()]
    return after.strip()


def _extract_task_spec(text: str) -> str:
    """Extract the verbatim TASK_SPEC block if present, else return empty string."""
    return _extract_marked_block(text, _TASK_SPEC_MARKER)


def _extract_answer_canvas(text: str) -> str:
    """Extract the `=== ANSWER_CANVAS ===` header block if present."""
    body = _extract_marked_block(text, _ANSWER_CANVAS_MARKER)
    return f"{_ANSWER_CANVAS_MARKER}\n{body}" if body else ""


def _extract_projected_leaves(text: str) -> str:
    """Extract `=== PROJECTED_FACTOID_LEAVES ===` or `=== TRIAGE_DISPATCH_PARCELS ===` if present."""
    body = _extract_marked_block(text, _PROJECTED_LEAVES_MARKER)
    if body:
        return f"{_PROJECTED_LEAVES_MARKER}\n{body}"
    body_t = _extract_marked_block(text, _TRIAGE_PARCELS_MARKER)
    if body_t:
        return f"{_TRIAGE_PARCELS_MARKER}\n{body_t}"
    return ""


def _strip_task_spec(text: str) -> str:
    """Remove any trailing TASK_SPEC section from `text`."""
    if _TASK_SPEC_MARKER not in text:
        return text.strip()
    return text.split(_TASK_SPEC_MARKER, 1)[0].strip()


def _strip_projected_blocks(text: str) -> str:
    """Remove trailing projected leaves, triage parcels, answer canvas, or legacy task spec blocks."""
    out = text
    for marker in (_PROJECTED_LEAVES_MARKER, _TRIAGE_PARCELS_MARKER, _ANSWER_CANVAS_MARKER, _TASK_SPEC_MARKER):
        if marker in out:
            out = out.split(marker, 1)[0]
    return out.strip()


def _format_leaves_block(leaves: List[str], marker: str = _PROJECTED_LEAVES_MARKER, label: str = "Leaf") -> str:
    if not leaves:
        return ""
    body = "\n\n".join(f"[{label} {i}]\n{leaf.strip()}" for i, leaf in enumerate(leaves))
    return f"{marker}\n{body}"


class Trinity:
    """Standardized 3-Core engine (`state`, `context`, `service`) inside every `Module`."""

    def __init__(
        self,
        module_name: str,
        section_size: int,
        local_depth: int,
        initial_rcg: str = "",
        module_identity: str = "",
        pyramid_mode: str = "digestion",
        commons_shelf: Optional[Dict[str, str]] = None,
        aor: str = "",
        parent_module: str = "",
        doc_form: str = "",
    ) -> None:
        self.module_name = module_name
        self.parent_module = parent_module
        self.telemetry_name = f"{parent_module}.{module_name}" if parent_module else module_name
        self.aor = aor
        self.doc_form = doc_form
        self.module_identity = module_identity
        self.pyramid_mode = pyramid_mode if pyramid_mode in ("digestion", "triage") else "digestion"
        self.commons_shelf: Optional[Dict[str, str]] = commons_shelf
        self.state = Core("state", section_size=0, local_depth=0)
        self.context = Core("context", section_size=0, local_depth=0)
        self.service = Core(
            "service",
            section_size=section_size,
            local_depth=local_depth,
            module_identity=module_identity,
            pyramid_mode=self.pyramid_mode,
        )
        self._active_projected_leaves: str = ""
        self._active_answer_canvas: str = ""
        if initial_rcg:
            self.state.private_stack.append(initial_rcg)
            self.state.public_stack.append(initial_rcg)

    def step(
        self,
        role_brief: str,
        inbox: List[Message],
        backend: LLMBackend,
        tick: int,
        tool_hook: Optional[Callable[[str, List[Message]], Tuple[bool, str]]] = None,
    ) -> Tuple[List[Message], Optional[PyramidResult]]:
        state_msgs = [m.to_plain() for m in inbox if m.kind == "state"]
        ctx_msgs = [m.to_plain() for m in inbox if m.kind == "context"]
        svc_msgs = [m for m in inbox if m.kind == "service"]

        # 1. State Core: maintain module RCG & active state
        prev_state = "\n".join(self.state.private_stack[-2:])
        prev_svc = self.service.public_stack[-1] if self.service.public_stack else ""
        state_prompt = (
            f"Module: {self.module_name} (tick {tick})\n"
            f"Role: {role_brief}\n"
            f"Previous RCG/State:\n{prev_state}\n"
            f"Recent Service Output:\n{prev_svc[:400]}\n"
            f"Incoming State Messages:\n{chr(10).join(state_msgs) or 'none'}\n"
            "Summarize the current module RCG (components, active status, addresses) in 3-5 plain-language lines."
        )
        id_prefix = f"Module Identity: {self.module_identity}\n" if self.module_identity else ""
        new_state = backend.complete(
            f"{self.telemetry_name}.state",
            f"{id_prefix}You maintain a module's Reflective Call Graph (RCG) and active state in crisp plain language.",
            state_prompt,
            max_new_tokens=200,
        ).strip()
        self.state.private_stack.append(new_state)
        self.state.public_stack.append(new_state)

        # 2. Context Core: integrate sibling Core stacks & invariants
        prev_ctx = self.context.private_stack[-1] if self.context.private_stack else ""
        incoming_contacts: List[str] = []
        for m in svc_msgs:
            for c in m.suggested_contacts:
                if c not in incoming_contacts:
                    incoming_contacts.append(c)
        ctx_prompt = (
            f"Module: {self.module_name} (tick {tick})\n"
            f"State Summary:\n{new_state}\n"
            f"Previous Context:\n{prev_ctx}\n"
            f"Incoming Context Messages:\n{chr(10).join(ctx_msgs) or 'none'}\n"
            f"Incoming Service Senders: {[m.sender for m in svc_msgs]}\n"
            f"Incoming Suggested Contacts: {incoming_contacts or 'none'}\n"
            "State the active situational constraints and routing invariants in 3-5 plain-language lines."
        )
        new_ctx = backend.complete(
            f"{self.telemetry_name}.context",
            f"{id_prefix}You distill situational constraints and invariants for the Service Core in plain language.",
            ctx_prompt,
            max_new_tokens=200,
        ).strip()
        self.context.private_stack.append(new_ctx)
        self.context.public_stack.append(new_ctx)

        # 3. Service Core: run Paradigm 1B Pyramid over payload + tool_hook if present
        if not svc_msgs:
            return [], None

        combined_payload = "\n\n".join(f"[From {m.sender} | respond_to={m.response_recipients}]\n{m.payload}" for m in svc_msgs)
        canon_mod = _normalize_module_name(self.module_name)
        extracted_leaves = _extract_projected_leaves(combined_payload)
        if extracted_leaves and not (
            canon_mod == "coder_module"
            and self._active_projected_leaves.startswith(_PROJECTED_LEAVES_MARKER)
            and extracted_leaves.startswith(_TRIAGE_PARCELS_MARKER)
        ):
            self._active_projected_leaves = extracted_leaves
        extracted_canvas = _extract_answer_canvas(combined_payload)
        if extracted_canvas and not (
            canon_mod == "coder_module"
            and self._active_answer_canvas
            and len(self._active_answer_canvas) > len(extracted_canvas)
        ):
            self._active_answer_canvas = extracted_canvas
        active_leaves = (
            self._active_projected_leaves
            if (canon_mod == "coder_module" and self._active_projected_leaves.startswith(_PROJECTED_LEAVES_MARKER))
            else (extracted_leaves or self._active_projected_leaves)
        )
        active_canvas = self._active_answer_canvas or extracted_canvas

        pyr_res = self.service.pyramid.forward(combined_payload, backend, task_directive="")

        tool_report = ""
        tool_passed = None
        if tool_hook is not None:
            tool_passed, tool_report = tool_hook(combined_payload, svc_msgs)

        leaves = pyr_res.local_down[0] if pyr_res.local_down else []
        if canon_mod == "coder_module" and active_leaves:
            infused_joined = ""
        elif leaves:
            if canon_mod.endswith("_cluster_liaison"):
                leaf_budget = 6000
            elif canon_mod == "logistics_module":
                leaf_budget = 9000
            elif canon_mod == "coder_module":
                leaf_budget = 1500 if "VERDICT: FAIL" in combined_payload else 9000
            elif canon_mod == "output_module":
                leaf_budget = 1500
            else:
                leaf_budget = 16000
            per_leaf_cap = max(240, leaf_budget // len(leaves))
            infused_joined = "\n\n".join(
                f"[{i}] {leaf[:per_leaf_cap].rstrip()}" + ("..." if len(leaf) > per_leaf_cap else "")
                for i, leaf in enumerate(leaves)
            )
        else:
            infused_joined = ""

        extra_context_parts: List[str] = []
        if canon_mod == "coder_module":
            if "VERDICT: FAIL" in combined_payload:
                diag_block = _strip_projected_blocks(combined_payload)
                extra_context_parts.append(f"Latest Lab Failure & Previous Candidate:\n{diag_block}")
            if active_leaves:
                extra_context_parts.append(active_leaves)
            if active_canvas:
                extra_context_parts.append(active_canvas)
            action_line = (
                "Emit a brief 3-line [SITREP] header and then IMMEDIATELY one complete, pure-stdlib Python module inside a single ```python ... ``` fenced block "
                "(compact code, zero docstrings, NEVER use `pass`/`...`/TODO placeholders—implement EVERY function completely including write_pack, read_pack, verify_pack, diff_packs, and include all imports: hashlib, io, random, struct, time, zlib, dataclasses, pathlib, typing) "
                "implementing ALL 19 REQUIRED_SYMBOLS in ANSWER_CANVAS plus Section 7 verify_pack and diff_packs "
                "(fixing every failure if VERDICT: FAIL is present). "
                "End with NEXT_RECEIVER: lab_module and SUGGESTED_CONTACTS: none."
            )
        elif canon_mod == "output_module":
            clean_in = _strip_projected_blocks(combined_payload)
            if clean_in:
                extra_context_parts.append(f"Verified Input Payload:\n{clean_in}")
            if active_canvas:
                extra_context_parts.append(active_canvas)
            action_line = (
                "Emit the final deliverable containing the exact test verdict summary (including '10/10 tests passed' if present) "
                "and the verified ```python ... ``` module verbatim, followed by NEXT_RECEIVER: none and "
                "SUGGESTED_CONTACTS: <comma-separated modules or none>."
            )
        elif canon_mod == "lab_module":
            if self.commons_shelf:
                shelf_keys = ", ".join(sorted(self.commons_shelf.keys()))
                extra_context_parts.append(f"Lab Commons Shelf Available Keys: {shelf_keys}")
            action_line = (
                "Summarize the deterministic Lab verification verdict and diagnostics concisely, followed by "
                "NEXT_RECEIVER: <module_name> and SUGGESTED_CONTACTS: <comma-separated modules or none>."
            )
        elif canon_mod == "logistics_module":
            sub_reports = getattr(self, "_active_sub_reports", "")
            if sub_reports:
                extra_context_parts.append(sub_reports)
            if active_canvas:
                extra_context_parts.append(active_canvas)
            action_line = (
                "Consolidate the triage `local_down[0]` parcel slips (`[PARCEL SLIP | LEAD: ... | VERIFY: ... | DEPENDS_ON: ... | ETA_TICKS: ...]`), "
                "cross-section dependencies, and routing budget into a concise dispatch brief. "
                "End with explicit routing lines:\n"
                "NEXT_RECEIVER: <coder_module|lab_module|output_module>\n"
                "RESPOND_TO: <comma-separated modules or none>\n"
                "SUGGESTED_CONTACTS: <comma-separated modules or none>\n"
                "ETA_TICKS: <integer>"
            )
        if canon_mod == "input_module":
            action_line = (
                "As G-2 Intelligence & Reconnaissance, emit standardized form `[INTSUM]` with 5 crisp sections "
                "(1. Objective & Scope · 2. Hard Invariants & Constants · 3. Key Structures & APIs · "
                "4. Answer Canvas Notes · 5. NEXT_RECEIVER & SUGGESTED_CONTACTS) plus "
                "`=== PROJECTED_FACTOID_LEAVES ===` and `=== ANSWER_CANVAS ===` for `logistics_module`. "
                "Include `NEXT_RECEIVER: logistics_module` and `SUGGESTED_CONTACTS:`."
            )
        elif canon_mod == "coder_cluster_liaison":
            action_line = (
                "This is a Software Engineering & Algorithm Synthesis Mind (STAFF_REPORT is strictly a document structure label for Python code synthesis routing). "
                "As `coder_cluster_liaison` (AOR: Python synthesis scope & PlanPlan sub_node partitioning for `coder_module`), "
                "emit a concise `[STAFF_REPORT]` strictly anchored to the software specification and `ANSWER_CANVAS` symbols in the input "
                "(NEVER invent physical inventory, warehouses, shipping, reagents, or manufacturing batches). "
                "Partition ALL `ANSWER_CANVAS` `REQUIRED_SYMBOLS` into 4 cohesive, dependency-ordered PlanPlan `sub_node` groups "
                "(recommended canonical split for packfile tasks: `constants_and_types`, `gear_cdc`, `pack_io`, `verify_and_diff`) "
                "using EXACTLY one line per group in this format (strictly use `super_node`, `sub_node`, `co-node` — NEVER socio-familial terms):\n"
                "SUB_NODE: <slug> | SYMBOLS: <comma-separated exact symbols> | DEPS: <comma-separated prior sub_node slugs or none> | BRIEF: <one-line contract>\n"
                "Every required symbol MUST appear once and only once across `SUB_NODE:` lines. End with `ETA_TICKS`, `FUND_SHARE`, `PRIORITY`."
            )
        elif canon_mod.endswith("_cluster_liaison"):
            action_line = (
                f"This is a Software Engineering & Algorithm Synthesis Mind (labels like STAFF_REPORT/OPORD are strictly document structure labels for software code synthesis & unit-test routing). "
                f"As internal software liaison `{self.module_name}` (AOR: {self.aor or role_brief}), "
                "emit a concise `[STAFF_REPORT]` strictly anchored to the software specification, Python functions, constants, binary formats, and `ANSWER_CANVAS` symbols in the input "
                "(NEVER invent physical inventory, warehouses, shipping, reagents, manufacturing batches, or email/SMS teams). "
                "Assess scope, invariants/dependencies, `ANSWER_CANVAS` gaps, and recommended `ETA_TICKS`, `FUND_SHARE`, `PRIORITY`, and `RESPOND_TO` weights for `logistics_module` HQ."
            )
        elif canon_mod == "logistics_module":
            action_line = (
                "This is a Software Engineering & Algorithm Synthesis Mind (G-3/G-4/OPORD/FRAGO/STAFF_REPORT/PARCEL SLIP are strictly document structure labels for routing Python code synthesis & unit-test verification between `coder_module`, `lab_module`, and `output_module`). "
                "As Operations & Dispatch HQ, integrate `=== CLUSTER_LIAISON_REPORTS ===` "
                "(`coder_cluster_liaison`, `lab_cluster_liaison`, `output_cluster_liaison`). "
                "CRITICAL: Every claim MUST refer strictly to the software specification, Python functions, constants, data structures, binary formats, and `ANSWER_CANVAS` symbols in the input. "
                "NEVER invent physical inventory, warehouses, shipping, reagents, manufacturing batches, or email/SMS teams. "
                "When `input_module` delivers a software specification requiring Python code synthesis for `ANSWER_CANVAS`, `logistics_module` MUST stamp `NEXT_RECEIVER: coder_module` and `RESPOND_TO: lab_module, output_module`. "
                "(Only set `NEXT_RECEIVER: output_module` if the task is purely a coordination question requiring zero code/verification or `VERDICT: PASS` is already present.) "
                "Synthesize a standardized 5-paragraph `[OPORD]` (1. Situation · 2. Mission · 3. Execution · 4. Sustainment/Resources · 5. Command & Signal) — or `[FRAGO]` if `VERDICT: FAIL` is present — "
                "anchoring to the `ANSWER_CANVAS` symbols, preserving the `SUB_NODE: <slug> | SYMBOLS: ... | DEPS: ... | BRIEF: ...` partition lines from `coder_cluster_liaison` in Paragraph 3 (strictly using `super_node`/`sub_node`/`co-node`), and end with plain un-bolded routing lines:\n"
                "NEXT_RECEIVER: coder_module\n"
                "RESPOND_TO: lab_module, output_module\n"
                "ETA_TICKS: <integer>\n"
                "PRIORITY: <float 0.0-1.0>\n"
                "FUND_SHARE: <float 0.0-1.0>\n"
                "SUGGESTED_CONTACTS: <comma-separated modules or none>"
            )
        elif canon_mod == "coder_module":
            action_line = (
                "Emit a brief 3-line [SITREP] header and IMMEDIATELY one complete, pure-stdlib Python module inside a single ```python ... ``` block "
                "(compact code, zero docstrings, NEVER use `pass`/`...`/TODO placeholders—implement EVERY function body completely including "
                "gear_table, mask_for_average, iter_fixed, iter_cdc, iter_content_defined, write_pack, read_pack, verify_pack, diff_packs). "
                "Include all stdlib imports (hashlib, io, os, random, struct, time, zlib, dataclasses, pathlib, typing). "
                "In iter_cdc check cut condition per byte inside the loop and flush trailing buf at EOF in iter_fixed and iter_cdc. "
                "Fix every failure if VERDICT: FAIL is present. End with NEXT_RECEIVER: lab_module and SUGGESTED_CONTACTS: none."
            )
        elif canon_mod == "lab_module":
            action_line = (
                "As Proving Ground & Technical Archive, emit standardized `[TESTREP]` reporting `VERDICT: PASS` or `VERDICT: FAIL`, "
                "deterministic verification diagnostics, and repair deltas. Route `PASS` to `output_module` and `FAIL` to `coder_module`."
            )
        elif canon_mod == "output_module":
            action_line = (
                "Emit standardized `[DISPATCH]` containing the exact test verdict summary (including '10/10 tests passed' if present) "
                "and the verified ```python ... ``` module verbatim, followed by NEXT_RECEIVER: none and SUGGESTED_CONTACTS: none."
            )
        else:
            action_line = f"Emit a concise structured response for AOR: {self.aor or role_brief}."
        extra_context = ("\n\n" + "\n\n".join(extra_context_parts) + "\n") if extra_context_parts else ""
        svc_max_tokens = (
            800
            if canon_mod.endswith("_cluster_liaison")
            else (
                1400
                if canon_mod == "logistics_module"
                else (2000 if canon_mod in ("coder_module", "output_module") else 2200)
            )
        )

        overview_text = (
            pyr_res.overview[:450].rstrip() + "..."
            if canon_mod == "coder_module" and active_leaves and len(pyr_res.overview) > 450
            else pyr_res.overview
        )
        infused_block = (
            f"Infused Sections (local_down[0], count={len(leaves)}):\n{infused_joined}\n"
            if infused_joined
            else ""
        )
        svc_prompt = (
            f"Module: {self.module_name} (tick {tick})\n"
            f"Role: {role_brief}\n"
            f"State RCG:\n{new_state}\n"
            f"Context Invariants:\n{new_ctx}\n"
            f"Pyramid Overview:\n{overview_text}\n"
            + infused_block
            + (f"Tool Execution Result (passed={tool_passed}):\n{tool_report}\n" if tool_hook is not None else "")
            + extra_context
            + f"\n{action_line}"
        )
        svc_out = backend.complete(
            f"{self.telemetry_name}.service",
            f"{id_prefix}You execute the Service Core of a standardized module in a Multi-Module Mind (Mix of Experts / MoE).",
            svc_prompt,
            max_new_tokens=svc_max_tokens,
        ).strip()
        self.service.private_stack.append(svc_out)
        self.service.public_stack.append(svc_out)

        outbound = self._route_outbound(svc_out, svc_msgs, tick, tool_passed, tool_report, pyr_res=pyr_res)
        return outbound, pyr_res

    def _route_outbound(
        self,
        svc_out: str,
        svc_msgs: List[Message],
        tick: int,
        tool_passed: Optional[bool],
        tool_report: str,
        pyr_res: Optional[PyramidResult] = None,
    ) -> List[Message]:
        msgs = self._route_outbound_inner(svc_out, svc_msgs, tick, tool_passed, tool_report, pyr_res)
        sender = _normalize_module_name(self.module_name)
        is_fail = any("VERDICT: FAIL" in m.payload for m in svc_msgs) or ("VERDICT: FAIL" in str(svc_out)) or (tool_passed is False)
        for m in msgs:
            m.sender = _normalize_module_name(m.sender)
            m.receiver = _normalize_module_name(m.receiver)
            if not m.doc_form:
                if sender == "input_module":
                    m.doc_form = "INTSUM"
                elif sender == "logistics_module":
                    m.doc_form = "FRAGO" if is_fail else "OPORD"
                elif sender == "coder_module":
                    m.doc_form = "SITREP"
                elif sender == "lab_module":
                    m.doc_form = "TESTREP"
                elif sender == "output_module":
                    m.doc_form = "DISPATCH"
                elif sender.endswith("_cluster_liaison"):
                    m.doc_form = "STAFF_REPORT"
        return msgs

    def _route_outbound_inner(
        self,
        svc_out: str,
        svc_msgs: List[Message],
        tick: int,
        tool_passed: Optional[bool],
        tool_report: str,
        pyr_res: Optional[PyramidResult] = None,
    ) -> List[Message]:
        sender = _normalize_module_name(self.module_name)
        last_in = svc_msgs[-1]
        last_in_sender = _normalize_module_name(last_in.sender)
        suggested = parse_suggested_contacts(svc_out)
        eta_ticks = _parse_scalar_meta(svc_out, "ETA_TICKS", int, 1)
        priority = _parse_scalar_meta(svc_out, "PRIORITY", float, 1.0)
        fund_share = _parse_scalar_meta(svc_out, "FUND_SHARE", float, 1.0)

        if sender == "input_module":
            leaves = pyr_res.local_down[0] if (pyr_res is not None and pyr_res.local_down) else []
            leaves_block = _format_leaves_block(leaves, _PROJECTED_LEAVES_MARKER, "Leaf")
            canvas_block = _extract_answer_canvas(last_in.payload) or self._active_answer_canvas or AnswerCanvas().to_plain()
            parts = [_strip_projected_blocks(svc_out)]
            if leaves_block:
                parts.append(leaves_block)
            if canvas_block:
                parts.append(canvas_block)
            payload = "\n\n".join(p for p in parts if p)
            return [
                Message(
                    sender,
                    "logistics_module",
                    "service",
                    ["output_module"],
                    payload,
                    tick=tick,
                    priority=priority,
                    eta_ticks=eta_ticks,
                    fund_share=fund_share,
                    suggested_contacts=suggested,
                )
            ]
        if sender == "logistics_module":
            canvas_block = _extract_answer_canvas(last_in.payload) or self._active_answer_canvas or AnswerCanvas().to_plain()
            leaves_in = _extract_projected_leaves(last_in.payload) or self._active_projected_leaves
            m_next = re.search(r"(?im)^[ \t\*\-]*NEXT_RECEIVER[\*\s]*:[\*\s`]*([a-z_]+)", svc_out)
            parsed_target = _normalize_module_name(m_next.group(1).strip().lower()) if m_next else ""
            valid_targets = ("coder_module", "lab_module", "output_module")
            if last_in_sender == "input_module":
                target = parsed_target if parsed_target in valid_targets else "coder_module"
                requires_code = (
                    ("REQUIRED_SYMBOLS:" in canvas_block)
                    or ("```python" in canvas_block)
                    or ("Python module" in canvas_block)
                )
                if target == "output_module" and requires_code and "```python" not in svc_out:
                    target = "coder_module"
                recips = _parse_module_list_line(svc_out, "RESPOND_TO") or ["lab_module", "output_module"]
                triage_leaves = pyr_res.local_down[0] if (pyr_res is not None and pyr_res.local_down) else []
                parcels_block = (
                    _format_leaves_block(triage_leaves, _TRIAGE_PARCELS_MARKER, "Parcel")
                    if len(triage_leaves) > 1 or (triage_leaves and "[PARCEL SLIP" in triage_leaves[0])
                    else leaves_in
                )
                parts = [_strip_projected_blocks(svc_out)]
                if parcels_block:
                    parts.append(parcels_block)
                if canvas_block:
                    parts.append(canvas_block)
                payload = "\n\n".join(p for p in parts if p)
            elif last_in_sender == "coder_module":
                target = parsed_target if parsed_target in valid_targets else "lab_module"
                recips = _parse_module_list_line(svc_out, "RESPOND_TO") or ["coder_module", "output_module"]
                payload = last_in.payload
            elif last_in_sender == "lab_module":
                if "VERDICT: PASS" in last_in.payload or "PASSED" in last_in.payload:
                    target = parsed_target if parsed_target in ("output_module",) else "output_module"
                    recips = []
                    payload = last_in.payload
                else:
                    target = parsed_target if parsed_target in valid_targets else "coder_module"
                    recips = _parse_module_list_line(svc_out, "RESPOND_TO") or ["lab_module", "output_module"]
                    parts = [_strip_projected_blocks(last_in.payload)]
                    if leaves_in:
                        parts.append(leaves_in)
                    if canvas_block:
                        parts.append(canvas_block)
                    payload = "\n\n".join(p for p in parts if p)
            else:
                target = parsed_target if parsed_target in valid_targets else "output_module"
                recips = _parse_module_list_line(svc_out, "RESPOND_TO")
                if target in ("lab_module", "output_module"):
                    payload = last_in.payload
                else:
                    parts = [_strip_projected_blocks(svc_out)]
                    if leaves_in:
                        parts.append(leaves_in)
                    if canvas_block:
                        parts.append(canvas_block)
                    payload = "\n\n".join(p for p in parts if p)
            return [
                Message(
                    sender,
                    target,
                    "service",
                    recips,
                    payload,
                    tick=tick,
                    priority=priority,
                    eta_ticks=eta_ticks,
                    fund_share=fund_share,
                    suggested_contacts=suggested,
                )
            ]
        if sender == "coder_module":
            return [
                Message(
                    sender,
                    "lab_module",
                    "service",
                    ["coder_module", "output_module"],
                    svc_out,
                    tick=tick,
                    priority=priority,
                    eta_ticks=eta_ticks,
                    fund_share=fund_share,
                    suggested_contacts=suggested,
                )
            ]
        if sender == "lab_module":
            clean_in = _strip_projected_blocks(last_in.payload)
            if tool_passed is True:
                code = extract_python_code(clean_in) or clean_in
                payload = f"VERDICT: PASS\n{tool_report}\n\n```python\n{code}\n```"
                return [
                    Message(
                        sender,
                        "output_module",
                        "service",
                        [],
                        payload,
                        tick=tick,
                        priority=priority,
                        eta_ticks=eta_ticks,
                        fund_share=fund_share,
                        suggested_contacts=suggested,
                    )
                ]
            else:
                prev_code = extract_python_code(clean_in)
                candidate_block = f"```python\n{prev_code}\n```" if prev_code else clean_in[:1500]
                parts = [f"VERDICT: FAIL\n{tool_report}\n\nPREVIOUS_CANDIDATE:\n{candidate_block}"]
                if self._active_answer_canvas:
                    parts.append(self._active_answer_canvas)
                payload = "\n\n".join(parts)
                return [
                    Message(
                        sender,
                        "coder_module",
                        "service",
                        ["lab_module", "output_module"],
                        payload,
                        tick=tick,
                        priority=priority,
                        eta_ticks=eta_ticks,
                        fund_share=fund_share,
                        suggested_contacts=suggested,
                    )
                ]
        if sender.endswith("_cluster_liaison"):
            return [
                Message(
                    sender=sender,
                    receiver="logistics_module",
                    kind="service",
                    doc_form="STAFF_REPORT",
                    response_recipients=["logistics_module"],
                    payload=svc_out,
                    tick=tick,
                    priority=priority,
                    eta_ticks=eta_ticks,
                    fund_share=fund_share,
                    suggested_contacts=suggested,
                )
            ]
        if sender == "output_module":
            return []
        return []


class Module:
    """Standardized module instantiated identically for all 5 modules (and internal sub-modules) of the Mind."""

    def __init__(
        self,
        name: str,
        role_brief: str,
        section_size: int,
        local_depth: int,
        tool_hook: Optional[Callable[[str, List[Message]], Tuple[bool, str]]] = None,
        initial_rcg: str = "",
        module_identity: str = "",
        pyramid_mode: str = "digestion",
        commons_shelf: Optional[Dict[str, str]] = None,
        aor: str = "",
        parent_module: str = "",
        doc_form: str = "",
        sub_modules: Optional[Dict[str, "Module"]] = None,
    ) -> None:
        self.name = name
        self.role_brief = role_brief
        self.module_identity = module_identity or role_brief
        self.section_size = section_size
        self.local_depth = local_depth
        self.pyramid_mode = pyramid_mode if pyramid_mode in ("digestion", "triage") else "digestion"
        self.commons_shelf: Dict[str, str] = commons_shelf if commons_shelf is not None else {}
        self.aor = aor
        self.parent_module = parent_module
        self.doc_form = doc_form
        self.sub_modules: Dict[str, Module] = dict(sub_modules or {})
        self.last_sub_reports: Dict[str, str] = {}
        self.last_sub_pathways: List[Dict[str, Any]] = []
        self._live_recorder: Optional[LiveMindStreamRecorder] = None
        self._live_tracker: Optional[_LiveProgressTracker] = None
        self.tool_hook = tool_hook
        self.inbox: List[Message] = []
        self.outbox: List[Message] = []
        self.trinity = Trinity(
            name,
            section_size=section_size,
            local_depth=local_depth,
            initial_rcg=initial_rcg,
            module_identity=self.module_identity,
            pyramid_mode=self.pyramid_mode,
            commons_shelf=self.commons_shelf,
            aor=self.aor,
            parent_module=self.parent_module,
            doc_form=self.doc_form,
        )
        self.last_pyramid: Optional[PyramidResult] = None

    def query_commons_shelf(self, key: str, default: str = "") -> str:
        """Read an item from the shared Lab Commons Shelf (e.g., `raw_user_input`)."""
        return self.commons_shelf.get(key, default)

    def _run_sub_modules(self, batch: List[Message], backend: LLMBackend, tick: int) -> Tuple[List[Message], str]:
        if not self.sub_modules:
            return batch, ""
        combined_in = "\n\n".join(m.to_plain() for m in batch)
        leaves_blk = _extract_projected_leaves(combined_in)
        canvas_blk = _extract_answer_canvas(combined_in)
        brief_head = _strip_projected_blocks(combined_in)[:2400]
        parts = [brief_head]
        if leaves_blk:
            parts.append(leaves_blk)
        if canvas_blk:
            parts.append(canvas_blk)
        staff_payload = "\n\n".join(p for p in parts if p.strip())

        reports: List[str] = []
        self.last_sub_reports = {}
        self.last_sub_pathways = []
        for sub_name, sub_mod in self.sub_modules.items():
            q_msg = Message(
                sender=self.name,
                receiver=sub_name,
                kind="service",
                doc_form="STAFF_QUERY",
                response_recipients=[self.name],
                payload=staff_payload,
                tick=tick,
            )
            sub_mod.inbox.append(q_msg)
            if self._live_recorder is not None:
                self._live_recorder.record_pathway(
                    tick, self.name, sub_name, "service", len(staff_payload), staff_payload, doc_form="STAFF_QUERY"
                )
            self.last_sub_pathways.append(
                {
                    "tick": tick,
                    "from": self.name,
                    "to": sub_name,
                    "kind": "service",
                    "doc_form": "STAFF_QUERY",
                    "sub_module": sub_name,
                    "chars": len(staff_payload),
                    "preview": staff_payload[:360],
                }
            )
            if self._live_tracker is not None:
                self._live_tracker.start_module(tick, f"{self.name}/{sub_name}", sub_mod.local_depth)
            try:
                sub_msgs = sub_mod.tick_step(backend, tick=tick)
            finally:
                if self._live_tracker is not None:
                    self._live_tracker.finish_module()
            if self._live_recorder is not None and sub_mod.last_pyramid is not None:
                self._live_recorder.record_pyramid_shape(sub_name, sub_mod.last_pyramid)
            rep_txt = (
                sub_msgs[0].payload
                if sub_msgs
                else (sub_mod.trinity.service.public_stack[-1] if sub_mod.trinity.service.public_stack else "")
            )
            self.last_sub_reports[sub_name] = rep_txt
            reports.append(f"[{sub_name}]\n{rep_txt}")
            if self._live_recorder is not None:
                self._live_recorder.record_pathway(
                    tick, sub_name, self.name, "service", len(rep_txt), rep_txt, doc_form="STAFF_REPORT"
                )
            self.last_sub_pathways.append(
                {
                    "tick": tick,
                    "from": sub_name,
                    "to": self.name,
                    "kind": "service",
                    "doc_form": "STAFF_REPORT",
                    "sub_module": sub_name,
                    "chars": len(rep_txt),
                    "preview": rep_txt[:360],
                }
            )

        liaison_block = "=== CLUSTER_LIAISON_REPORTS ===\n" + "\n\n".join(reports)
        self.trinity._active_sub_reports = liaison_block
        return list(batch), liaison_block

    def tick_step(self, backend: LLMBackend, tick: int) -> List[Message]:
        if not self.inbox:
            return []
        batch = list(self.inbox)
        self.inbox.clear()
        if self.sub_modules:
            batch, _ = self._run_sub_modules(batch, backend, tick=tick)
        try:
            msgs, pyr = self.trinity.step(self.role_brief, batch, backend, tick=tick, tool_hook=self.tool_hook)
        finally:
            self.trinity._active_sub_reports = ""
        if pyr is not None:
            self.last_pyramid = pyr
        self.outbox.extend(msgs)
        return msgs


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return max(blocks, key=len).strip()
    if "def iter_fixed" in text and "def gear_table" in text:
        return text.strip()
    return ""


def run_chunker_verification_hook(
    test_suite_source: str,
) -> Callable[[str, List[Message]], Tuple[bool, str]]:
    """Return a deterministic `tool_hook` executing stdlib AST check + all 9 `test_chunker.py` tests."""

    def _hook(combined_payload: str, _msgs: List[Message]) -> Tuple[bool, str]:
        code = extract_python_code(combined_payload)
        if not code:
            return False, "No ```python ... ``` block found in coder payload."
        try:
            tree = ast.parse(code, filename="chunker.py")
            stdlib = sys.stdlib_module_names
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if top not in stdlib:
                            return False, f"Non-stdlib import: {alias.name}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    if top not in stdlib:
                        return False, f"Non-stdlib import-from: {node.module}"
        except SyntaxError as exc:
            return False, f"SyntaxError: {exc}"

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            chunker_path = tmp / "chunker.py"
            test_path = tmp / "test_chunker.py"
            chunker_path.write_text(code, encoding="utf-8")
            test_path.write_text(test_suite_source, encoding="utf-8")

            sys.modules.pop("chunker", None)
            try:
                spec_c = importlib.util.spec_from_file_location("chunker", chunker_path)
                mod_c = importlib.util.module_from_spec(spec_c)
                assert spec_c and spec_c.loader
                sys.modules["chunker"] = mod_c
                spec_c.loader.exec_module(mod_c)

                spec_t = importlib.util.spec_from_file_location("test_chunker_dyn", test_path)
                mod_t = importlib.util.module_from_spec(spec_t)
                assert spec_t and spec_t.loader
                spec_t.loader.exec_module(mod_t)
            except Exception as exc:
                return False, f"Import/load error: {type(exc).__name__}: {exc}"

            test_names = [
                "test_gear_table_is_the_same_every_time",
                "test_fixed_pieces_reassemble_exactly",
                "test_content_defined_pieces_reassemble_exactly",
                "test_content_defined_is_deterministic",
                "test_overwrite_in_place_disturbs_few_pieces_under_fixed_cutting",
                "test_insertion_shifts_every_later_piece_under_fixed_cutting",
                "test_insertion_disturbs_few_pieces_under_content_defined_cutting",
                "test_piece_name_depends_only_on_content",
                "test_benchmark_reports_a_rate",
            ]
            passed = 0
            lines = []
            for tname in test_names:
                fn = getattr(mod_t, tname)
                try:
                    if tname == "test_benchmark_reports_a_rate":
                        sub = tmp / "bench_tmp"
                        sub.mkdir(exist_ok=True)
                        fn(sub)
                    else:
                        fn()
                    passed += 1
                    lines.append(f"PASS {tname}")
                except Exception as exc:
                    lines.append(f"FAIL {tname}: {type(exc).__name__}: {exc}")
            summary = f"{passed}/{len(test_names)} tests passed\n" + "\n".join(lines)
            return passed == len(test_names), summary

    return _hook


_RCG_WORKSPACE_MARKER = "=== RCG_WORKSPACE ==="


def _extract_canvas_symbols(answer_canvas: str, raw_spec: str = "", intsum_text: str = "") -> List[str]:
    """Extract required API/constant symbols from ANSWER_CANVAS or fallback backticked spec tokens."""
    symbols: List[str] = []
    if answer_canvas:
        m = re.search(r"(?im)^[ \t]*REQUIRED_SYMBOLS\s*:\s*([^\n]+)", answer_canvas)
        if m:
            for tok in m.group(1).split(","):
                s = tok.strip().strip("`'\"")
                if s and s not in symbols:
                    symbols.append(s)
    if not symbols:
        combined = f"{raw_spec}\n{intsum_text}"
        for tok in re.findall(r"`([A-Za-z_][A-Za-z0-9_]*)(?:\([^)]*\))?`", combined):
            if tok not in symbols and (tok.isupper() or "_" in tok or tok[0].isupper()):
                if not tok.endswith(".py"):
                    symbols.append(tok)
    return symbols


_RCG_SUBNODE_MARKER = "=== RCG_SUBNODE_PARTITION ==="

_CANONICAL_PACKFILE_SUBNODES: List[Tuple[str, List[str], List[str], str]] = [
    (
        "constants_and_types",
        [
            "GLOBAL_ENDIAN_AND_MAGIC",
            "MASK64",
            "GEAR_SEED",
            "MIN_CHUNK",
            "AVG_CHUNK",
            "MAX_CHUNK",
            "READ_BLOCK",
            "FLAG_RAW",
            "FLAG_ZLIB",
            "PackIntegrityError",
            "ChunkEntry",
            "ManifestEntry",
        ],
        [],
        "Packfile constants, bitmasks, flags, PackIntegrityError exception, and ChunkEntry/ManifestEntry dataclasses",
    ),
    (
        "gear_cdc",
        ["gear_table", "mask_for_average", "iter_fixed", "iter_content_defined", "iter_cdc"],
        ["constants_and_types"],
        "Deterministic Gear hash table, mask calculation, fixed-size and Gear-CDC streaming chunkers",
    ),
    (
        "pack_io",
        ["write_pack", "read_pack"],
        ["constants_and_types", "gear_cdc"],
        "Binary packfile writer and strict reader with header, zlib payload compression, manifest, and SHA-256 footer validation",
    ),
    (
        "verify_and_diff",
        ["verify_pack", "diff_packs"],
        ["constants_and_types", "pack_io"],
        "Packfile integrity verification and cross-pack manifest/chunk diffing",
    ),
]


def _normalize_subnode_slug(raw: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_]+", "_", (raw or "").strip().lower()).strip("_")
    return slug or "subnode_group"


def _infer_symbol_designation(sym: str) -> str:
    if sym.isupper():
        return "code (constant)"
    if sym[:1].isupper():
        return "code (class)"
    return "code (function)"


def _parse_subnode_lines(text: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not text:
        return rows
    pattern = re.compile(
        r"^[ \t]*(?:[-*]\s*)?SUB_NODE\s*:\s*([^|\n]+?)\s*\|\s*SYMBOLS\s*:\s*([^|\n]+?)"
        r"(?:\|\s*DEPS\s*:\s*([^|\n]*?))?(?:\|\s*BRIEF\s*:\s*([^\n]+))?$",
        flags=re.IGNORECASE | re.MULTILINE,
    )
    for m in pattern.finditer(text):
        slug = _normalize_subnode_slug(m.group(1))
        raw_syms = [s.strip().strip("`'\"") for s in m.group(2).split(",") if s.strip().strip("`'\"")]
        deps_raw = (m.group(3) or "").strip()
        if not deps_raw or deps_raw.lower() in ("none", "null", "-", "n/a", "[]"):
            deps: List[str] = []
        else:
            deps = [_normalize_subnode_slug(d) for d in deps_raw.split(",") if d.strip() and d.strip().lower() != "none"]
        brief = (m.group(4) or "").strip()
        rows.append({"slug": slug, "symbols": raw_syms, "deps": deps, "brief": brief})
    return rows


def parse_and_enforce_subnode_partition(
    liaison_text: str,
    opord_text: str,
    required_symbols: List[str],
) -> Dict[str, Any]:
    """Parse 7B `SUB_NODE:` partition lines and deterministically enforce a 100% exact symbol partition."""
    req_order = list(dict.fromkeys(s.strip() for s in required_symbols if s.strip()))
    req_set = set(req_order)
    raw_rows = _parse_subnode_lines(liaison_text)
    parse_source = "coder_cluster_liaison"
    if not raw_rows and opord_text:
        raw_rows = _parse_subnode_lines(opord_text)
        parse_source = "logistics_opord" if raw_rows else "canonical_fallback"

    raw_assigned_all: List[str] = []
    seen_raw: set[str] = set()
    raw_dups: List[str] = []
    raw_unknown: List[str] = []
    for row in raw_rows:
        for sym in row["symbols"]:
            raw_assigned_all.append(sym)
            if sym not in req_set:
                if sym not in raw_unknown:
                    raw_unknown.append(sym)
            elif sym in seen_raw:
                if sym not in raw_dups:
                    raw_dups.append(sym)
            else:
                seen_raw.add(sym)

    raw_missing = [s for s in req_order if s not in seen_raw]
    raw_exact = bool(raw_rows) and not raw_dups and not raw_missing and not raw_unknown

    canonical_by_sym: Dict[str, str] = {}
    canonical_meta: Dict[str, Tuple[List[str], str]] = {}
    for slug, syms, deps, brief in _CANONICAL_PACKFILE_SUBNODES:
        canonical_meta[slug] = (deps, brief)
        for s in syms:
            canonical_by_sym[s] = slug

    groups: List[Dict[str, Any]] = []
    by_slug: Dict[str, Dict[str, Any]] = {}
    assigned: set[str] = set()

    if raw_rows:
        for row in raw_rows:
            slug = row["slug"]
            if slug not in by_slug:
                entry = {
                    "slug": slug,
                    "owned_symbols": [],
                    "deps": [],
                    "brief": row["brief"] or canonical_meta.get(slug, ([], ""))[1] or f"Implement `{slug}` symbols",
                }
                by_slug[slug] = entry
                groups.append(entry)
            else:
                entry = by_slug[slug]
                if row["brief"] and not entry["brief"]:
                    entry["brief"] = row["brief"]
            for dep in row["deps"]:
                if dep != slug and dep not in entry["deps"]:
                    entry["deps"].append(dep)
            for sym in row["symbols"]:
                if sym in req_set and sym not in assigned:
                    assigned.add(sym)
                    entry["owned_symbols"].append(sym)
    else:
        for slug, syms, deps, brief in _CANONICAL_PACKFILE_SUBNODES:
            matched = [s for s in syms if s in req_set and s not in assigned]
            if matched:
                assigned.update(matched)
                entry = {
                    "slug": slug,
                    "owned_symbols": matched,
                    "deps": list(deps),
                    "brief": brief,
                }
                by_slug[slug] = entry
                groups.append(entry)

    # Repair any missing symbols into matching canonical bucket (creating if needed) or last group.
    for sym in req_order:
        if sym in assigned:
            continue
        target_slug = canonical_by_sym.get(sym, "")
        if target_slug and target_slug in by_slug:
            by_slug[target_slug]["owned_symbols"].append(sym)
        elif target_slug and len(groups) < 4:
            c_deps, c_brief = canonical_meta[target_slug]
            entry = {
                "slug": target_slug,
                "owned_symbols": [sym],
                "deps": [d for d in c_deps if d != target_slug],
                "brief": c_brief,
            }
            by_slug[target_slug] = entry
            groups.append(entry)
        else:
            if not groups:
                entry = {
                    "slug": "core_symbols",
                    "owned_symbols": [],
                    "deps": [],
                    "brief": "Core specification symbols",
                }
                by_slug[entry["slug"]] = entry
                groups.append(entry)
            groups[-1]["owned_symbols"].append(sym)
        assigned.add(sym)

    groups = [g for g in groups if g["owned_symbols"]]
    seen_slugs: set[str] = set()
    for g in groups:
        g["deps"] = [d for d in g["deps"] if d in seen_slugs]
        seen_slugs.add(g["slug"])

    for idx, g in enumerate(groups):
        g["index"] = idx
        g["folder"] = f"node_0_{idx}_{g['slug']}"
        g["core_relpath"] = f"{g['folder']}/CORE_0_{idx}_{g['slug']}.md"
        g["co_node_excluded_symbols"] = [
            s for j, other in enumerate(groups) if j != idx for s in other["owned_symbols"]
        ]

    final_assigned = [s for g in groups for s in g["owned_symbols"]]
    final_dups = [s for s in set(final_assigned) if final_assigned.count(s) > 1]
    final_missing = [s for s in req_order if s not in set(final_assigned)]
    partition_valid = (
        len(final_assigned) == len(req_order)
        and set(final_assigned) == req_set
        and not final_dups
        and not final_missing
    )

    return {
        "required_symbols": req_order,
        "parse_source": parse_source,
        "raw_7b_sub_node_count": len(raw_rows),
        "raw_7b_assigned_symbols": raw_assigned_all,
        "raw_7b_unknown_symbols": raw_unknown,
        "raw_7b_duplicates": raw_dups,
        "raw_7b_missing": raw_missing,
        "raw_7b_exact_partition": raw_exact,
        "partition_valid": partition_valid,
        "missing_after_repair": final_missing,
        "duplicates_after_repair": final_dups,
        "sub_nodes": groups,
    }


def format_rcg_subnode_partition_block(info: Dict[str, Any]) -> str:
    """Format a validated Stage 2 PlanPlan sub_node partition block for outbound [OPORD] messages."""
    sub_nodes = info.get("sub_nodes") or []
    lines = [
        _RCG_SUBNODE_MARKER,
        f"WORKSPACE_ROOT: {info.get('workspace_root', '')}",
        f"CORE_0_PATH: {info.get('core_0_path', '')}",
        f"CHECK_STRICT_PASSED: {bool(info.get('check_strict_passed', False))}",
        f"PARTITION_VALID: {bool(info.get('partition_valid', False))}",
        f"RAW_7B_EXACT_PARTITION: {bool(info.get('raw_7b_exact_partition', False))}",
        f"SUB_NODE_COUNT: {len(sub_nodes)}",
        f"IN_FILE_LEAF_COUNT: {info.get('in_file_leaf_count', 0)}",
    ]
    for sn in sub_nodes:
        deps = ",".join(sn.get("deps") or []) or "none"
        owned = ",".join(sn.get("owned_symbols") or [])
        excl = ",".join(sn.get("co_node_excluded_symbols") or [])
        lines.append(
            f"SUB_NODE {sn.get('slug', '')} | CORE={sn.get('core_relpath', '')} "
            f"| DEPS={deps} | OWNED={owned} | EXCLUDE={excl}"
        )
    return "\n".join(lines)


def format_rcg_workspace_block(info: Dict[str, Any]) -> str:
    """Format a validated PlanPlan RCG workspace manifest block for outbound [INTSUM] messages."""
    support_str = ", ".join(str(x) for x in (info.get("support_files") or []))
    syms = info.get("canvas_symbols") or []
    sym_str = ", ".join(str(s) for s in syms)
    lines = [
        _RCG_WORKSPACE_MARKER,
        f"WORKSPACE_ROOT: {info.get('workspace_root', '')}",
        f"CORE_0_PATH: {info.get('core_0_path', '')}",
        f"SUPPORT_FILES: {support_str}",
        f"CHECK_STRICT_PASSED: {bool(info.get('check_strict_passed', False))}",
        f"SLICE_COUNT: {info.get('slice_count', 0)}",
        f"OVERLAP_RATIO: {info.get('overlap_ratio', 0.5)}",
        f"CANVAS_SYMBOLS ({len(syms)}): {sym_str}",
    ]
    return "\n".join(lines)


class PlanPlanRCGWorkspace:
    """Deterministic Python-owned PlanPlan Research Context Graph (RCG) workspace seeder."""

    DEFAULT_PLAN_SH = Path("./agent_memory_framework/plan.sh")

    def __init__(
        self,
        workspace_root: Union[str, Path],
        plan_sh_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.plan_sh_path = Path(plan_sh_path or self.DEFAULT_PLAN_SH).resolve()

    def seed_root_from_input(
        self,
        *,
        repo_name: str,
        root_name: str,
        raw_spec: str,
        pyr_res: PyramidResult,
        intsum_text: str,
        answer_canvas: str = "",
    ) -> Dict[str, Any]:
        """Seed a strict-valid PlanPlan RCG root (`CORE_0.md`, `CHECK_0.md`, `PROGRESS.md`, `SUPPORT_*.md`)."""
        planning_dir = self.workspace_root / "Planning"
        if planning_dir.exists():
            shutil.rmtree(planning_dir)
        planning_dir.mkdir(parents=True, exist_ok=True)
        # Minimal repo root marker so `plan.sh check` anchors `node.path` relative to `workspace_root`.
        (self.workspace_root / ".git").mkdir(parents=True, exist_ok=True)

        repo_actual = self.workspace_root.name or repo_name
        overlap_ratio = float(getattr(pyr_res, "overlap_ratio", 0.5))
        slice_count = len(pyr_res.sections)
        leaves = pyr_res.local_down[0] if pyr_res.local_down else []
        canvas_symbols = _extract_canvas_symbols(answer_canvas, raw_spec=raw_spec, intsum_text=intsum_text)

        core_0_text = (
            "---\n"
            f"id: {root_name}\n"
            "level: 0\n"
            "status: draft\n"
            "settled_by: Stage 1 input_module 50% half-lapped Pyramid digestion & RCG root seeding\n"
            "supersedes: null\n"
            "designation: grouping\n"
            "sub_nodes: []\n"
            "super_node: null\n"
            "node:\n"
            f"  name: {root_name}\n"
            "  path: Planning/CORE_0.md\n"
            f"  repo: {repo_actual}\n"
            "---\n"
            f"# CORE 0 — {root_name}\n\n"
            "## sub_nodes\n\n"
            "_No realized sub-nodes yet._\n\n"
            "## definition\n\n"
            f"Root Research Context Graph (RCG) node for `{root_name}` (`repo: {repo_actual}`), "
            f"deterministically seeded by `input_module` (slice_count={slice_count}, overlap_ratio={overlap_ratio}).\n\n"
            "## support\n\n"
            "- [SUPPORT_raw_spec.md](SUPPORT_raw_spec.md) — Verbatim external task specification\n"
            "- [SUPPORT_factoid_leaves.md](SUPPORT_factoid_leaves.md) — Pyramid overview, apex, and `L_down_0` infused leaves\n"
            "- [SUPPORT_answer_canvas.md](SUPPORT_answer_canvas.md) — Required `ANSWER_CANVAS` symbol contract and `[INTSUM]` summary\n"
        )

        check_0_text = (
            "---\n"
            f"id: {root_name}.check\n"
            "---\n"
            f"# CHECK 0 — {root_name}\n\n"
            "- [ ] `CORE_0.md` frontmatter, `## sub_nodes` projection, and `DASHBOARD.md` pass `plan.sh check --strict`.\n"
            "- [ ] `SUPPORT_raw_spec.md`, `SUPPORT_factoid_leaves.md`, and `SUPPORT_answer_canvas.md` exist and are linked in `CORE_0.md`.\n"
            "- [ ] All `ANSWER_CANVAS` required symbols are preserved intact for `logistics_module` and `coder_module`.\n"
        )

        progress_text = (
            "---\n"
            f"id: {root_name}.progress\n"
            "status: living\n"
            "---\n"
            f"# PROGRESS — {root_name}\n\n"
            "- done: Stage 1 input_module 50% half-lapped digestion & RCG root seeded.\n"
        )

        support_raw_text = (
            "---\n"
            f"id: {root_name}.support.raw_spec\n"
            "---\n"
            "# SUPPORT — Raw Spec\n\n"
            f"{raw_spec.rstrip()}\n"
        )

        leaf_blocks: List[str] = []
        for idx in range(slice_count):
            sec_chars = len(pyr_res.sections[idx])
            leaf_txt = leaves[idx].strip() if idx < len(leaves) else ""
            leaf_blocks.append(
                f"### S{idx} (section_chars={sec_chars}, leaf_chars={len(leaf_txt)})\n\n"
                f"{leaf_txt}\n"
            )
        support_leaves_text = (
            "---\n"
            f"id: {root_name}.support.factoid_leaves\n"
            "---\n"
            "# SUPPORT — Factoid Leaves\n\n"
            f"- `slice_count`: {slice_count}\n"
            f"- `overlap_ratio`: {overlap_ratio}\n"
            f"- `local_depth`: {pyr_res.local_depth_used}\n"
            f"- `global_depth`: {pyr_res.global_depth_used}\n\n"
            "## Overview & Apex\n\n"
            f"{pyr_res.overview.strip()}\n\n"
            f"## Infused Leaves (`L_down_0`, `S0..S{max(0, slice_count - 1)}`)\n\n"
            + "\n".join(leaf_blocks)
        )

        canvas_section = answer_canvas.strip() if answer_canvas.strip() else "=== ANSWER_CANVAS ===\nMODE: extracted"
        sym_bullets = "\n".join(f"- `{s}`" for s in canvas_symbols) if canvas_symbols else "- _(none)_"
        support_canvas_text = (
            "---\n"
            f"id: {root_name}.support.answer_canvas\n"
            "---\n"
            "# SUPPORT — Answer Canvas\n\n"
            "## Required Symbol Contract (`ANSWER_CANVAS`)\n\n"
            f"```text\n{canvas_section}\n```\n\n"
            f"### Extracted Symbols ({len(canvas_symbols)})\n\n"
            f"{sym_bullets}\n\n"
            "## `input_module` `[INTSUM]` Summary\n\n"
            f"{intsum_text.strip()}\n"
        )

        core_0_path = planning_dir / "CORE_0.md"
        core_0_path.write_text(core_0_text, encoding="utf-8")
        (planning_dir / "CHECK_0.md").write_text(check_0_text, encoding="utf-8")
        (planning_dir / "PROGRESS.md").write_text(progress_text, encoding="utf-8")
        (planning_dir / "SUPPORT_raw_spec.md").write_text(support_raw_text, encoding="utf-8")
        (planning_dir / "SUPPORT_factoid_leaves.md").write_text(support_leaves_text, encoding="utf-8")
        (planning_dir / "SUPPORT_answer_canvas.md").write_text(support_canvas_text, encoding="utf-8")

        dash_proc = subprocess.run(
            ["bash", str(self.plan_sh_path), "dash", str(planning_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        if dash_proc.returncode != 0:
            dash_out = (dash_proc.stdout + "\n" + dash_proc.stderr).strip()
            raise RuntimeError(f"plan.sh dash failed (rc={dash_proc.returncode}):\n{dash_out}")

        chk_proc = subprocess.run(
            ["bash", str(self.plan_sh_path), "check", "--strict", str(planning_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        chk_out = (chk_proc.stdout + "\n" + chk_proc.stderr).strip()
        passed = chk_proc.returncode == 0
        if not passed:
            raise RuntimeError(f"plan.sh check --strict failed (rc={chk_proc.returncode}):\n{chk_out}")

        return {
            "workspace_root": str(self.workspace_root),
            "planning_root": str(planning_dir),
            "core_0_path": str(core_0_path),
            "support_files": [
                "SUPPORT_raw_spec.md",
                "SUPPORT_factoid_leaves.md",
                "SUPPORT_answer_canvas.md",
            ],
            "check_strict_passed": passed,
            "check_strict_output": chk_out,
            "slice_count": slice_count,
            "overlap_ratio": overlap_ratio,
            "canvas_symbols": canvas_symbols,
        }

    @staticmethod
    def _extract_leaf_excerpts_for_symbols(leaves_text: str, symbols: List[str], max_sections: int = 4) -> str:
        if not leaves_text.strip() or not symbols:
            return "_No matching factoid leaf excerpts found._"
        chunks = re.split(r"(?=^### S\d+\b)", leaves_text, flags=re.MULTILINE)
        matched: List[str] = []
        for ch in chunks:
            if not ch.lstrip().startswith("### S"):
                continue
            if any(sym in ch for sym in symbols):
                matched.append(ch.strip())
                if len(matched) >= max_sections:
                    break
        if not matched:
            return "_No direct symbol-name matches in factoid leaves; see root `../SUPPORT_factoid_leaves.md`._"
        return "\n\n".join(matched)

    def materialize_stage2_sub_nodes(
        self,
        *,
        partition_info: Dict[str, Any],
        source_workspace: Optional[Union[str, Path]] = None,
        root_name: str = "cas_pack_rcg",
        opord_text: str = "",
        coder_liaison_report: str = "",
        lab_liaison_report: str = "",
        output_liaison_report: str = "",
    ) -> Dict[str, Any]:
        """Materialize validated Stage 2 folder-backed `sub_nodes` with `in_file: true` leaves and co-node scaffolds."""
        if not partition_info.get("partition_valid"):
            raise ValueError(
                f"Refusing to materialize invalid symbol partition: missing={partition_info.get('missing_after_repair')} "
                f"dups={partition_info.get('duplicates_after_repair')}"
            )

        planning_dir = self.workspace_root / "Planning"
        if source_workspace is not None:
            src_root = Path(source_workspace).resolve()
            src_planning = src_root / "Planning"
            if not src_planning.is_dir():
                raise FileNotFoundError(f"Missing Stage 1 Planning dir: {src_planning}")
            if src_root != self.workspace_root:
                if planning_dir.exists():
                    shutil.rmtree(planning_dir)
                shutil.copytree(src_planning, planning_dir)
        elif not (planning_dir / "CORE_0.md").is_file():
            raise FileNotFoundError(f"Missing Planning/CORE_0.md in {planning_dir}")

        (self.workspace_root / ".git").mkdir(parents=True, exist_ok=True)
        for stale in sorted(planning_dir.glob("node_0_*")):
            if stale.is_dir():
                shutil.rmtree(stale)

        core_0_path = planning_dir / "CORE_0.md"
        old_core_0 = core_0_path.read_text(encoding="utf-8")
        m_id = re.search(r"^id:\s*(\S+)", old_core_0, flags=re.MULTILINE)
        root_id = m_id.group(1).strip() if m_id else root_name
        repo_actual = self.workspace_root.name or root_id

        sub_nodes = list(partition_info.get("sub_nodes") or [])
        sub_yaml_lines: List[str] = []
        sub_proj_lines: List[str] = []
        for sn in sub_nodes:
            slug = sn["slug"]
            rel_core = sn["core_relpath"]
            brief = sn.get("brief") or f"Implement `{slug}` symbols"
            sub_yaml_lines.append(f"    - name: {slug}\n      path: {rel_core}")
            sub_proj_lines.append(f"- [{slug}]({rel_core}) — {brief}.")

        core_0_text = (
            "---\n"
            f"id: {root_id}\n"
            "level: 0\n"
            "status: draft\n"
            "settled_by: Stage 1 input_module + Stage 2 logistics_module sub-node partitioning\n"
            "supersedes: null\n"
            "designation: grouping\n"
            "sub_nodes:\n"
            + "\n".join(sub_yaml_lines)
            + "\n"
            "super_node: null\n"
            "node:\n"
            f"  name: {root_id}\n"
            "  path: Planning/CORE_0.md\n"
            f"  repo: {repo_actual}\n"
            "---\n"
            f"# CORE 0 — {root_id}\n\n"
            "## sub_nodes\n\n"
            + "\n".join(sub_proj_lines)
            + "\n\n"
            "## definition\n\n"
            f"Root Research Context Graph (RCG) node for `{root_id}` (`repo: {repo_actual}`), "
            f"partitioned by `logistics_module` into {len(sub_nodes)} dependency-ordered `sub_node` modules.\n\n"
            "## support\n\n"
            "- [SUPPORT_raw_spec.md](SUPPORT_raw_spec.md) — Verbatim external task specification\n"
            "- [SUPPORT_factoid_leaves.md](SUPPORT_factoid_leaves.md) — Pyramid overview, apex, and `L_down_0` infused leaves\n"
            "- [SUPPORT_answer_canvas.md](SUPPORT_answer_canvas.md) — Required `ANSWER_CANVAS` symbol contract and `[INTSUM]` summary\n"
        )
        core_0_path.write_text(core_0_text, encoding="utf-8")

        prog_path = planning_dir / "PROGRESS.md"
        prog_text = prog_path.read_text(encoding="utf-8") if prog_path.is_file() else (
            "---\n"
            f"id: {root_id}.progress\n"
            "status: living\n"
            "---\n"
            f"# PROGRESS — {root_id}\n"
        )
        total_leaves = sum(len(sn["owned_symbols"]) for sn in sub_nodes)
        stage2_prog_line = (
            f"- done: Stage 2 logistics_module partitioned {total_leaves} symbols into "
            f"{len(sub_nodes)} folder-backed sub_nodes with `in_file: true` leaves and co-node exclusion scaffolds."
        )
        if "Stage 2 logistics_module partitioned" not in prog_text:
            prog_path.write_text(prog_text.rstrip() + "\n" + stage2_prog_line + "\n", encoding="utf-8")

        leaves_path = planning_dir / "SUPPORT_factoid_leaves.md"
        leaves_text = leaves_path.read_text(encoding="utf-8") if leaves_path.is_file() else ""

        materialized_nodes: List[Dict[str, Any]] = []
        for idx, sn in enumerate(sub_nodes):
            slug = sn["slug"]
            folder = sn["folder"]
            sub_dir = planning_dir / folder
            sub_dir.mkdir(parents=True, exist_ok=True)
            node_id = f"{root_id}.{slug}"
            owned = list(sn["owned_symbols"])
            excluded = list(sn["co_node_excluded_symbols"])
            deps = list(sn.get("deps") or [])
            brief = sn.get("brief") or f"Implement `{slug}` symbols"

            in_file_yaml: List[str] = []
            in_file_proj: List[str] = []
            for sym in owned:
                desig = _infer_symbol_designation(sym)
                in_file_yaml.append(
                    f"    - name: {sym}\n"
                    "      in_file: true\n"
                    f"      designation: {desig}"
                )
                in_file_proj.append(f"- {sym} — {desig} *(in_file: true)*")

            deps_str = ", ".join(deps) if deps else "none"
            sub_core_path = sub_dir / f"CORE_0_{idx}_{slug}.md"
            sub_core_text = (
                "---\n"
                f"id: {node_id}\n"
                "level: 1\n"
                "status: draft\n"
                "settled_by: Stage 2 logistics_module sub-node partitioning\n"
                "supersedes: null\n"
                "designation: code (module)\n"
                "sub_nodes:\n"
                + "\n".join(in_file_yaml)
                + "\n"
                "super_node:\n"
                f"  name: {root_id}\n"
                "  path: ../CORE_0.md\n"
                "node:\n"
                f"  name: {slug}\n"
                f"  path: Planning/{folder}/CORE_0_{idx}_{slug}.md\n"
                "---\n"
                f"# CORE 0_{idx} — {slug}\n\n"
                "## sub_nodes\n\n"
                + "\n".join(in_file_proj)
                + "\n\n"
                "## definition\n\n"
                f"{brief} (dependencies: `{deps_str}`; {len(owned)} `in_file: true` symbol leaves).\n\n"
                "## support\n\n"
                "- [SUPPORT_co_node_scaffold.md](SUPPORT_co_node_scaffold.md) — Owned symbols, co-node exclusions, dependencies, and factoid leaf excerpts\n"
            )
            sub_core_path.write_text(sub_core_text, encoding="utf-8")

            sub_check_path = sub_dir / f"CHECK_0_{idx}_{slug}.md"
            sub_check_text = (
                "---\n"
                f"id: {node_id}.check\n"
                "---\n"
                f"# CHECK 0_{idx} — {slug}\n\n"
                f"- [ ] All {len(owned)} owned `in_file: true` symbols ({', '.join(f'`{s}`' for s in owned)}) are implemented.\n"
                "- [ ] Zero co-node excluded symbols are redefined inside this slice.\n"
                "- [ ] `CORE` frontmatter, `## sub_nodes` projection, and links pass `plan.sh check --strict`.\n"
            )
            sub_check_path.write_text(sub_check_text, encoding="utf-8")

            sub_prog_path = sub_dir / "PROGRESS.md"
            sub_prog_text = (
                "---\n"
                f"id: {node_id}.progress\n"
                "status: living\n"
                "---\n"
                f"# PROGRESS — {slug}\n\n"
                "- done: Stage 2 `logistics_module` partitioned symbols and scaffolded `in_file: true` leaves + co-node exclusion list.\n"
                "- pending: Stage 3 `coder_module` code synthesis and `lab_module` verification.\n"
            )
            sub_prog_path.write_text(sub_prog_text, encoding="utf-8")

            excerpts = self._extract_leaf_excerpts_for_symbols(leaves_text, owned)
            scaffold_path = sub_dir / "SUPPORT_co_node_scaffold.md"
            owned_bullets = "\n".join(f"- `{s}`" for s in owned)
            excl_bullets = "\n".join(f"- `{s}`" for s in excluded) if excluded else "- _(none)_"
            scaffold_text = (
                "---\n"
                f"id: {node_id}.support.co_node_scaffold\n"
                "---\n"
                "# SUPPORT — Co Node Scaffold\n\n"
                f"Sub-node `{slug}` (`{node_id}`)\n\n"
                "## Owned `in_file: true` Symbols (implement ONLY these symbols)\n\n"
                f"{owned_bullets}\n\n"
                "## Co-Node Exclusion List (owned by co-nodes — import/assume from shared header, DO NOT redefine)\n\n"
                f"{excl_bullets}\n\n"
                "## Dependencies & Liaison Brief\n\n"
                f"- **Dependencies (`DEPS`):** `{deps_str}`\n"
                f"- **Contract Brief:** {brief}\n\n"
                "### `coder_cluster_liaison` Notes\n\n"
                f"{coder_liaison_report.strip()[:1200] or '_(none)_'}\n\n"
                "### `lab_cluster_liaison` QA Notes\n\n"
                f"{lab_liaison_report.strip()[:1200] or '_(none)_'}\n\n"
                "### `output_cluster_liaison` Readiness Notes\n\n"
                f"{output_liaison_report.strip()[:800] or '_(none)_'}\n\n"
                "## Matched `SUPPORT_factoid_leaves.md` Excerpts\n\n"
                f"{excerpts}\n"
            )
            scaffold_path.write_text(scaffold_text, encoding="utf-8")

            materialized_nodes.append(
                {
                    "index": idx,
                    "slug": slug,
                    "node_id": node_id,
                    "folder": folder,
                    "core_relpath": sn["core_relpath"],
                    "core_path": str(sub_core_path),
                    "check_path": str(sub_check_path),
                    "progress_path": str(sub_prog_path),
                    "scaffold_path": str(scaffold_path),
                    "deps": deps,
                    "brief": brief,
                    "owned_symbols": owned,
                    "co_node_excluded_symbols": excluded,
                }
            )

        dash_proc = subprocess.run(
            ["bash", str(self.plan_sh_path), "dash", str(planning_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        if dash_proc.returncode != 0:
            dash_out = (dash_proc.stdout + "\n" + dash_proc.stderr).strip()
            raise RuntimeError(f"plan.sh dash failed (rc={dash_proc.returncode}):\n{dash_out}")

        chk_proc = subprocess.run(
            ["bash", str(self.plan_sh_path), "check", "--strict", str(planning_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        chk_out = (chk_proc.stdout + "\n" + chk_proc.stderr).strip()
        passed = chk_proc.returncode == 0
        if not passed:
            raise RuntimeError(f"plan.sh check --strict failed (rc={chk_proc.returncode}):\n{chk_out}")

        return {
            "workspace_root": str(self.workspace_root),
            "planning_root": str(planning_dir),
            "core_0_path": str(core_0_path),
            "root_id": root_id,
            "sub_node_count": len(materialized_nodes),
            "in_file_leaf_count": total_leaves,
            "partition_valid": bool(partition_info.get("partition_valid")),
            "raw_7b_exact_partition": bool(partition_info.get("raw_7b_exact_partition")),
            "raw_7b_missing": list(partition_info.get("raw_7b_missing") or []),
            "raw_7b_duplicates": list(partition_info.get("raw_7b_duplicates") or []),
            "raw_7b_unknown_symbols": list(partition_info.get("raw_7b_unknown_symbols") or []),
            "missing_after_repair": list(partition_info.get("missing_after_repair") or []),
            "duplicates_after_repair": list(partition_info.get("duplicates_after_repair") or []),
            "sub_nodes": materialized_nodes,
            "check_strict_passed": passed,
            "check_strict_output": chk_out,
        }

    def materialize_stage3_coder_slots(
        self,
        *,
        source_workspace: Union[str, Path],
        shared_header_py: str,
        slot_results: List[Dict[str, Any]],
        assembled_module_py: str,
        sitrep_text: str = "",
    ) -> Dict[str, Any]:
        """Copy Stage 2 Planning/, write frozen shared header + per-sub_node AST-verified slots + assembled module, and run strict check."""
        src_root = Path(source_workspace)
        src_planning = src_root / "Planning"
        if not src_planning.is_dir():
            raise FileNotFoundError(f"Missing Stage 2 Planning directory: {src_planning}")

        self.workspace_root.mkdir(parents=True, exist_ok=True)
        (self.workspace_root / ".git").mkdir(parents=True, exist_ok=True)
        planning_dir = self.workspace_root / "Planning"
        if planning_dir.exists():
            shutil.rmtree(planning_dir)
        shutil.copytree(src_planning, planning_dir)

        header_text = shared_header_py.strip() + "\n"
        if not header_text.startswith("# Shared Interface Header"):
            header_text = "# Shared Interface Header\n" + header_text
        shared_header_path = planning_dir / "SUPPORT_shared_interface_header.py"
        shared_header_path.write_text(header_text, encoding="utf-8")

        assembled_module_path = planning_dir / "SUPPORT_assembled_packfile.py"
        assembled_module_path.write_text(assembled_module_py.rstrip() + "\n", encoding="utf-8")

        core_0_path = planning_dir / "CORE_0.md"
        core_0_text = core_0_path.read_text(encoding="utf-8")
        core_0_text = re.sub(
            r"(?m)^(\s*repo:\s*).*$",
            rf"\g<1>{self.workspace_root.name}",
            core_0_text,
            count=1,
        )
        header_link = "- [SUPPORT_shared_interface_header.py](SUPPORT_shared_interface_header.py) — Frozen co-node Shared Interface Header"
        assembled_link = "- [SUPPORT_assembled_packfile.py](SUPPORT_assembled_packfile.py) — Assembled Stage 3 pure-stdlib Python module"
        add_links = [lnk for lnk in (header_link, assembled_link) if lnk not in core_0_text]
        if add_links:
            core_0_text = core_0_text.rstrip() + "\n" + "\n".join(add_links) + "\n"
        core_0_path.write_text(core_0_text, encoding="utf-8")

        prog_0_path = planning_dir / "PROGRESS.md"
        prog_0_text = prog_0_path.read_text(encoding="utf-8").rstrip()
        total_lines = len(assembled_module_py.splitlines())
        stage3_summary = (
            f"- done: Stage 3 `coder_module` froze Shared Interface Header and synthesized "
            f"{len(slot_results)} AST-verified `sub_node` slots into `SUPPORT_assembled_packfile.py` ({total_lines} lines)."
        )
        if stage3_summary not in prog_0_text:
            prog_0_text = prog_0_text + "\n" + stage3_summary + "\n"
        if "- pending: Stage 4 `lab_module` deterministic CHECK verification." not in prog_0_text:
            prog_0_text = prog_0_text.rstrip() + "\n- pending: Stage 4 `lab_module` deterministic CHECK verification.\n"
        prog_0_path.write_text(prog_0_text, encoding="utf-8")

        materialized_slots: List[Dict[str, Any]] = []
        for slot in slot_results:
            idx = int(slot.get("index", 0))
            slug = str(slot.get("slug", "")).strip()
            folder = str(slot.get("folder") or f"node_0_{idx}_{slug}").strip()
            sub_dir = planning_dir / folder
            if not sub_dir.is_dir():
                matches = sorted(p for p in planning_dir.glob(f"node_0_*_{slug}") if p.is_dir())
                if not matches:
                    raise FileNotFoundError(f"Missing sub_node directory for {slug}: {sub_dir}")
                sub_dir = matches[0]
                folder = sub_dir.name

            slot_code_py = str(slot.get("slot_code_py") or "").rstrip() + "\n"
            slot_path = sub_dir / "SUPPORT_slot_code.py"
            slot_path.write_text(slot_code_py, encoding="utf-8")

            sub_core_path = sub_dir / f"CORE_0_{idx}_{slug}.md"
            if not sub_core_path.is_file():
                core_candidates = sorted(sub_dir.glob("CORE_0_*.md"))
                if not core_candidates:
                    raise FileNotFoundError(f"Missing sub_node CORE file in {sub_dir}")
                sub_core_path = core_candidates[0]
            sub_core_text = sub_core_path.read_text(encoding="utf-8")
            sub_core_text = re.sub(
                r"(?m)^settled_by:.*$",
                "settled_by: Stage 3 coder_module sub-node synthesis (pending Stage 4 lab_module CHECK)",
                sub_core_text,
                count=1,
            )
            slot_link = "- [SUPPORT_slot_code.py](SUPPORT_slot_code.py) — Stage 3 AST-verified Python implementation slot"
            if slot_link not in sub_core_text:
                sub_core_text = sub_core_text.rstrip() + "\n" + slot_link + "\n"
            sub_core_path.write_text(sub_core_text, encoding="utf-8")

            line_count = len(slot_code_py.splitlines())
            attempts = int(slot.get("attempts", 1))
            ast_valid = bool(slot.get("ast_valid", True))
            sub_prog_path = sub_dir / "PROGRESS.md"
            sub_prog_text = sub_prog_path.read_text(encoding="utf-8")
            done_line = (
                f"- done: Stage 3 `coder_module` synthesized `SUPPORT_slot_code.py` "
                f"({line_count} lines, ast_attempts={attempts}, ast_valid={ast_valid}).\n"
                "- pending: Stage 4 `lab_module` deterministic CHECK verification."
            )
            if re.search(r"(?m)^- pending: Stage 3 .*?$", sub_prog_text):
                sub_prog_text = re.sub(r"(?m)^- pending: Stage 3 .*?$", done_line, sub_prog_text, count=1)
            else:
                sub_prog_text = sub_prog_text.rstrip() + "\n" + done_line + "\n"
            sub_prog_path.write_text(sub_prog_text, encoding="utf-8")

            materialized_slots.append(
                {
                    "index": idx,
                    "slug": slug,
                    "folder": folder,
                    "slot_path": str(slot_path),
                    "core_path": str(sub_core_path),
                    "progress_path": str(sub_prog_path),
                    "line_count": line_count,
                    "attempts": attempts,
                    "ast_valid": ast_valid,
                    "owned_symbols": list(slot.get("owned_symbols") or []),
                    "defined_symbols": list(slot.get("defined_symbols") or []),
                }
            )

        dash_proc = subprocess.run(
            ["bash", str(self.plan_sh_path), "dash", str(planning_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        if dash_proc.returncode != 0:
            dash_out = (dash_proc.stdout + "\n" + dash_proc.stderr).strip()
            raise RuntimeError(f"plan.sh dash failed (rc={dash_proc.returncode}):\n{dash_out}")

        chk_proc = subprocess.run(
            ["bash", str(self.plan_sh_path), "check", "--strict", str(planning_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        chk_out = (chk_proc.stdout + "\n" + chk_proc.stderr).strip()
        passed = chk_proc.returncode == 0
        if not passed:
            raise RuntimeError(f"plan.sh check --strict failed (rc={chk_proc.returncode}):\n{chk_out}")

        return {
            "workspace_root": str(self.workspace_root),
            "planning_root": str(planning_dir),
            "core_0_path": str(core_0_path),
            "shared_header_path": str(shared_header_path),
            "assembled_module_path": str(assembled_module_path),
            "sub_node_slots": materialized_slots,
            "sitrep_recorded": bool(sitrep_text.strip()),
            "check_strict_passed": passed,
            "check_strict_output": chk_out,
        }

    def materialize_stage4_lab_check(
        self,
        *,
        source_workspace: Union[str, Path],
        shared_header_py: str,
        slot_results: List[Dict[str, Any]],
        assembled_module_py: str,
        check_passes: List[Dict[str, Any]],
        sub_node_audits: Dict[str, Dict[str, Any]],
        verdict_text: str = "",
    ) -> Dict[str, Any]:
        """Copy Stage 3 Planning/, write Stage 4 CHECK pass telemetry, repaired slots, settled CHECK/PROGRESS, and run strict check."""
        src_root = Path(source_workspace)
        src_planning = src_root / "Planning"
        if not src_planning.is_dir():
            raise FileNotFoundError(f"Missing Stage 3 Planning directory: {src_planning}")

        self.workspace_root.mkdir(parents=True, exist_ok=True)
        (self.workspace_root / ".git").mkdir(parents=True, exist_ok=True)
        planning_dir = self.workspace_root / "Planning"
        if planning_dir.exists():
            shutil.rmtree(planning_dir)
        shutil.copytree(src_planning, planning_dir)

        header_text = shared_header_py.strip() + "\n"
        if not header_text.startswith("# Shared Interface Header"):
            header_text = "# Shared Interface Header\n" + header_text
        shared_header_path = planning_dir / "SUPPORT_shared_interface_header.py"
        shared_header_path.write_text(header_text, encoding="utf-8")

        assembled_module_path = planning_dir / "SUPPORT_assembled_packfile.py"
        assembled_module_path.write_text(assembled_module_py.rstrip() + "\n", encoding="utf-8")

        core_0_path = planning_dir / "CORE_0.md"
        core_0_text = core_0_path.read_text(encoding="utf-8")
        root_id_match = re.search(r"(?m)^id:\s*(\S+)", core_0_text)
        root_id = root_id_match.group(1).strip() if root_id_match else self.project_slug

        check_pass_paths: List[str] = []
        check_pass_links: List[str] = []
        for p_idx, cp in enumerate(check_passes, start=1):
            fname = f"SUPPORT_check_pass_{p_idx}.md"
            fpath = planning_dir / fname
            passed_cnt = int(cp.get("passed_count", 0))
            total_cnt = int(cp.get("total_count", 10))
            all_ok = bool(cp.get("all_passed", False))
            repaired_here = list(cp.get("repaired_slugs") or [])
            failing_nodes = list(cp.get("failing_sub_nodes") or [])
            test_lines = list(cp.get("test_lines") or [])
            lines = [
                "---",
                f"id: {root_id}.support.check_pass_{p_idx}",
                "---",
                f"# SUPPORT Stage 4 CHECK Pass {p_idx}",
                "",
                f"- round: {p_idx}",
                f"- score: {passed_cnt}/{total_cnt}",
                f"- all_passed: {all_ok}",
                f"- attributed_failing_sub_nodes: {', '.join(failing_nodes) if failing_nodes else 'none'}",
                f"- repaired_sub_nodes_after_pass: {', '.join(repaired_here) if repaired_here else 'none'}",
                "",
                "## Test Results",
                "",
                *[f"- {tl}" for tl in test_lines],
                "",
            ]
            fb = str(cp.get("feedback_text") or "").strip()
            if fb:
                lines.extend(["## Lab Feedback", "", "```text", fb[:2500], "```", ""])
            fpath.write_text("\n".join(lines), encoding="utf-8")
            check_pass_paths.append(str(fpath))
            check_pass_links.append(
                f"- [{fname}]({fname}) — Stage 4 CHECK pass {p_idx} ({passed_cnt}/{total_cnt})"
            )

        core_0_text = re.sub(
            r"(?m)^(\s*repo:\s*).*$",
            rf"\g<1>{self.workspace_root.name}",
            core_0_text,
            count=1,
        )
        add_links = [lnk for lnk in check_pass_links if lnk not in core_0_text]
        if add_links:
            core_0_text = core_0_text.rstrip() + "\n" + "\n".join(add_links) + "\n"
        core_0_path.write_text(core_0_text, encoding="utf-8")

        final_cp = check_passes[-1] if check_passes else {}
        final_passed = int(final_cp.get("passed_count", 0))
        final_total = int(final_cp.get("total_count", 10))
        all_passed = bool(final_cp.get("all_passed", False))
        all_repaired = sorted(
            {slug for cp in check_passes for slug in (cp.get("repaired_slugs") or [])}
        )
        repaired_str = ", ".join(all_repaired) if all_repaired else "none"
        verdict_label = "PASS" if all_passed else "FAIL"

        root_check_path = planning_dir / "CHECK_0.md"
        root_check_text = root_check_path.read_text(encoding="utf-8")
        if all_passed:
            root_check_text = root_check_text.replace("- [ ]", "- [x]")
        audit_block = (
            "\n## Stage 4 CHECK Passes\n\n"
            f"- final_score: {final_passed}/{final_total}\n"
            f"- passes_executed: {len(check_passes)}\n"
            f"- repaired_sub_nodes: {repaired_str}\n"
            f"- verdict: {verdict_label}\n"
        )
        if "## Stage 4 CHECK Passes" not in root_check_text:
            root_check_text = root_check_text.rstrip() + "\n" + audit_block
        root_check_path.write_text(root_check_text, encoding="utf-8")

        prog_0_path = planning_dir / "PROGRESS.md"
        prog_0_text = prog_0_path.read_text(encoding="utf-8")
        stage4_line = (
            f"- {'done' if all_passed else 'blocked'}: Stage 4 `lab_module` deterministic CHECK "
            f"({final_passed}/{final_total} across {len(check_passes)} pass(es), "
            f"repaired=[{repaired_str}], verdict={verdict_label})."
        )
        if re.search(r"(?m)^- pending: Stage 4 .*?$", prog_0_text):
            prog_0_text = re.sub(r"(?m)^- pending: Stage 4 .*?$", stage4_line, prog_0_text, count=1)
        elif stage4_line not in prog_0_text:
            prog_0_text = prog_0_text.rstrip() + "\n" + stage4_line + "\n"
        prog_0_path.write_text(prog_0_text, encoding="utf-8")

        materialized_slots: List[Dict[str, Any]] = []
        for slot in slot_results:
            idx = int(slot.get("index", 0))
            slug = str(slot.get("slug", "")).strip()
            folder = str(slot.get("folder") or f"node_0_{idx}_{slug}").strip()
            sub_dir = planning_dir / folder
            if not sub_dir.is_dir():
                matches = sorted(p for p in planning_dir.glob(f"node_0_*_{slug}") if p.is_dir())
                if not matches:
                    raise FileNotFoundError(f"Missing sub_node directory for {slug}: {sub_dir}")
                sub_dir = matches[0]
                folder = sub_dir.name

            slot_code_py = str(slot.get("slot_code_py") or "").rstrip() + "\n"
            slot_path = sub_dir / "SUPPORT_slot_code.py"
            slot_path.write_text(slot_code_py, encoding="utf-8")

            audit = sub_node_audits.get(slug, {})
            slot_ok = bool(audit.get("passed", all_passed))
            slot_tests = list(audit.get("tests") or [])
            slot_repaired = bool(audit.get("repaired", False))
            repair_rounds = list(audit.get("repair_rounds") or [])
            line_count = len(slot_code_py.splitlines())

            sub_core_path = sub_dir / f"CORE_0_{idx}_{slug}.md"
            if not sub_core_path.is_file():
                core_candidates = sorted(sub_dir.glob("CORE_0_*.md"))
                if not core_candidates:
                    raise FileNotFoundError(f"Missing sub_node CORE file in {sub_dir}")
                sub_core_path = core_candidates[0]
            sub_core_text = sub_core_path.read_text(encoding="utf-8")
            settled_note = (
                f"Stage 4 lab_module CHECK settled ({'PASS' if slot_ok else 'FAIL'}, "
                f"repaired={slot_repaired}, rounds={repair_rounds})"
            )
            sub_core_text = re.sub(
                r"(?m)^settled_by:.*$",
                f"settled_by: {settled_note}",
                sub_core_text,
                count=1,
            )
            sub_core_path.write_text(sub_core_text, encoding="utf-8")

            sub_check_path = sub_dir / f"CHECK_0_{idx}_{slug}.md"
            if not sub_check_path.is_file():
                chk_candidates = sorted(sub_dir.glob("CHECK_0_*.md"))
                if not chk_candidates:
                    raise FileNotFoundError(f"Missing sub_node CHECK file in {sub_dir}")
                sub_check_path = chk_candidates[0]
            sub_check_text = sub_check_path.read_text(encoding="utf-8")
            if slot_ok:
                sub_check_text = sub_check_text.replace("- [ ]", "- [x]")
            sub_audit_md = (
                "\n## Stage 4 sub_node Audit\n\n"
                f"- status: {'settled' if slot_ok else 'failing'}\n"
                f"- attributed_tests: {', '.join(slot_tests) if slot_tests else 'none'}\n"
                f"- repaired_in_stage4: {slot_repaired}\n"
                f"- repair_rounds: {repair_rounds}\n"
            )
            if "## Stage 4 sub_node Audit" not in sub_audit_md or "## Stage 4 sub_node Audit" not in sub_check_text:
                sub_check_text = sub_check_text.rstrip() + "\n" + sub_audit_md
            sub_check_path.write_text(sub_check_text, encoding="utf-8")

            sub_prog_path = sub_dir / "PROGRESS.md"
            sub_prog_text = sub_prog_path.read_text(encoding="utf-8")
            sub_done_line = (
                f"- {'done' if slot_ok else 'blocked'}: Stage 4 `lab_module` CHECK "
                f"{'settled (complete)' if slot_ok else 'failed'} "
                f"({len(slot_tests)} attributed test(s), repaired={slot_repaired}, lines={line_count})."
            )
            if re.search(r"(?m)^- pending: Stage 4 .*?$", sub_prog_text):
                sub_prog_text = re.sub(r"(?m)^- pending: Stage 4 .*?$", sub_done_line, sub_prog_text, count=1)
            elif sub_done_line not in sub_prog_text:
                sub_prog_text = sub_prog_text.rstrip() + "\n" + sub_done_line + "\n"
            sub_prog_path.write_text(sub_prog_text, encoding="utf-8")

            materialized_slots.append(
                {
                    "index": idx,
                    "slug": slug,
                    "folder": folder,
                    "slot_path": str(slot_path),
                    "core_path": str(sub_core_path),
                    "check_path": str(sub_check_path),
                    "progress_path": str(sub_prog_path),
                    "line_count": line_count,
                    "passed": slot_ok,
                    "repaired": slot_repaired,
                    "repair_rounds": repair_rounds,
                    "attributed_tests": slot_tests,
                }
            )

        dash_proc = subprocess.run(
            ["bash", str(self.plan_sh_path), "dash", str(planning_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        if dash_proc.returncode != 0:
            dash_out = (dash_proc.stdout + "\n" + dash_proc.stderr).strip()
            raise RuntimeError(f"plan.sh dash failed (rc={dash_proc.returncode}):\n{dash_out}")

        chk_proc = subprocess.run(
            ["bash", str(self.plan_sh_path), "check", "--strict", str(planning_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        chk_out = (chk_proc.stdout + "\n" + chk_proc.stderr).strip()
        passed = chk_proc.returncode == 0
        if not passed:
            raise RuntimeError(f"plan.sh check --strict failed (rc={chk_proc.returncode}):\n{chk_out}")

        return {
            "workspace_root": str(self.workspace_root),
            "planning_root": str(planning_dir),
            "core_0_path": str(core_0_path),
            "root_check_path": str(root_check_path),
            "shared_header_path": str(shared_header_path),
            "assembled_module_path": str(assembled_module_path),
            "check_pass_paths": check_pass_paths,
            "sub_node_slots": materialized_slots,
            "all_passed": all_passed,
            "final_score": f"{final_passed}/{final_total}",
            "verdict_recorded": bool(verdict_text.strip()),
            "check_strict_passed": passed,
            "check_strict_output": chk_out,
        }

    def materialize_stage5_output_settlement(
        self,
        *,
        source_workspace: Union[str, Path],
        assembled_module_py: str,
        dispatch_markdown: str,
        slot_results: List[Dict[str, Any]],
        all_passed: bool = True,
        final_score: str = "10/10",
    ) -> Dict[str, Any]:
        """Copy Stage 4 Planning/, settle root + 4 sub_node CORE files, package final DISPATCH + deliverable, and verify 5 of 5 complete."""
        import ast

        src_root = Path(source_workspace)
        src_planning = src_root / "Planning"
        if not src_planning.is_dir():
            raise FileNotFoundError(f"Missing Stage 4 Planning directory: {src_planning}")

        self.workspace_root.mkdir(parents=True, exist_ok=True)
        (self.workspace_root / ".git").mkdir(parents=True, exist_ok=True)
        planning_dir = self.workspace_root / "Planning"
        if planning_dir.exists():
            shutil.rmtree(planning_dir)
        shutil.copytree(src_planning, planning_dir)

        symbol_designations: Dict[str, str] = {}
        try:
            tree = ast.parse(assembled_module_py)
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    symbol_designations[node.name] = "code (class)"
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    symbol_designations[node.name] = "code (function)"
                elif isinstance(node, ast.Assign):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            symbol_designations[tgt.id] = "code (constant)"
                elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    symbol_designations[node.target.id] = "code (constant)"
        except SyntaxError as exc:
            raise RuntimeError(f"assembled_module_py failed ast.parse in Stage 5 settlement: {exc}") from exc

        core_0_path = planning_dir / "CORE_0.md"
        core_0_text = core_0_path.read_text(encoding="utf-8")
        root_id_match = re.search(r"(?m)^id:\s*(\S+)", core_0_text)
        root_id = root_id_match.group(1).strip() if root_id_match else self.project_slug

        dispatch_path = planning_dir / "SUPPORT_final_dispatch.md"
        dispatch_body = dispatch_markdown.strip()
        if not dispatch_body.startswith("---"):
            dispatch_body = f"---\nid: {root_id}.support.final_dispatch\n---\n{dispatch_body}\n"
        else:
            dispatch_body = dispatch_body + "\n"
        dispatch_path.write_text(dispatch_body, encoding="utf-8")

        deliverable_py_path = planning_dir / "SUPPORT_final_cas_pack.py"
        deliverable_py_path.write_text(assembled_module_py.rstrip() + "\n", encoding="utf-8")

        sub_dirs = sorted(p for p in planning_dir.glob("node_0_*") if p.is_dir())
        settled_sub_nodes: List[str] = []
        for sub_dir in sub_dirs:
            core_candidates = sorted(sub_dir.glob("CORE_0_*.md"))
            if not core_candidates:
                raise FileNotFoundError(f"Missing sub_node CORE file in {sub_dir}")
            sub_core_path = core_candidates[0]
            sub_text = sub_core_path.read_text(encoding="utf-8")

            # Refine any lingering `code (object)` on module or `in_file: true` leaves from AST
            sub_text = re.sub(r"(?m)^designation:\s*code \(object\)\s*$", "designation: code (module)", sub_text)

            def _refine_leaf_yaml(m: re.Match[str]) -> str:
                sym = m.group(1).strip()
                desig = symbol_designations.get(sym, "code (function)")
                return f"{m.group(0).replace('code (object)', desig)}"

            sub_text = re.sub(
                r"(?m)^\s*-\s*name:\s*(\S+)\n\s*in_file:\s*true\n\s*designation:\s*code \(object\)\s*$",
                _refine_leaf_yaml,
                sub_text,
            )

            def _refine_leaf_bullet(m: re.Match[str]) -> str:
                sym = m.group(1).strip()
                desig = symbol_designations.get(sym, "code (function)")
                return f"- {sym} — {desig} *(in_file: true)*"

            sub_text = re.sub(
                r"(?m)^-\s*(\S+)\s+—\s+code \(object\)\s+\*\(in_file:\s*true\)\*\s*$",
                _refine_leaf_bullet,
                sub_text,
            )

            if all_passed:
                sub_text = re.sub(r"(?m)^status:\s*draft\s*$", "status: settled", sub_text, count=1)
                sub_settled_note = (
                    f"Stage 5 output_module final settlement after Stage 4 {final_score} VERDICT: PASS"
                )
                if re.search(r"(?m)^settled_by:.*$", sub_text):
                    sub_text = re.sub(r"(?m)^settled_by:.*$", f"settled_by: {sub_settled_note}", sub_text, count=1)
                else:
                    sub_text = re.sub(
                        r"(?m)^(status:\s*settled\s*)$",
                        rf"\1\nsettled_by: {sub_settled_note}",
                        sub_text,
                        count=1,
                    )
                settled_sub_nodes.append(sub_dir.name)
            sub_core_path.write_text(sub_text, encoding="utf-8")

            for chk_path in sorted(sub_dir.glob("CHECK_0_*.md")):
                chk_txt = chk_path.read_text(encoding="utf-8")
                if all_passed:
                    chk_txt = chk_txt.replace("- [ ]", "- [x]")
                chk_path.write_text(chk_txt, encoding="utf-8")

            sub_prog_path = sub_dir / "PROGRESS.md"
            if sub_prog_path.is_file():
                sub_prog_txt = sub_prog_path.read_text(encoding="utf-8")
                sub_s5_line = "- done: Stage 5 `output_module` settled `status: settled`."
                if all_passed and sub_s5_line not in sub_prog_txt:
                    sub_prog_txt = sub_prog_txt.rstrip() + "\n" + sub_s5_line + "\n"
                sub_prog_path.write_text(sub_prog_txt, encoding="utf-8")

        core_0_text = re.sub(
            r"(?m)^(\s*repo:\s*).*$",
            rf"\g<1>{self.workspace_root.name}",
            core_0_text,
            count=1,
        )
        if all_passed:
            core_0_text = re.sub(r"(?m)^status:\s*draft\s*$", "status: settled", core_0_text, count=1)
            root_settled = "Stage 5 output_module final settlement & DISPATCH packaging (10/10 CHECK PASS)"
            if re.search(r"(?m)^settled_by:.*$", core_0_text):
                core_0_text = re.sub(r"(?m)^settled_by:.*$", f"settled_by: {root_settled}", core_0_text, count=1)
            else:
                core_0_text = re.sub(
                    r"(?m)^(status:\s*settled\s*)$",
                    rf"\1\nsettled_by: {root_settled}",
                    core_0_text,
                    count=1,
                )

        stage5_links = [
            "- [SUPPORT_final_dispatch.md](SUPPORT_final_dispatch.md) — Stage 5 `output_module` `[DISPATCH]` executive summary, audit table & manifest",
            "- [SUPPORT_final_cas_pack.py](SUPPORT_final_cas_pack.py) — Final settled pure-stdlib CAS packfile deliverable",
        ]
        missing_links = [lnk for lnk in stage5_links if lnk not in core_0_text]
        if missing_links:
            insert_block = "\n".join(missing_links)
            meta_match = re.search(r"(?m)^## metadata\s*$", core_0_text)
            if meta_match:
                pos = meta_match.start()
                core_0_text = core_0_text[:pos].rstrip() + "\n" + insert_block + "\n\n" + core_0_text[pos:]
            else:
                core_0_text = core_0_text.rstrip() + "\n" + insert_block + "\n"
        core_0_path.write_text(core_0_text, encoding="utf-8")

        root_check_path = planning_dir / "CHECK_0.md"
        root_check_text = root_check_path.read_text(encoding="utf-8")
        if all_passed:
            root_check_text = root_check_text.replace("- [ ]", "- [x]")
        total_nodes = 1 + len(sub_dirs)
        settled_nodes_cnt = (1 + len(settled_sub_nodes)) if all_passed else 0
        stage5_check_block = (
            "\n## Stage 5 Final Settlement & Dispatch\n\n"
            f"- settled_nodes: {settled_nodes_cnt}/{total_nodes}\n"
            "- dispatch_recorded: True\n"
            f"- final_score: {final_score}\n"
            "- deliverable: SUPPORT_final_cas_pack.py\n"
        )
        if "## Stage 5 Final Settlement & Dispatch" not in root_check_text:
            root_check_text = root_check_text.rstrip() + "\n" + stage5_check_block
        root_check_path.write_text(root_check_text, encoding="utf-8")

        prog_0_path = planning_dir / "PROGRESS.md"
        prog_0_text = prog_0_path.read_text(encoding="utf-8")
        stage5_prog_line = (
            "- done: Stage 5 `output_module` settled all 5 RCG nodes (`5 of 5 complete`) "
            "and packaged `[DISPATCH]` deliverable."
        )
        if all_passed and stage5_prog_line not in prog_0_text:
            prog_0_text = prog_0_text.rstrip() + "\n" + stage5_prog_line + "\n"
        prog_0_path.write_text(prog_0_text, encoding="utf-8")

        dash_proc = subprocess.run(
            ["bash", str(self.plan_sh_path), "dash", str(planning_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        if dash_proc.returncode != 0:
            dash_out = (dash_proc.stdout + "\n" + dash_proc.stderr).strip()
            raise RuntimeError(f"plan.sh dash failed (rc={dash_proc.returncode}):\n{dash_out}")

        chk_proc = subprocess.run(
            ["bash", str(self.plan_sh_path), "check", "--strict", str(planning_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        chk_out = (chk_proc.stdout + "\n" + chk_proc.stderr).strip()
        passed = chk_proc.returncode == 0
        if not passed:
            raise RuntimeError(f"plan.sh check --strict failed (rc={chk_proc.returncode}):\n{chk_out}")
        if all_passed and len(sub_dirs) == 4 and "5 of 5 complete" not in chk_out:
            raise RuntimeError(
                f"Expected '5 of 5 complete' in plan.sh check --strict output, got:\n{chk_out}"
            )

        complete_summary = ""
        for line in chk_out.splitlines():
            if "complete" in line.lower() and "of" in line.lower():
                complete_summary = line.strip()
                break

        return {
            "workspace_root": str(self.workspace_root),
            "planning_root": str(planning_dir),
            "dispatch_path": str(dispatch_path),
            "deliverable_py_path": str(deliverable_py_path),
            "check_strict_passed": passed,
            "check_strict_output": chk_out,
            "complete_summary": complete_summary,
        }


def _extract_top_level_defined_names(tree: Any) -> List[str]:
    """Return ordered unique top-level symbol names defined in an AST Module."""
    import ast

    seen: Dict[str, None] = {}

    def _collect_target(t: Any) -> None:
        if isinstance(t, ast.Name):
            seen.setdefault(t.id, None)
        elif isinstance(t, (ast.Tuple, ast.List)):
            for elt in t.elts:
                _collect_target(elt)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            seen.setdefault(node.name, None)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                _collect_target(tgt)
        elif isinstance(node, ast.AnnAssign):
            _collect_target(node.target)
    return list(seen.keys())


def validate_slot_ast_gate(
    shared_header_py: str,
    slot_code_py: str,
    owned_symbols: List[str],
    co_node_excluded_symbols: List[str],
    allow_shared_header_overlap: Optional[List[str]] = None,
) -> Tuple[bool, str, List[str]]:
    """0ms local ast.parse, stdlib-only import check, placeholder rejection, and co-node ownership gate."""
    import ast
    import sys as _sys

    if not slot_code_py or not slot_code_py.strip():
        return False, "Empty slot_code_py", []

    try:
        slot_tree = ast.parse(slot_code_py)
    except SyntaxError as exc:
        return False, f"SyntaxError in slot_code_py at line {exc.lineno}: {exc.msg}", []

    combined_src = (shared_header_py.rstrip() + "\n\n" + slot_code_py.lstrip()) if shared_header_py.strip() else slot_code_py
    try:
        combined_tree = ast.parse(combined_src)
    except SyntaxError as exc:
        return False, f"SyntaxError in combined shared_header+slot at line {exc.lineno}: {exc.msg}", []

    stdlib_names = set(getattr(_sys, "stdlib_module_names", ())) | {"__future__"}
    for node in ast.walk(slot_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if root_pkg not in stdlib_names:
                    return False, f"Non-stdlib import rejected: {alias.name}", []
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0 or not node.module:
                return False, "Relative import rejected in pure-stdlib single-module slot", []
            root_pkg = node.module.split(".")[0]
            if root_pkg not in stdlib_names:
                return False, f"Non-stdlib from-import rejected: {node.module}", []

    # Reject placeholders (..., NotImplementedError, TODO, or stub-pass functions).
    if re.search(r"(?m)(?:#|\b)TODO\b", slot_code_py):
        return False, "Placeholder marker TODO rejected in slot_code_py", []

    for node in ast.walk(slot_tree):
        if isinstance(node, ast.Raise) and node.exc is not None:
            exc_node = node.exc
            exc_name = ""
            if isinstance(exc_node, ast.Call) and isinstance(exc_node.func, ast.Name):
                exc_name = exc_node.func.id
            elif isinstance(exc_node, ast.Name):
                exc_name = exc_node.id
            if exc_name == "NotImplementedError":
                return False, "NotImplementedError placeholder rejected", []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            body = list(node.body)
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                body = body[1:]
            if not body:
                return False, f"Function '{node.name}' has an empty body", []
            if len(body) == 1 and isinstance(body[0], ast.Pass):
                return False, f"Function '{node.name}' uses placeholder 'pass' body", []
            for stmt in body:
                for sub in ast.walk(stmt):
                    if (
                        isinstance(sub, ast.Expr)
                        and isinstance(sub.value, ast.Constant)
                        and sub.value.value is Ellipsis
                    ) or (
                        isinstance(sub, ast.Return)
                        and isinstance(sub.value, ast.Constant)
                        and sub.value.value is Ellipsis
                    ):
                        return False, f"Function '{node.name}' contains Ellipsis '...' placeholder", []

    defined_slot = _extract_top_level_defined_names(slot_tree)
    defined_combined = _extract_top_level_defined_names(combined_tree)
    defined_slot_set = set(defined_slot)
    defined_combined_set = set(defined_combined)
    overlap_allowed = set(allow_shared_header_overlap or [])

    missing_owned = [
        sym
        for sym in owned_symbols
        if sym not in defined_slot_set and not (sym in overlap_allowed and sym in defined_combined_set)
    ]
    if missing_owned:
        return False, f"Missing owned_symbols in slot: {missing_owned}", defined_slot

    redefined_excluded = [
        sym
        for sym in co_node_excluded_symbols
        if not sym.startswith("_") and sym not in overlap_allowed and sym in defined_slot_set
    ]
    if redefined_excluded:
        return False, f"Redefined co_node_excluded_symbols in slot: {redefined_excluded}", defined_slot

    return True, f"AST gate OK ({len(defined_slot)} top-level defs, {len(owned_symbols)} owned)", defined_slot


class FiveModuleMind:
    """Orchestrates the 5 standardized `Module` instances (and internal `logistics_module` cluster sub-modules)."""

    def __init__(
        self,
        lab_tool_hook: Optional[Callable[[str, List[Message]], Tuple[bool, str]]] = None,
        input_section_size: int = 560,
        coder_section_size: int = 420,
        input_local_depth: int = 2,
        logistics_section_size: int = 560,
        logistics_local_depth: int = 1,
        answer_canvas: Optional[AnswerCanvas] = None,
        worker_section_size: Optional[int] = None,
    ) -> None:
        eff_coder_section_size = coder_section_size if worker_section_size is None else worker_section_size
        self.commons_shelf: Dict[str, str] = {}
        self.answer_canvas: AnswerCanvas = answer_canvas or AnswerCanvas()
        input_identity = (
            "You are `input_module` — G-2 Intelligence & Reconnaissance in a 5-Module Military Staff Mind. "
            "Your ONLY job is to read the incoming external user request, preserve every technical requirement, constant, "
            "signature, formula, and invariant intact, and emit standardized `[INTSUM]` + `=== PROJECTED_FACTOID_LEAVES ===` "
            "+ `=== ANSWER_CANVAS ===` for `logistics_module`. Do NOT write implementation code."
        )
        logistics_identity = (
            "You are `logistics_module` — Operations, Sustainment & Dispatch HQ in a Software Engineering & Algorithm Synthesis Mind "
            "(military staff terms G-3/G-4/OPORD/FRAGO/STAFF_REPORT/PARCEL SLIP are strictly document structure labels for routing Python code synthesis & unit-test verification between `coder_module`, `lab_module`, and `output_module`). "
            "You coordinate internal cluster liaison desks (`coder_cluster_liaison`, `lab_cluster_liaison`, `output_cluster_liaison`), "
            "assess AOR boundaries, synthesize 5-paragraph `[OPORD]` (or `[FRAGO]` on `VERDICT: FAIL` repair ticks), "
            "refine `=== ANSWER_CANVAS ===`, stamp ETA/fund/priority weights, and dispatch `Message` envelopes. "
            "CRITICAL: Every claim MUST refer strictly to the software specification, Python functions, constants, data structures, binary formats, and `ANSWER_CANVAS` symbols in the input. "
            "NEVER invent physical inventory, warehouses, shipping, reagents, manufacturing batches, or email/SMS teams. "
            "When `input_module` delivers a software specification requiring Python code synthesis for `ANSWER_CANVAS`, `logistics_module` MUST stamp `NEXT_RECEIVER: coder_module` and `RESPOND_TO: lab_module, output_module`."
        )
        coder_identity = (
            "You are `coder_module` — Line Engineering Unit in a 5-Module Military Staff Mind. "
            "Your job is to synthesize or repair the complete pure-stdlib Python implementation as standardized `[SITREP]` + "
            "```python ... ``` painted onto `ANSWER_CANVAS` from the `[OPORD]`/`[FRAGO]` and `[TESTREP]` failure diagnostics."
        )
        lab_identity = (
            "You are `lab_module` — Proving Ground & Technical Archive in a 5-Module Military Staff Mind. "
            "Your job is to verify engineering deliverables via deterministic checks and Commons Shelf access, "
            "and emit standardized `[TESTREP]` (`VERDICT: PASS` or `VERDICT: FAIL` + actionable repair diagnostics)."
        )
        output_identity = (
            "You are `output_module` — Adjutant General / Official Dispatches in a 5-Module Military Staff Mind. "
            "Your job is to emit standardized `[DISPATCH]` delivering the final verified solution satisfying `ANSWER_CANVAS`."
        )

        self.input_module = Module(
            "input_module",
            "G-2 Intelligence & Reconnaissance (INTSUM): digest raw task specs via Pyramid and emit [INTSUM] + PROJECTED_FACTOID_LEAVES + ANSWER_CANVAS.",
            section_size=input_section_size,
            local_depth=input_local_depth,
            module_identity=input_identity,
            pyramid_mode="digestion",
            commons_shelf=self.commons_shelf,
            doc_form="INTSUM",
        )

        coder_liaison = Module(
            "coder_cluster_liaison",
            "Internal Software Engineering Liaison Desk for coder_module (Python Code Synthesis Cluster).",
            section_size=0,
            local_depth=0,
            module_identity=(
                "You are `coder_cluster_liaison`, internal software-engineering liaison inside `logistics_module` mirroring `coder_module` "
                "(STAFF_REPORT is strictly a document structure label for Python code synthesis routing). "
                "Assess Python synthesis/repair scope, partition ALL `ANSWER_CANVAS` required symbols into 4 dependency-ordered PlanPlan `sub_node` groups "
                "via `SUB_NODE: <slug> | SYMBOLS: <comma-separated exact symbols> | DEPS: <prior sub_node slugs or none> | BRIEF: <one-line contract>` lines "
                "(strictly using `super_node`/`sub_node`/`co-node`), and estimate ETA_TICKS & fund_share. "
                "NEVER invent physical inventory, warehouses, shipping, reagents, or manufacturing batches."
            ),
            pyramid_mode="triage",
            commons_shelf=self.commons_shelf,
            aor=(
                "Software engineering synthesis/repair scope for coder_module: partition all Answer Canvas required "
                "Python symbols into dependency-ordered PlanPlan sub_node slices (`SUB_NODE:` lines), map internal code dependencies, and estimate coder ETA_TICKS & fund_share."
            ),
            parent_module="logistics_module",
            doc_form="STAFF_REPORT",
        )
        lab_liaison = Module(
            "lab_cluster_liaison",
            "Internal Software Verification Liaison Desk for lab_module (Unit-Test & QA Cluster).",
            section_size=0,
            local_depth=0,
            module_identity=(
                "You are `lab_cluster_liaison`, internal software-QA liaison inside `logistics_module` mirroring `lab_module` "
                "(STAFF_REPORT is strictly a document structure label for deterministic unit-test verification routing). "
                "Enumerate deterministic Python invariants/edge-cases to verify, flag Commons/raw_user_input needs, and diagnose FAIL root causes. "
                "NEVER invent physical inventory, warehouses, shipping, reagents, or manufacturing batches."
            ),
            pyramid_mode="triage",
            commons_shelf=self.commons_shelf,
            aor=(
                "Software QA & unit-test verification desk for lab_module: enumerate deterministic Python invariants/edge-cases to verify, "
                "flag whether raw_user_input or Commons resources are needed, and diagnose FAIL root causes on repair ticks."
            ),
            parent_module="logistics_module",
            doc_form="STAFF_REPORT",
        )
        output_liaison = Module(
            "output_cluster_liaison",
            "Internal Deliverable Readiness Liaison Desk for output_module (Final Module Packaging Cluster).",
            section_size=0,
            local_depth=0,
            module_identity=(
                "You are `output_cluster_liaison`, internal deliverable-readiness liaison inside `logistics_module` mirroring `output_module` "
                "(STAFF_REPORT is strictly a document structure label for final Python deliverable packaging). "
                "Check Answer Canvas completeness criteria, define final response_recipients chain (`coder_module -> lab_module -> output_module`), and verify readiness when PASS arrives. "
                "NEVER invent physical inventory, warehouses, shipping, reagents, or manufacturing batches."
            ),
            pyramid_mode="triage",
            commons_shelf=self.commons_shelf,
            aor=(
                "Software deliverable readiness desk for output_module: check Answer Canvas completeness criteria, "
                "define final response_recipients chain, and verify readiness when PASS arrives."
            ),
            parent_module="logistics_module",
            doc_form="STAFF_REPORT",
        )

        self.logistics_module = Module(
            "logistics_module",
            "G-3/G-4 Operations, Sustainment & Dispatch HQ (OPORD/FRAGO): consult cluster liaisons, run shallow triage Pyramid, and dispatch OPORD/FRAGO.",
            section_size=logistics_section_size,
            local_depth=logistics_local_depth,
            module_identity=logistics_identity,
            pyramid_mode="triage",
            commons_shelf=self.commons_shelf,
            aor="G-3/G-4 operational coordination, task routing, resource allocation, and repair dispatch.",
            doc_form="OPORD",
            sub_modules={
                "coder_cluster_liaison": coder_liaison,
                "lab_cluster_liaison": lab_liaison,
                "output_cluster_liaison": output_liaison,
            },
        )
        self.coder_module = Module(
            "coder_module",
            "Line Engineering Unit (SITREP): synthesize or repair complete pure-stdlib Python code onto ANSWER_CANVAS.",
            section_size=eff_coder_section_size,
            local_depth=1,
            module_identity=coder_identity,
            pyramid_mode="digestion",
            commons_shelf=self.commons_shelf,
            doc_form="SITREP",
        )
        self.worker_module = self.coder_module
        self.lab_module = Module(
            "lab_module",
            "Proving Ground & Technical Archive (TESTREP): run deterministic verification checks and issue PASS/FAIL TESTREP.",
            section_size=0,
            local_depth=0,
            tool_hook=lab_tool_hook,
            module_identity=lab_identity,
            pyramid_mode="digestion",
            commons_shelf=self.commons_shelf,
            doc_form="TESTREP",
        )
        self.output_module = Module(
            "output_module",
            "Adjutant General / Official Dispatches (DISPATCH): deliver final verified solution satisfying ANSWER_CANVAS.",
            section_size=0,
            local_depth=0,
            module_identity=output_identity,
            pyramid_mode="digestion",
            commons_shelf=self.commons_shelf,
            doc_form="DISPATCH",
        )
        self.modules: Dict[str, Module] = {
            "input_module": self.input_module,
            "logistics_module": self.logistics_module,
            "coder_module": self.coder_module,
            "lab_module": self.lab_module,
            "output_module": self.output_module,
        }
        self.trace: List[Dict[str, Any]] = []

    def run(
        self,
        *args: Any,
        show_progress: Optional[bool] = None,
        emit_live_flow: Optional[bool] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Run the 5-Module Mind with an always-on dual live progress bar (disable via show_progress=False)."""
        task_spec = kwargs.get("task_spec") if "task_spec" in kwargs else (args[0] if len(args) > 0 else "")
        backend = kwargs.get("backend") if "backend" in kwargs else (args[1] if len(args) > 1 else None)
        max_ticks = kwargs.get("max_ticks") if "max_ticks" in kwargs else (args[2] if len(args) > 2 else 12)
        if show_progress is None:
            show_progress = not isinstance(backend, MockDeterministicBackend)
        if emit_live_flow is None:
            emit_live_flow = not isinstance(backend, MockDeterministicBackend)
        if (not show_progress and not emit_live_flow) or backend is None:
            return self._run_impl(*args, **kwargs)

        model_name = str(getattr(backend, "model_name", "") or type(backend).__name__)
        recorder = (
            LiveMindStreamRecorder(
                title=f"5-Module Mind Live ({model_name})",
                model=model_name,
                enabled=bool(emit_live_flow),
            )
            if emit_live_flow
            else None
        )
        if recorder is not None:
            recorder.sub_modules["logistics_module"] = list(self.logistics_module.sub_modules.keys())
            recorder.start(total_calls_est=47)
            recorder.record_pathway(0, "user", "input_module", "service", len(str(task_spec)), str(task_spec), doc_form="RAW_TASK")

        if show_progress:
            tracker = _LiveProgressTracker(max_ticks=int(max_ticks), recorder=recorder)
            wrapped_backend: LLMBackend = _ProgressBackendProxy(backend, tracker)
        else:
            tracker = _LiveProgressTracker(max_ticks=int(max_ticks), recorder=recorder)
            wrapped_backend = _ProgressBackendProxy(backend, tracker)

        new_args = list(args)
        new_kwargs = dict(kwargs)
        if "backend" in new_kwargs:
            new_kwargs["backend"] = wrapped_backend
        elif len(new_args) > 1:
            new_args[1] = wrapped_backend

        orig_hook = self.lab_module.tool_hook

        def _tracked_hook(combined_payload: str, msgs: List[Message]) -> Tuple[bool, str]:
            assert orig_hook is not None
            ok, report = orig_hook(combined_payload, msgs)
            m = re.search(r"(\d+/\d+)", report)
            status = f"{m.group(1)} {'PASS' if ok else 'repair'}" if m else ("PASS" if ok else "repair")
            tracker.set_tests(status)
            return ok, report

        self.logistics_module._live_recorder = recorder
        self.logistics_module._live_tracker = tracker
        orig_steps = {}
        for mod in (self.input_module, self.logistics_module, self.coder_module, self.lab_module, self.output_module):
            orig_step = mod.trinity.step
            orig_steps[id(mod)] = (mod, orig_step)

            def _make_step_wrapper(m_ref: Module, step_fn: Any) -> Any:
                def _wrapped_step(role_brief: str, inbox: List[Message], b: LLMBackend, tick: int, tool_hook: Any = None) -> Any:
                    tracker.start_module(tick, m_ref.name, m_ref.trinity.service.pyramid.local_depth)
                    try:
                        res = step_fn(role_brief, inbox, b, tick, tool_hook=tool_hook)
                        outbound, pyr_res = res
                        if recorder is not None:
                            if pyr_res is not None:
                                recorder.record_pyramid_shape(m_ref.name, pyr_res)
                            for msg in outbound:
                                recorder.record_pathway(
                                    tick, msg.sender, msg.receiver, msg.kind, len(msg.payload), msg.payload, doc_form=msg.doc_form
                                )
                        return res
                    finally:
                        tracker.finish_module()
                return _wrapped_step

            mod.trinity.step = _make_step_wrapper(mod, orig_step)

        if orig_hook is not None:
            self.lab_module.tool_hook = _tracked_hook
        try:
            out = self._run_impl(*new_args, **new_kwargs)
            tracker.close(final_ticks=len(out.get("trace", [])))
            if recorder is not None:
                recorder.finish("completed")
            return out
        except Exception as exc:
            tracker.close()
            if recorder is not None and recorder.status == "running":
                recorder.finish("failed", error=f"{type(exc).__name__}: {exc}")
            raise
        except BaseException as exc:
            tracker.close()
            if recorder is not None and recorder.status == "running":
                recorder.finish("failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            if recorder is not None and recorder.status == "running":
                recorder.finish("failed", error="Aborted before completion")
            self.logistics_module._live_recorder = None
            self.logistics_module._live_tracker = None
            self.lab_module.tool_hook = orig_hook
            for mod, orig_step in orig_steps.values():
                mod.trinity.step = orig_step

    def _run_impl(
        self,
        task_spec: str,
        backend: LLMBackend,
        max_ticks: int = 10,
        answer_canvas: Optional[AnswerCanvas] = None,
    ) -> Dict[str, Any]:
        canvas = answer_canvas or self.answer_canvas
        canvas_plain = _extract_answer_canvas(task_spec) or canvas.to_plain()
        self.commons_shelf["raw_user_input"] = task_spec
        self.commons_shelf["answer_canvas"] = canvas_plain
        self.input_module.trinity._active_answer_canvas = canvas_plain

        self.input_module.inbox.append(
            Message(
                sender="user",
                receiver="input_module",
                kind="service",
                response_recipients=["output_module"],
                payload=task_spec,
                tick=0,
            )
        )
        order = ["input_module", "logistics_module", "coder_module", "lab_module", "output_module"]
        for tick in range(1, max_ticks + 1):
            delivered_any = False
            for mname in order:
                mod = self.modules[mname]
                if not mod.inbox:
                    continue
                delivered_any = True
                outbound = mod.tick_step(backend, tick=tick)
                mod.outbox.clear()
                self.trace.append(
                    {
                        "tick": tick,
                        "module": mname,
                        "outbound": [(m.sender, m.receiver, m.kind, len(m.payload)) for m in outbound],
                        "pyramid_counts": mod.last_pyramid.call_counts if mod.last_pyramid else None,
                    }
                )
                for msg in outbound:
                    recv = _normalize_module_name(msg.receiver)
                    msg.receiver = recv
                    if recv in self.modules:
                        self.modules[recv].inbox.append(msg)
            if not delivered_any:
                break
        final_out = self.output_module.trinity.service.public_stack[-1] if self.output_module.trinity.service.public_stack else ""
        return {
            "ticks_run": len(self.trace),
            "trace": self.trace,
            "final_output": final_out,
            "coder_pyramid": self.coder_module.last_pyramid,
            "worker_pyramid": self.coder_module.last_pyramid,
            "input_pyramid": self.input_module.last_pyramid,
            "logistics_pyramid": self.logistics_module.last_pyramid,
            "commons_shelf": dict(self.commons_shelf),
        }


VALID_CHUNKER_PY = '''"""Pure-stdlib file chunker supporting fixed and Gear content-defined chunking."""

import hashlib
import random
import time

MASK64 = (1 << 64) - 1
GEAR_SEED = 0x9E3779B97F4A7C15
READ_BLOCK = 1 << 20
FIXED = "fixed"
CONTENT_DEFINED = "content_defined"


def gear_table(seed=GEAR_SEED):
    """One 64-bit value per possible byte, the same on every machine and run."""
    rng = random.Random(seed)
    return [rng.getrandbits(64) for _ in range(256)]


GEAR = gear_table()


def mask_for_average(avg_size):
    """The hash mask whose expected run length is `avg_size` bytes."""
    bits = max(1, avg_size.bit_length() - 1)
    return (1 << bits) - 1


def iter_fixed(handle, size):
    """Yield successive `size`-byte pieces of an open binary file."""
    while True:
        piece = handle.read(size)
        if not piece:
            break
        yield piece


def iter_content_defined(handle, min_size, avg_size, max_size):
    """Yield pieces cut at boundaries chosen by the content itself."""
    mask = mask_for_average(avg_size)
    buffer = bytearray()
    rolling = 0
    while True:
        block = handle.read(READ_BLOCK)
        if not block:
            break
        for b in block:
            buffer.append(b)
            n = len(buffer)
            if n > min_size:
                rolling = ((rolling << 1) + GEAR[b]) & MASK64
                if (rolling & mask) == 0 or n >= max_size:
                    yield bytes(buffer)
                    buffer.clear()
                    rolling = 0
            elif n >= max_size:
                yield bytes(buffer)
                buffer.clear()
                rolling = 0
    if buffer:
        yield bytes(buffer)


def iter_pieces(handle, strategy, min_size, avg_size, max_size):
    """Dispatch to the chosen strategy."""
    if strategy == FIXED:
        return iter_fixed(handle, avg_size)
    if strategy == CONTENT_DEFINED:
        return iter_content_defined(handle, min_size, avg_size, max_size)
    raise ValueError(f"Unknown chunking strategy: {strategy!r}")


def piece_name(piece):
    """The storage name of a piece: a hash of its own bytes."""
    return hashlib.sha256(piece).hexdigest()


def benchmark(path, strategy, min_size, avg_size, max_size, limit_bytes=None):
    """Measure one strategy on one real file. Returns a dict of measurements."""
    t0 = time.monotonic()
    total_bytes = 0
    pieces = 0
    with open(path, "rb") as handle:
        for piece in iter_pieces(handle, strategy, min_size, avg_size, max_size):
            total_bytes += len(piece)
            pieces += 1
            if limit_bytes is not None and total_bytes >= limit_bytes:
                break
    elapsed = time.monotonic() - t0
    return {
        "strategy": strategy,
        "path": str(path),
        "bytes": total_bytes,
        "pieces": pieces,
        "seconds": round(elapsed, 3),
        "mb_per_second": None if elapsed <= 0 else round(total_bytes / 1048576 / elapsed, 1),
        "mean_piece_bytes": total_bytes // pieces if pieces else 0,
    }
'''

class MockDeterministicBackend:
    """Offline deterministic backend verifying Pyramid calls + layer batching + coder->lab->coder(repair)->lab(pass)->output."""

    def __init__(self, test_repair_loop: bool = True) -> None:
        self.test_repair_loop = test_repair_loop
        self.coder_calls = 0
        self.worker_calls = 0
        self.batch_calls: List[int] = []

    def complete(self, role: str, system_prompt: str, user_prompt: str, max_new_tokens: int = 512) -> str:
        if (
            ".coder_cluster_liaison." in role
            or role.startswith("coder_cluster_liaison.")
            or ".worker_cluster_liaison." in role
            or role.startswith("worker_cluster_liaison.")
        ):
            if role.endswith(".state"):
                return "coder_cluster_liaison RCG active: assessing coder synthesis scope and Answer Canvas symbols."
            if role.endswith(".context"):
                return "AOR: coder_module engineering synthesis & dependency mapping; preserve all constants and signatures."
            return (
                "[STAFF_REPORT coder_cluster_liaison]\n"
                "Engineering Scope: partition all 21 Answer Canvas packfile symbols into 4 dependency-ordered PlanPlan sub_node slices.\n"
                "SUB_NODE: constants_and_types | SYMBOLS: GLOBAL_ENDIAN_AND_MAGIC, MASK64, GEAR_SEED, MIN_CHUNK, AVG_CHUNK, MAX_CHUNK, READ_BLOCK, FLAG_RAW, FLAG_ZLIB, PackIntegrityError, ChunkEntry, ManifestEntry | DEPS: none | BRIEF: Packfile constants, bitmasks, flags, PackIntegrityError exception, and ChunkEntry/ManifestEntry dataclasses\n"
                "SUB_NODE: gear_cdc | SYMBOLS: gear_table, mask_for_average, iter_fixed, iter_content_defined, iter_cdc | DEPS: constants_and_types | BRIEF: Deterministic Gear hash table, mask calculation, fixed-size and Gear-CDC streaming chunkers\n"
                "SUB_NODE: pack_io | SYMBOLS: write_pack, read_pack | DEPS: constants_and_types, gear_cdc | BRIEF: Binary packfile writer and strict reader with header, zlib payload compression, manifest, and SHA-256 footer validation\n"
                "SUB_NODE: verify_and_diff | SYMBOLS: verify_pack, diff_packs | DEPS: constants_and_types, pack_io | BRIEF: Packfile integrity verification and cross-pack manifest/chunk diffing\n"
                "Suggested ETA_TICKS: 2 | FUND_SHARE: 0.55 | PRIORITY: 1.0"
            )
        if ".lab_cluster_liaison." in role or role.startswith("lab_cluster_liaison."):
            if role.endswith(".state"):
                return "lab_cluster_liaison RCG active: QA proving-ground criteria ready."
            if role.endswith(".context"):
                return "AOR: deterministic invariants, PackIntegrityError checks, and Commons raw_user_input flag."
            return (
                "[STAFF_REPORT lab_cluster_liaison]\n"
                "QA Invariants: verify round-trip fixed/CDC chunking, footer SHA-256, and PackIntegrityError on corruption.\n"
                "Commons raw_user_input needed by lab_module: yes."
            )
        if ".output_cluster_liaison." in role or role.startswith("output_cluster_liaison."):
            if role.endswith(".state"):
                return "output_cluster_liaison RCG active: deliverable readiness criteria loaded."
            if role.endswith(".context"):
                return "AOR: Answer Canvas completeness and final response_recipients chain."
            return (
                "[STAFF_REPORT output_cluster_liaison]\n"
                "Deliverable Readiness: require ```python ... ``` module + VERDICT: PASS; RESPOND_TO: lab_module, output_module."
            )
        if role == "local_mixer":
            return "MIXED_LOCAL: " + " + ".join(line.strip() for line in user_prompt.splitlines() if line.strip()[:1].isalpha())[:120]
        if role == "global_mixer":
            return "MIXED_GLOBAL: " + " | ".join(line.strip() for line in user_prompt.splitlines()[:4])[:120]
        if role == "global_infuser":
            return "GLOBAL_INFUSED_BRANCH: " + user_prompt.splitlines()[-1][:100]
        if role == "local_infuser":
            if "[PARCEL SLIP" in user_prompt:
                return (
                    "[PARCEL SLIP | LEAD: coder_module | VERIFY: lab_module | DEPENDS_ON: shared_constants | ETA_TICKS: 2]\n"
                    + user_prompt.splitlines()[-2][:100]
                )
            return "LOCAL_INFUSED: " + user_prompt.splitlines()[-2][:100]
        if role == "input_module.service":
            return (
                "[input_module.service] Digested structured task brief.\n"
                "NEXT_RECEIVER: logistics_module\n"
                "SUGGESTED_CONTACTS: logistics_module, coder_module, lab_module"
            )
        if role == "logistics_module.service":
            return (
                "[OPORD]\n"
                "1. Situation: input_module delivered digested CAS packfile INTSUM and 21-symbol Answer Canvas.\n"
                "2. Mission: Dispatch pure-stdlib Python synthesis across 4 dependency-ordered PlanPlan sub_nodes.\n"
                "3. Execution:\n"
                "SUB_NODE: constants_and_types | SYMBOLS: GLOBAL_ENDIAN_AND_MAGIC, MASK64, GEAR_SEED, MIN_CHUNK, AVG_CHUNK, MAX_CHUNK, READ_BLOCK, FLAG_RAW, FLAG_ZLIB, PackIntegrityError, ChunkEntry, ManifestEntry | DEPS: none | BRIEF: Packfile constants, bitmasks, flags, PackIntegrityError exception, and ChunkEntry/ManifestEntry dataclasses\n"
                "SUB_NODE: gear_cdc | SYMBOLS: gear_table, mask_for_average, iter_fixed, iter_content_defined, iter_cdc | DEPS: constants_and_types | BRIEF: Deterministic Gear hash table, mask calculation, fixed-size and Gear-CDC streaming chunkers\n"
                "SUB_NODE: pack_io | SYMBOLS: write_pack, read_pack | DEPS: constants_and_types, gear_cdc | BRIEF: Binary packfile writer and strict reader with header, zlib payload compression, manifest, and SHA-256 footer validation\n"
                "SUB_NODE: verify_and_diff | SYMBOLS: verify_pack, diff_packs | DEPS: constants_and_types, pack_io | BRIEF: Packfile integrity verification and cross-pack manifest/chunk diffing\n"
                "4. Sustainment/Resources: ETA_TICKS: 2, FUND_SHARE: 0.55, PRIORITY: 1.0.\n"
                "5. Command & Signal:\n"
                "NEXT_RECEIVER: coder_module\n"
                "RESPOND_TO: lab_module, output_module\n"
                "ETA_TICKS: 2\n"
                "PRIORITY: 1.0\n"
                "FUND_SHARE: 0.55\n"
                "SUGGESTED_CONTACTS: coder_module, lab_module, output_module"
            )
        if role in ("coder_module.service", "worker_module.service"):
            self.coder_calls += 1
            self.worker_calls = self.coder_calls
            if self.test_repair_loop and self.coder_calls == 1:
                broken = VALID_CHUNKER_PY.replace("for _ in range(256)", "for _ in range(128)")
                return (
                    f"Initial candidate (pre-repair):\n```python\n{broken}\n```\n"
                    "NEXT_RECEIVER: lab_module\n"
                    "SUGGESTED_CONTACTS: lab_module, output_module"
                )
            return (
                f"Verified candidate:\n```python\n{VALID_CHUNKER_PY}\n```\n"
                "NEXT_RECEIVER: lab_module\n"
                "SUGGESTED_CONTACTS: lab_module, output_module"
            )
        if role == "coder_module.shared_header_freeze":
            return (
                "[HEADER_FREEZE]\n"
                "Verified cross-co-node contract: stdlib imports, 9 packfile constants, "
                "ChunkEntry/ManifestEntry dataclasses, PackIntegrityError(ValueError), "
                "Gear-CDC helpers, pack_io (>32sIIB / >IQQQ / >I), and verify_pack/diff_packs."
            )
        if role.startswith("coder_module.slot_"):
            m_owned = re.search(r"(?m)^OWNED_SYMBOLS:\s*(.+)$", user_prompt)
            wanted = [s.strip() for s in m_owned.group(1).split(",") if s.strip()] if m_owned else []
            mock_snippets: Dict[str, str] = {
                "GLOBAL_ENDIAN_AND_MAGIC": 'GLOBAL_ENDIAN_AND_MAGIC = b"CASPK\\x00\\x01\\x00"',
                "MASK64": "MASK64 = (1 << 64) - 1",
                "GEAR_SEED": "GEAR_SEED = 0x9E3779B97F4A7C15",
                "MIN_CHUNK": "MIN_CHUNK = 4096",
                "AVG_CHUNK": "AVG_CHUNK = 16384",
                "MAX_CHUNK": "MAX_CHUNK = 65536",
                "READ_BLOCK": "READ_BLOCK = 1 << 20",
                "FLAG_RAW": "FLAG_RAW = 0x00",
                "FLAG_ZLIB": "FLAG_ZLIB = 0x01",
                "PackIntegrityError": "class PackIntegrityError(ValueError):\n    pass",
                "ChunkEntry": (
                    "@dataclass(frozen=True)\nclass ChunkEntry:\n"
                    "    oid: bytes\n    raw_len: int\n    comp_len: int\n"
                    "    flags: int\n    payload: bytes"
                ),
                "ManifestEntry": (
                    "@dataclass(frozen=True)\nclass ManifestEntry:\n"
                    "    rel_path: str\n    mode: int\n    mtime_ns: int\n"
                    "    total_size: int\n    chunk_oids: Tuple[bytes, ...]"
                ),
                "gear_table": (
                    "def gear_table(seed: int = GEAR_SEED) -> List[int]:\n"
                    "    rng = random.Random(seed)\n"
                    "    return [rng.getrandbits(64) for _ in range(256)]"
                ),
                "mask_for_average": (
                    "def mask_for_average(avg_size: int) -> int:\n"
                    "    bits = max(1, avg_size.bit_length() - 1)\n"
                    "    return (1 << bits) - 1"
                ),
                "iter_fixed": (
                    "def iter_fixed(handle: BinaryIO, chunk_size: int = MIN_CHUNK) -> Iterator[Tuple[int, bytes]]:\n"
                    "    if chunk_size <= 0:\n"
                    "        raise ValueError('chunk_size must be positive')\n"
                    "    offset = 0\n"
                    "    while True:\n"
                    "        blk = handle.read(chunk_size)\n"
                    "        if not blk:\n"
                    "            break\n"
                    "        yield offset, blk\n"
                    "        offset += len(blk)"
                ),
                "iter_cdc": (
                    "def iter_cdc(\n"
                    "    handle: BinaryIO,\n"
                    "    min_size: int = MIN_CHUNK,\n"
                    "    avg_size: int = AVG_CHUNK,\n"
                    "    max_size: int = MAX_CHUNK,\n"
                    ") -> Iterator[Tuple[int, bytes]]:\n"
                    "    if not (0 < min_size <= avg_size <= max_size):\n"
                    "        raise ValueError('invalid CDC bounds')\n"
                    "    table = gear_table()\n"
                    "    mask = mask_for_average(avg_size)\n"
                    "    buf = bytearray()\n"
                    "    h = 0\n"
                    "    offset = 0\n"
                    "    while True:\n"
                    "        block = handle.read(READ_BLOCK)\n"
                    "        if not block:\n"
                    "            break\n"
                    "        for b in block:\n"
                    "            buf.append(b)\n"
                    "            h = ((h << 1) + table[b]) & MASK64\n"
                    "            n = len(buf)\n"
                    "            if n >= max_size or (n >= min_size and (h & mask) == 0):\n"
                    "                out = bytes(buf)\n"
                    "                yield offset, out\n"
                    "                offset += len(out)\n"
                    "                buf.clear()\n"
                    "                h = 0\n"
                    "    if buf:\n"
                    "        yield offset, bytes(buf)"
                ),
                "iter_content_defined": (
                    "def iter_content_defined(\n"
                    "    handle: BinaryIO,\n"
                    "    min_size: int = MIN_CHUNK,\n"
                    "    avg_size: int = AVG_CHUNK,\n"
                    "    max_size: int = MAX_CHUNK,\n"
                    ") -> Iterator[Tuple[int, bytes]]:\n"
                    "    return iter_cdc(handle, min_size=min_size, avg_size=avg_size, max_size=max_size)"
                ),
                "write_pack": (
                    "def _validate_rel_path(rel_path: str) -> str:\n"
                    "    if not isinstance(rel_path, str) or not rel_path or rel_path.startswith('/') or '\\\\' in rel_path or '\\x00' in rel_path:\n"
                    "        raise ValueError(f'Invalid rel_path: {rel_path!r}')\n"
                    "    parts = rel_path.split('/')\n"
                    "    if any(p in ('', '.', '..') for p in parts):\n"
                    "        raise ValueError(f'Invalid rel_path segment: {rel_path!r}')\n"
                    "    return rel_path\n\n"
                    "def _encode_manifest(entries: List[ManifestEntry]) -> bytes:\n"
                    "    ordered = sorted(entries, key=lambda e: e.rel_path.encode('utf-8'))\n"
                    "    out = bytearray(struct.pack('>Q', len(ordered)))\n"
                    "    for ent in ordered:\n"
                    "        pb = ent.rel_path.encode('utf-8')\n"
                    "        out.extend(struct.pack('>Q', len(pb)))\n"
                    "        out.extend(pb)\n"
                    "        out.extend(struct.pack('>IQQQ', ent.mode, ent.mtime_ns, ent.total_size, len(ent.chunk_oids)))\n"
                    "        out.extend(b''.join(ent.chunk_oids))\n"
                    "    return bytes(out)\n\n"
                    "def write_pack(\n"
                    "    out_path: Union[Path, str],\n"
                    "    files_map: Dict[str, bytes],\n"
                    "    mtime_ns: Optional[int] = None,\n"
                    "    mode: int = 0o644,\n"
                    ") -> Dict[str, Any]:\n"
                    "    ts = int(time.time_ns()) if mtime_ns is None else int(mtime_ns)\n"
                    "    chunks: List[ChunkEntry] = []\n"
                    "    seen: Dict[bytes, ChunkEntry] = {}\n"
                    "    entries: List[ManifestEntry] = []\n"
                    "    for rel in sorted(files_map.keys(), key=lambda p: p.encode('utf-8')):\n"
                    "        _validate_rel_path(rel)\n"
                    "        raw_bytes = bytes(files_map[rel])\n"
                    "        c_oids: List[bytes] = []\n"
                    "        if raw_bytes:\n"
                    "            for _, chunk in iter_cdc(io.BytesIO(raw_bytes)):\n"
                    "                oid = hashlib.sha256(b'chunk\\x00' + chunk).digest()\n"
                    "                c_oids.append(oid)\n"
                    "                if oid not in seen:\n"
                    "                    comp = zlib.compress(chunk, 6)\n"
                    "                    if len(comp) + 8 <= len(chunk):\n"
                    "                        flags, payload = FLAG_ZLIB, comp\n"
                    "                    else:\n"
                    "                        flags, payload = FLAG_RAW, chunk\n"
                    "                    ce = ChunkEntry(oid, len(chunk), len(payload), flags, payload)\n"
                    "                    seen[oid] = ce\n"
                    "                    chunks.append(ce)\n"
                    "        entries.append(ManifestEntry(rel, mode, ts, len(raw_bytes), tuple(c_oids)))\n"
                    "    canonical_manifest = _encode_manifest(entries)\n"
                    "    manifest_oid = hashlib.sha256(b'manifest\\x00' + canonical_manifest).hexdigest()\n"
                    "    man_zlib = zlib.compress(canonical_manifest, 6)\n"
                    "    body = bytearray(GLOBAL_ENDIAN_AND_MAGIC)\n"
                    "    body.extend(struct.pack('>I', len(chunks)))\n"
                    "    for ce in chunks:\n"
                    "        body.extend(struct.pack('>32sIIB', ce.oid, ce.raw_len, ce.comp_len, ce.flags))\n"
                    "        body.extend(ce.payload)\n"
                    "    body.extend(struct.pack('>Q', len(man_zlib)))\n"
                    "    body.extend(man_zlib)\n"
                    "    pack_sha256 = hashlib.sha256(body).digest()\n"
                    "    Path(out_path).write_bytes(bytes(body) + pack_sha256)\n"
                    "    return {'manifest_oid': manifest_oid, 'chunks': len(chunks), 'files': len(entries), 'pack_sha256': pack_sha256.hex()}"
                ),
                "read_pack": (
                    "def _decode_manifest(raw_manifest: bytes) -> List[ManifestEntry]:\n"
                    "    if len(raw_manifest) < 8:\n"
                    "        raise PackIntegrityError('Truncated manifest header')\n"
                    "    (count,) = struct.unpack_from('>Q', raw_manifest, 0)\n"
                    "    pos = 8\n"
                    "    entries: List[ManifestEntry] = []\n"
                    "    for _ in range(count):\n"
                    "        if pos + 8 > len(raw_manifest):\n"
                    "            raise PackIntegrityError('Truncated manifest path length')\n"
                    "        (plen,) = struct.unpack_from('>Q', raw_manifest, pos)\n"
                    "        pos += 8\n"
                    "        if pos + plen + 28 > len(raw_manifest):\n"
                    "            raise PackIntegrityError('Truncated manifest entry')\n"
                    "        try:\n"
                    "            rel = _validate_rel_path(raw_manifest[pos : pos + plen].decode('utf-8'))\n"
                    "        except (UnicodeDecodeError, ValueError) as exc:\n"
                    "            raise PackIntegrityError(f'Invalid manifest path: {exc}') from exc\n"
                    "        pos += plen\n"
                    "        mode, mtime_ns, total_size, n_oids = struct.unpack_from('>IQQQ', raw_manifest, pos)\n"
                    "        pos += 28\n"
                    "        if pos + 32 * n_oids > len(raw_manifest):\n"
                    "            raise PackIntegrityError('Truncated manifest OIDs')\n"
                    "        oids = tuple(raw_manifest[pos + 32 * i : pos + 32 * (i + 1)] for i in range(n_oids))\n"
                    "        pos += 32 * n_oids\n"
                    "        entries.append(ManifestEntry(rel, mode, mtime_ns, total_size, oids))\n"
                    "    if pos != len(raw_manifest):\n"
                    "        raise PackIntegrityError('Trailing manifest bytes')\n"
                    "    return entries\n\n"
                    "def _parse_pack_bytes(data: bytes, decompress_chunks: bool = True) -> Tuple[List[ChunkEntry], Dict[bytes, bytes], List[ManifestEntry], bytes, bytes]:\n"
                    "    if len(data) < 52 or data[:8] != GLOBAL_ENDIAN_AND_MAGIC:\n"
                    "        raise PackIntegrityError('Invalid pack header or length')\n"
                    "    if hashlib.sha256(data[:-32]).digest() != data[-32:]:\n"
                    "        raise PackIntegrityError('Footer SHA-256 mismatch')\n"
                    "    end = len(data) - 32\n"
                    "    cursor = 8\n"
                    "    if cursor + 4 > end:\n"
                    "        raise PackIntegrityError('Truncated chunk count')\n"
                    "    (n_chunks,) = struct.unpack_from('>I', data, cursor)\n"
                    "    cursor += 4\n"
                    "    chunks: List[ChunkEntry] = []\n"
                    "    chunk_map: Dict[bytes, ChunkEntry] = {}\n"
                    "    raw_by_oid: Dict[bytes, bytes] = {}\n"
                    "    for _ in range(n_chunks):\n"
                    "        if cursor + 41 > end:\n"
                    "            raise PackIntegrityError('Truncated chunk record header')\n"
                    "        oid, raw_len, comp_len, flags = struct.unpack_from('>32sIIB', data, cursor)\n"
                    "        cursor += 41\n"
                    "        if cursor + comp_len > end:\n"
                    "            raise PackIntegrityError('Truncated chunk payload')\n"
                    "        payload = data[cursor : cursor + comp_len]\n"
                    "        cursor += comp_len\n"
                    "        if flags not in (FLAG_RAW, FLAG_ZLIB):\n"
                    "            raise PackIntegrityError(f'Unknown chunk flags: {flags}')\n"
                    "        if decompress_chunks:\n"
                    "            if flags == FLAG_ZLIB:\n"
                    "                try:\n"
                    "                    raw_chunk = zlib.decompress(payload)\n"
                    "                except zlib.error as exc:\n"
                    "                    raise PackIntegrityError(f'Corrupt zlib chunk: {exc}') from exc\n"
                    "            else:\n"
                    "                raw_chunk = payload\n"
                    "            if len(raw_chunk) != raw_len:\n"
                    "                raise PackIntegrityError('Chunk raw_len mismatch')\n"
                    "            if hashlib.sha256(b'chunk\\x00' + raw_chunk).digest() != oid:\n"
                    "                raise PackIntegrityError('Chunk OID mismatch')\n"
                    "            raw_by_oid[oid] = raw_chunk\n"
                    "        ce = ChunkEntry(oid, raw_len, comp_len, flags, payload)\n"
                    "        chunks.append(ce)\n"
                    "        chunk_map[oid] = ce\n"
                    "    if cursor + 8 > end:\n"
                    "        raise PackIntegrityError('Truncated manifest length')\n"
                    "    (man_len,) = struct.unpack_from('>Q', data, cursor)\n"
                    "    cursor += 8\n"
                    "    if cursor + man_len > end:\n"
                    "        raise PackIntegrityError('Truncated manifest payload')\n"
                    "    man_zlib = data[cursor : cursor + man_len]\n"
                    "    cursor += man_len\n"
                    "    if cursor != end:\n"
                    "        raise PackIntegrityError('Trailing bytes before footer')\n"
                    "    try:\n"
                    "        canonical_manifest = zlib.decompress(man_zlib)\n"
                    "    except zlib.error as exc:\n"
                    "        raise PackIntegrityError(f'Corrupt manifest zlib: {exc}') from exc\n"
                    "    entries = _decode_manifest(canonical_manifest)\n"
                    "    for ent in entries:\n"
                    "        total = 0\n"
                    "        for oid in ent.chunk_oids:\n"
                    "            if oid not in chunk_map:\n"
                    "                raise PackIntegrityError('Missing chunk OID referenced by manifest')\n"
                    "            total += len(raw_by_oid[oid]) if decompress_chunks else chunk_map[oid].raw_len\n"
                    "        if total != ent.total_size:\n"
                    "            raise PackIntegrityError('Manifest file total_size mismatch')\n"
                    "    return chunks, raw_by_oid, entries, canonical_manifest, data[-32:]\n\n"
                    "def read_pack(pack_path: Union[Path, str]) -> Tuple[Dict[str, bytes], Dict[str, Any]]:\n"
                    "    data = Path(pack_path).read_bytes()\n"
                    "    chunks, raw_by_oid, entries, canonical_manifest, pack_sha256 = _parse_pack_bytes(data, decompress_chunks=True)\n"
                    "    files_map = {e.rel_path: b''.join(raw_by_oid[oid] for oid in e.chunk_oids) for e in entries}\n"
                    "    meta = {\n"
                    "        'manifest_oid': hashlib.sha256(b'manifest\\x00' + canonical_manifest).hexdigest(),\n"
                    "        'chunks': len(chunks),\n"
                    "        'files': len(entries),\n"
                    "        'pack_sha256': pack_sha256.hex(),\n"
                    "    }\n"
                    "    return files_map, meta"
                ),
                "verify_pack": (
                    "def verify_pack(pack_path: Union[Path, str]) -> Dict[str, Any]:\n"
                    "    data = Path(pack_path).read_bytes()\n"
                    "    chunks, _raw_by_oid, entries, _man, _sha = _parse_pack_bytes(data, decompress_chunks=True)\n"
                    "    raw_bytes = sum(e.total_size for e in entries)\n"
                    "    stored_bytes = len(data)\n"
                    "    return {\n"
                    "        'ok': True,\n"
                    "        'chunks': len(chunks),\n"
                    "        'files': len(entries),\n"
                    "        'raw_bytes': raw_bytes,\n"
                    "        'stored_bytes': stored_bytes,\n"
                    "        'dedup_ratio': round(raw_bytes / max(1, stored_bytes), 3),\n"
                    "    }"
                ),
                "diff_packs": (
                    "def diff_packs(old_pack: Union[Path, str], new_pack: Union[Path, str]) -> Dict[str, Any]:\n"
                    "    old_chunks, _, old_entries, _, _ = _parse_pack_bytes(Path(old_pack).read_bytes(), decompress_chunks=False)\n"
                    "    new_chunks, _, new_entries, _, _ = _parse_pack_bytes(Path(new_pack).read_bytes(), decompress_chunks=False)\n"
                    "    old_map = {e.rel_path: e for e in old_entries}\n"
                    "    new_map = {e.rel_path: e for e in new_entries}\n"
                    "    added = sorted(p for p in new_map if p not in old_map)\n"
                    "    removed = sorted(p for p in old_map if p not in new_map)\n"
                    "    modified = sorted(\n"
                    "        p for p in old_map\n"
                    "        if p in new_map and (old_map[p].chunk_oids != new_map[p].chunk_oids or old_map[p].total_size != new_map[p].total_size)\n"
                    "    )\n"
                    "    old_oids = {c.oid for c in old_chunks}\n"
                    "    new_oids = {c.oid for c in new_chunks}\n"
                    "    return {\n"
                    "        'added': added,\n"
                    "        'removed': removed,\n"
                    "        'modified': modified,\n"
                    "        'reused_chunks': len(old_oids & new_oids),\n"
                    "        'new_chunks': len(new_oids - old_oids),\n"
                    "    }"
                ),
            }
            parts = [mock_snippets[sym] for sym in wanted if sym in mock_snippets]
            return "```python\n" + "\n\n".join(parts) + "\n```"
        if role == "lab_module.service":
            return (
                f"Lab verification report:\n{user_prompt[-500:]}\n"
                "SUGGESTED_CONTACTS: coder_module, output_module"
            )
        if role == "output_module.service":
            return f"FINAL_VERIFIED_ARTIFACT:\n{user_prompt}\nNEXT_RECEIVER: none\nSUGGESTED_CONTACTS: none"
        return f"[{role}] OK\nNEXT_RECEIVER: logistics_module\nSUGGESTED_CONTACTS: logistics_module"

    def complete_batch(self, items: List[Tuple[str, str, str, int]]) -> List[str]:
        self.batch_calls.append(len(items))
        return [self.complete(role, sys_p, usr_p, max_tok) for (role, sys_p, usr_p, max_tok) in items]


class QwenBackend:
    """Real LLM backend supporting HF 4-bit `AutoModelForCausalLM` (left-padded batching) or OpenAI HTTP (batch + concurrent slots)."""

    def __init__(
        self,
        model=None,
        tokenizer=None,
        api_url: Optional[str] = None,
        model_name: str = "Qwen/Qwen2.5-Coder-7B-Instruct",
        max_concurrency: int = 16,
        gpu_batch_size: int = 16,
        bridge_auth: Optional[str] = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.api_url = api_url.rstrip("/") if api_url else None
        self.model_name = model_name
        self.max_concurrency = max(1, max_concurrency)
        self.gpu_batch_size = max(1, gpu_batch_size)
        self.bridge_auth = bridge_auth
        self._batch_endpoint: Optional[str] = None

    def _http_headers(self) -> Dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0",
        }
        if self.bridge_auth:
            headers["Authorization"] = f"Bearer {self.bridge_auth}"
        return headers

    def _urlopen_with_retry(self, req: urllib.request.Request, timeout: int = 115) -> bytes:
        """Execute an HTTP request with exponential backoff on transient 5xx/tunnel/network errors.

        HTTP 524 (Cloudflare ~100s origin timeout) and client-side TimeoutError/socket.timeout are
        raised immediately without retrying the identical oversized payload so callers can trim and
        reduce `max_tokens` on the very next attempt.
        """
        import socket
        import time

        max_attempts = 4
        retry_codes = {429, 500, 502, 503, 504, 520, 522}
        for attempt in range(max_attempts):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return resp.read()
            except urllib.error.HTTPError as exc:
                if exc.code == 524 or exc.code not in retry_codes or attempt >= max_attempts - 1:
                    raise
                time.sleep(1.5 * (2 ** attempt))
            except (TimeoutError, socket.timeout):
                raise
            except (urllib.error.URLError, http.client.RemoteDisconnected, OSError) as exc:
                reason = getattr(exc, "reason", None)
                if isinstance(reason, (TimeoutError, socket.timeout)):
                    raise
                if attempt >= max_attempts - 1:
                    raise
                time.sleep(1.5 * (2 ** attempt))
        raise RuntimeError("Unreachable retry loop exit")

    def complete(self, role: str, system_prompt: str, user_prompt: str, max_new_tokens: int = 512) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if self.model is not None and self.tokenizer is not None:
            import torch

            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            prompt_text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer([prompt_text], return_tensors="pt").to(self.model.device)
            with torch.no_grad():
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            gen_ids = out[0][inputs["input_ids"].shape[1] :]
            return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        if self.api_url:
            body = json.dumps(
                {
                    "model": self.model_name,
                    "messages": messages,
                    "max_tokens": max_new_tokens,
                    "temperature": 0.0,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{self.api_url}/v1/chat/completions",
                data=body,
                headers=self._http_headers(),
            )
            data = json.loads(self._urlopen_with_retry(req, timeout=300).decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip()

        raise RuntimeError("QwenBackend requires either (model, tokenizer) or api_url.")

    def _post_http_batch(self, endpoint: str, chunk: List[Tuple[str, str, str, int]]) -> List[str]:
        reqs = [
            {
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": usr_p},
                ],
                "max_tokens": int(max_tok),
                "temperature": 0.0,
            }
            for (_, sys_p, usr_p, max_tok) in chunk
        ]
        body = json.dumps({"requests": reqs}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.api_url}{endpoint}",
            data=body,
            headers=self._http_headers(),
        )
        data = json.loads(self._urlopen_with_retry(req, timeout=300).decode("utf-8"))
        outputs = data.get("outputs")
        if isinstance(outputs, list) and len(outputs) == len(chunk):
            return [str(x).strip() for x in outputs]
        raise RuntimeError(f"Unexpected batch response shape from {endpoint}")

    def complete_batch(self, items: List[Tuple[str, str, str, int]]) -> List[str]:
        if not items:
            return []
        if len(items) == 1:
            return [self.complete(*items[0])]

        if self.model is not None and self.tokenizer is not None:
            import torch

            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            orig_padding_side = getattr(self.tokenizer, "padding_side", "right")
            self.tokenizer.padding_side = "left"
            results: List[str] = []
            try:
                for start in range(0, len(items), self.gpu_batch_size):
                    chunk = items[start : start + self.gpu_batch_size]
                    prompt_texts = [
                        self.tokenizer.apply_chat_template(
                            [
                                {"role": "system", "content": sys_p},
                                {"role": "user", "content": usr_p},
                            ],
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                        for (_, sys_p, usr_p, _) in chunk
                    ]
                    inputs = self.tokenizer(prompt_texts, padding=True, return_tensors="pt").to(self.model.device)
                    max_tok = max(m for *_, m in chunk)
                    with torch.no_grad():
                        out = self.model.generate(
                            **inputs,
                            max_new_tokens=max_tok,
                            do_sample=False,
                            pad_token_id=self.tokenizer.pad_token_id,
                        )
                    prompt_len = inputs["input_ids"].shape[1]
                    for row_i in range(len(chunk)):
                        gen_ids = out[row_i][prompt_len:]
                        results.append(self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip())
            finally:
                self.tokenizer.padding_side = orig_padding_side
            return results

        if self.api_url:
            if self._batch_endpoint is None:
                for ep in ("/v1/batch_chat_completions", "/v1/chat/completions_batch"):
                    try:
                        chunk_sz = max(1, min(self.gpu_batch_size, 8))
                        out_first = self._post_http_batch(ep, items[:chunk_sz])
                        self._batch_endpoint = ep
                        results = list(out_first)
                        for start in range(chunk_sz, len(items), chunk_sz):
                            results.extend(self._post_http_batch(ep, items[start : start + chunk_sz]))
                        return results
                    except urllib.error.HTTPError as exc:
                        if exc.code == 404:
                            continue
                        raise
                self._batch_endpoint = ""
            elif self._batch_endpoint:
                chunk_sz = max(1, min(self.gpu_batch_size, 8))
                results = []
                for start in range(0, len(items), chunk_sz):
                    results.extend(self._post_http_batch(self._batch_endpoint, items[start : start + chunk_sz]))
                return results

            if self.max_concurrency <= 1:
                return [self.complete(*it) for it in items]
            workers = min(len(items), self.max_concurrency)
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
                return list(executor.map(lambda it: self.complete(*it), items))

        raise RuntimeError("QwenBackend requires either (model, tokenizer) or api_url.")
