#!/usr/bin/env python3
"""
qwen_graph_rcg.py — Host runner for QwenGraphRCG v0 prototype.

Executes the GraphModel PlanPlan RCG + Upward/Downward Qwen Pyramid
Compression/Infusion + 3-Qwen Trinity + Leaf Coder + CHECK_0_1_words_rcg.py
reflective repair loop against local llama-server (http://127.0.0.1:8091),
with cros_ec thermal guard and trace export to work VM.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request

FRONTMATTER_BUDGET_TOK = 120
BODY_COMPRESS_BUDGET_TOK = 900
BODY_INFUSE_BUDGET_TOK = 800

LLM_BASE_URL = os.environ.get("QWEN_LLM_URL", "http://127.0.0.1:8091")
BACKEND_MODE = os.environ.get("QWEN_BACKEND", "auto").strip().lower()
OPENAI_API_KEY = os.environ.get("QWEN_API_KEY", "")
OPENAI_MODEL = os.environ.get("QWEN_MODEL", "Qwen/Qwen2.5-Coder-7B-Instruct")
THERMAL_CUTOFF_C = float(os.environ.get("QWEN_THERMAL_CUTOFF_C", "78.0"))
VM_KEY = "~/VMs/work/guest/vm_key"
VM_SSH_BASE = [
    "ssh",
    "-n",
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=5",
    "-i", VM_KEY,
    "-o", "ProxyCommand=socat - VSOCK-CONNECT:3:22",
    "dev@localhost",
]

DESLOP_ROOT = "~/DevboxMount/Programming/PRIVATE/PseudoCoup-LLM_Deslop"
RCG_ROOT = "~/DevboxMount/Programming/LOCAL/QwenGraphRCG"
LOCAL_MIRROR_DEFAULT = "~/VMs/vm_manager/mailbox/state/qwen_rcg_mirror"
LOCAL_RCG_ROOT: str | None = os.environ.get("QWEN_LOCAL_RCG_ROOT") or None
RCG_PLANNING = f"{RCG_ROOT}/Planning"
PLAN_SH = "~/DevboxMount/Programming/PRIVATE/PlanPlan/plan.sh"

# Multi-LoRA adapter registry slots (None -> base model; set adapter id/path when loaded)
ADAPTER_REGISTRY: dict[str, dict | None] = {
    "compressor": None,
    "infuser": None,
    "trinity_state": None,
    "trinity_context": None,
    "trinity_service": None,
    "leaf_coder": None,
}

# Load optional external LoRA slot overrides if present
LORA_CONFIG_PATH = os.environ.get("QWEN_LORA_REGISTRY", "")
if LORA_CONFIG_PATH and os.path.isfile(LORA_CONFIG_PATH):
    with open(LORA_CONFIG_PATH, "r", encoding="utf-8") as _f:
        ADAPTER_REGISTRY.update(json.load(_f))


def vm_exec(cmd: str, stdin_data: str | None = None, timeout: int = 60) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["HOME"] = "~"
    ssh_cmd = list(VM_SSH_BASE)
    if stdin_data is not None:
        ssh_cmd = [x for x in ssh_cmd if x != "-n"]
    ssh_cmd.append(cmd)
    return subprocess.run(
        ssh_cmd,
        input=stdin_data,
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
        check=False,
    )


def vm_read_file(path: str) -> str:
    res = vm_exec(f"cat {shlex.quote(path)}")
    if res.returncode != 0:
        raise RuntimeError(f"Failed to read VM file {path}: {res.stderr.strip()}")
    return res.stdout


def vm_write_file(path: str, content: str) -> None:
    py = (
        "import os, sys; "
        f"p={path!r}; "
        "os.makedirs(os.path.dirname(p), exist_ok=True); "
        "open(p, 'w', encoding='utf-8').write(sys.stdin.read())"
    )
    res = vm_exec(f"python3 -c {shlex.quote(py)}", stdin_data=content)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to write VM file {path}: {res.stderr.strip()}")


def resolve_backend() -> str:
    """Resolve active LLM backend ('openai' or 'llama_cpp') from flags/env/URL."""
    mode = (BACKEND_MODE or "auto").strip().lower()
    if mode in ("openai", "llama_cpp"):
        return mode
    if "/v1" in LLM_BASE_URL.rstrip("/"):
        return "openai"
    return "llama_cpp"


def init_rcg_root(force_local: bool = False, local_root: str | None = None) -> None:
    """Select local host RCG mirror if requested or if work VM SSH is unreachable."""
    global LOCAL_RCG_ROOT
    candidate = local_root or LOCAL_RCG_ROOT or LOCAL_MIRROR_DEFAULT
    if force_local or local_root:
        LOCAL_RCG_ROOT = candidate
        return
    try:
        probe = vm_exec("true", timeout=6)
        if probe.returncode == 0:
            LOCAL_RCG_ROOT = None
            return
    except Exception:
        pass
    LOCAL_RCG_ROOT = candidate
    print(f"[rcg-fs] work VM SSH unreachable; using local mirror {LOCAL_RCG_ROOT}", flush=True)


def _map_rcg_path(path: str) -> str:
    if LOCAL_RCG_ROOT and path.startswith(RCG_ROOT):
        return LOCAL_RCG_ROOT.rstrip("/") + path[len(RCG_ROOT):]
    return path


def read_rcg_file(path: str) -> str:
    if LOCAL_RCG_ROOT:
        local_p = _map_rcg_path(path)
        with open(local_p, "r", encoding="utf-8") as f:
            return f.read()
    return vm_read_file(path)


def write_rcg_file(path: str, content: str) -> None:
    if LOCAL_RCG_ROOT:
        local_p = _map_rcg_path(path)
        os.makedirs(os.path.dirname(local_p), exist_ok=True)
        with open(local_p, "w", encoding="utf-8") as f:
            f.write(content)
        return
    vm_write_file(path, content)


def exec_rcg_check(cmd: str, timeout: int = 120) -> subprocess.CompletedProcess:
    if LOCAL_RCG_ROOT:
        local_cmd = cmd.replace(RCG_ROOT, LOCAL_RCG_ROOT.rstrip("/"))
        if PLAN_SH in local_cmd and not os.path.isfile(PLAN_SH):
            return subprocess.CompletedProcess(
                args=local_cmd,
                returncode=0,
                stdout="[local-mode] plan.sh not present on host; skipped strict check.",
                stderr="",
            )
        return subprocess.run(local_cmd, shell=True, capture_output=True, text=True, timeout=timeout, check=False)
    return vm_exec(cmd, timeout=timeout)


def read_thermals() -> dict:
    """Reads cros_ec CPU temperatures and fan1 RPM via sensors (reusing local_coder_daemon pattern)."""
    out = {"cpu_4c": None, "cpu_f75303": None, "fan_rpm": None, "max_cpu_c": None}
    try:
        res = subprocess.run(
            ["sensors", "cros_ec-isa-000c"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        txt = res.stdout or ""
        m_fan = re.search(r"fan1:\s+(\d+)\s+RPM", txt)
        if m_fan:
            out["fan_rpm"] = int(m_fan.group(1))
        m_4c = re.search(r"cpu@4c:\s+\+?([0-9]+(?:\.[0-9]+)?)\s*°?C", txt)
        if m_4c:
            out["cpu_4c"] = float(m_4c.group(1))
        m_f75 = re.search(r"cpu_f75303@4d:\s+\+?([0-9]+(?:\.[0-9]+)?)\s*°?C", txt)
        if m_f75:
            out["cpu_f75303"] = float(m_f75.group(1))
        temps = [t for t in (out["cpu_4c"], out["cpu_f75303"]) if t is not None]
        if temps:
            out["max_cpu_c"] = max(temps)
    except Exception:
        pass
    return out


def wait_for_thermal_budget(cutoff_c: float = THERMAL_CUTOFF_C) -> dict:
    t0 = time.monotonic()
    while True:
        th = read_thermals()
        mx = th.get("max_cpu_c")
        if mx is None or mx <= cutoff_c:
            return th
        if time.monotonic() - t0 > 60.0:
            raise RuntimeError(f"Thermal guard tripped: max_cpu_c={mx} > {cutoff_c}C after 60s wait")
        print(f"[thermal-guard] CPU {mx:.1f}C > {cutoff_c:.1f}C; cooling 3s...", flush=True)
        time.sleep(3.0)


def http_json(path: str, payload: dict, timeout: float = 180.0, full_url: str | None = None) -> dict:
    headers = {"Content-Type": "application/json"}
    if OPENAI_API_KEY:
        headers["Authorization"] = f"Bearer {OPENAI_API_KEY}"
    url = full_url if full_url else f"{LLM_BASE_URL.rstrip('/')}{path}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def count_tokens(text: str) -> int:
    if resolve_backend() == "openai":
        return max(1, len(text) // 4)
    try:
        res = http_json("/tokenize", {"content": text}, timeout=15.0)
        return len(res.get("tokens") or [])
    except Exception:
        return max(1, len(text) // 4)


def format_chatml(system_prompt: str, user_prompt: str) -> str:
    return (
        f"<|im_start|>system\n{system_prompt.strip()}\n<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt.strip()}\n<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def call_qwen(
    role: str,
    stage: str,
    tick: int,
    system_prompt: str,
    user_prompt: str,
    n_predict: int,
    trace_records: list[dict],
    temperature: float = 0.2,
) -> dict:
    th = wait_for_thermal_budget()
    backend = resolve_backend()
    raw_prompt = format_chatml(system_prompt, user_prompt)
    prompt_sha256 = hashlib.sha256(raw_prompt.encode("utf-8")).hexdigest()
    lora_cfg = ADAPTER_REGISTRY.get(role)

    t0 = time.monotonic()
    if backend == "openai":
        base = LLM_BASE_URL.rstrip("/")
        endpoint = f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"
        payload = {
            "model": OPENAI_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt.strip()},
                {"role": "user", "content": user_prompt.strip()},
            ],
            "max_tokens": n_predict,
            "temperature": temperature,
            "top_p": 0.9,
            "stream": False,
        }
        resp = http_json("", payload, timeout=180.0, full_url=endpoint)
        wall_s = max(time.monotonic() - t0, 1e-6)
        choices = resp.get("choices") or []
        content = ((choices[0].get("message") or {}).get("content") or "").strip() if choices else ""
        usage = resp.get("usage") or {}
        prompt_n = int(usage.get("prompt_tokens") or count_tokens(raw_prompt))
        gen_n = int(usage.get("completion_tokens") or count_tokens(content))
        tok_s = float(gen_n / wall_s)
    else:
        payload = {
            "prompt": raw_prompt,
            "n_predict": n_predict,
            "temperature": temperature,
            "top_p": 0.9,
            "stop": ["<|im_end|>", "<|endoftext|>"],
            "cache_prompt": True,
            "stream": False,
        }
        if lora_cfg is not None:
            payload["lora"] = [lora_cfg] if isinstance(lora_cfg, dict) else lora_cfg
        resp = http_json("/completion", payload, timeout=180.0)
        wall_s = max(time.monotonic() - t0, 1e-6)
        content = (resp.get("content") or "").strip()
        timings = resp.get("timings") or {}
        prompt_n = int(timings.get("prompt_n") or resp.get("tokens_evaluated") or count_tokens(raw_prompt))
        gen_n = int(timings.get("predicted_n") or resp.get("tokens_predicted") or count_tokens(content))
        tok_s = float(timings.get("predicted_per_second") or (gen_n / wall_s))

    rec = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tick": tick,
        "stage": stage,
        "role": role,
        "lora_slot": lora_cfg if lora_cfg is not None else "base",
        "prompt_sha256": prompt_sha256,
        "prompt_n": prompt_n,
        "gen_n": gen_n,
        "tok_s": round(tok_s, 2),
        "wall_s": round(wall_s, 2),
        "thermal_c": th.get("max_cpu_c"),
        "fan_rpm": th.get("fan_rpm"),
        "prompt": raw_prompt,
        "completion": content,
        "check_reward": None,
    }
    trace_records.append(rec)
    print(
        f"[{stage}] role={role} prompt_n={prompt_n} gen_n={gen_n} "
        f"tok/s={rec['tok_s']} temp={rec['thermal_c']}C fan={rec['fan_rpm']}rpm",
        flush=True,
    )
    return rec


def extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip() + "\n"
    return text.strip() + "\n"


def _parse_simple_yaml_frontmatter(fm_text: str) -> dict:
    """Parse PlanPlan YAML frontmatter without external dependencies."""
    data: dict = {}
    lines = fm_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip() or line.strip().startswith("#"):
            i += 1
            continue
        m_top = re.match(r"^([A-Za-z0-9_]+):\s*(.*)$", line)
        if not m_top:
            i += 1
            continue
        key, val = m_top.group(1), m_top.group(2).strip()
        if val == "[]":
            data[key] = []
            i += 1
        elif val == "" or val is None:
            # Nested list or mapping
            sub_lines = []
            i += 1
            while i < len(lines) and (lines[i].startswith(" ") or lines[i].startswith("\t") or not lines[i].strip()):
                if lines[i].strip():
                    sub_lines.append(lines[i])
                i += 1
            if any(re.match(r"^\s*-\s+", sl) for sl in sub_lines):
                items = []
                cur: dict | None = None
                for sl in sub_lines:
                    m_item = re.match(r"^\s*-\s+([A-Za-z0-9_]+):\s*(.*)$", sl)
                    if m_item:
                        if cur is not None:
                            items.append(cur)
                        cur = {m_item.group(1): m_item.group(2).strip().strip('"').strip("'")}
                    else:
                        m_kv = re.match(r"^\s+([A-Za-z0-9_]+):\s*(.*)$", sl)
                        if m_kv and cur is not None:
                            v = m_kv.group(2).strip().strip('"').strip("'")
                            cur[m_kv.group(1)] = True if v == "true" else (False if v == "false" else v)
                if cur is not None:
                    items.append(cur)
                data[key] = items
            else:
                mapping = {}
                for sl in sub_lines:
                    m_kv = re.match(r"^\s+([A-Za-z0-9_]+):\s*(.*)$", sl)
                    if m_kv:
                        mapping[m_kv.group(1)] = m_kv.group(2).strip().strip('"').strip("'")
                data[key] = mapping
        else:
            clean_v = val.strip('"').strip("'")
            if clean_v == "null":
                data[key] = None
            elif clean_v.isdigit():
                data[key] = int(clean_v)
            else:
                data[key] = clean_v
            i += 1
    return data


def _extract_definition_summary(body_text: str) -> str:
    m = re.search(r"^##\s+definition\s*\n+(.*?)(?=^##\s+|\Z)", body_text, re.DOTALL | re.MULTILINE)
    if not m:
        return ""
    return " ".join(line.strip() for line in m.group(1).strip().splitlines() if line.strip())


def parse_planplan_doc(raw_text: str) -> tuple[dict, str, str]:
    """Split a PlanPlan .md document into (frontmatter_dict, compact_header, clean_body_text)."""
    fm_dict: dict = {}
    body = raw_text
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", raw_text, re.DOTALL)
    if m:
        fm_dict = _parse_simple_yaml_frontmatter(m.group(1))
        body = m.group(2)

    # Strip noisy status/settled_by/supersedes/duplicate ## metadata sections from clean_body_text
    clean_body = re.sub(
        r"^##\s+metadata\s*\n+.*?(?=^##\s+|\Z)",
        "",
        body,
        flags=re.DOTALL | re.MULTILINE,
    )
    clean_body = re.sub(r"\n{3,}", "\n\n", clean_body).strip()

    # Format compact graph-critical frontmatter header within FRONTMATTER_BUDGET_TOK
    sup = fm_dict.get("super_node")
    sup_str = sup.get("name") if isinstance(sup, dict) else ("root" if sup is None else str(sup))
    sub_nodes = fm_dict.get("sub_nodes") or []
    in_file_leaves = [s.get("name") for s in sub_nodes if isinstance(s, dict) and s.get("in_file") is True]
    folder_subs = [s.get("name") for s in sub_nodes if isinstance(s, dict) and not s.get("in_file")]
    defn = _extract_definition_summary(clean_body)

    header_parts = [
        f"id: {fm_dict.get('id', 'unknown')}",
        f"level: {fm_dict.get('level', '?')} | designation: {fm_dict.get('designation', 'support')} | super_node: {sup_str}",
    ]
    if folder_subs:
        header_parts.append(f"sub_nodes: {', '.join(str(x) for x in folder_subs)}")
    if in_file_leaves:
        header_parts.append(f"owned_symbols (in_file): {', '.join(str(x) for x in in_file_leaves)}")
    if defn:
        header_parts.append(f"definition: {defn[:240]}")

    compact_header = "\n".join(header_parts)
    while count_tokens(compact_header) > FRONTMATTER_BUDGET_TOK and len(compact_header) > 80:
        compact_header = compact_header[: max(80, int(len(compact_header) * 0.85))].rstrip() + "..."
    return fm_dict, compact_header, clean_body


def build_frontmatter_scaffold(
    mode: str,
    fm_dict: dict,
    compact_header: str,
    sibling_fm_list: list[tuple[str, dict]] | None = None,
) -> str:
    """Auto-generate structured fill-in skeleton from parsed PlanPlan frontmatter."""
    if mode == "compress":
        return (
            "[Auto-Header from Frontmatter — DO NOT REPEAT THIS HEADER IN YOUR OUTPUT]\n"
            f"{compact_header}\n\n"
            "[Fill-In Output Skeleton — extract ONLY facts explicitly stated in the source text; "
            "write '(not specified in this node — defer to SUPPORT contract docs)' for any section "
            "absent from the source. NEVER invent types, values, or parameter names!]\n"
            "## Constants & Types\n"
            "- ...\n\n"
            "## Function Signatures & Parameter Contracts\n"
            "- ...\n\n"
            "## Behavioral & Edge-Case Invariants\n"
            "- ..."
        )

    # Downward infusion scaffold
    target_id = fm_dict.get("id", "unknown")
    sup = fm_dict.get("super_node")
    sup_name = sup.get("name") if isinstance(sup, dict) else str(sup)
    desig = fm_dict.get("designation", "code (module)")
    owned = [
        s.get("name")
        for s in (fm_dict.get("sub_nodes") or [])
        if isinstance(s, dict) and s.get("name")
    ]
    excluded: list[str] = []
    co_node_descs: list[str] = []
    for sib_name, sib_fm in (sibling_fm_list or []):
        sib_syms = [
            s.get("name")
            for s in (sib_fm.get("sub_nodes") or [])
            if isinstance(s, dict) and s.get("name")
        ]
        excluded.extend(str(x) for x in sib_syms)
        co_node_descs.append(f"{sib_name} owns [{', '.join(str(x) for x in sib_syms)}]")

    return (
        "[Frontmatter Context]\n"
        f"node_id: {target_id}\n"
        f"super_node: {sup_name}\n"
        f"designation: {desig}\n"
        f"Owned Symbols (SPECIFY ONLY THESE): {', '.join(str(x) for x in owned)}\n"
        f"Co-Node Sibling Boundaries: {'; '.join(co_node_descs) if co_node_descs else 'none'}\n"
        f"Excluded Sibling Co-Node Symbols (DO NOT SPECIFY HERE): [{', '.join(excluded)}]\n\n"
        "[Slot Fill-In Template — output ONLY these 3 numbered sections]\n"
        "1. Owned Constants & State\n"
        "- ...\n\n"
        "2. Owned Function Signatures\n"
        "- ...\n\n"
        "3. Exact Behavioral Rules & Edge Cases\n"
        "- ..."
    )


def run_chunker_pipeline() -> int:
    traces: list[dict] = []

    # 1. Read PlanPlan specs from node_0_3_chunker_rcg (pure masked contracts, zero function bodies)
    n03_dir = f"{RCG_PLANNING}/node_0_3_chunker_rcg"
    doc_specs = [
        ("CORE_0_3_chunker_rcg.md", f"{n03_dir}/CORE_0_3_chunker_rcg.md"),
        ("CORE_0_3_0_fixed_and_dispatch.md", f"{n03_dir}/node_0_3_0_fixed_and_dispatch/CORE_0_3_0_fixed_and_dispatch.md"),
        ("CORE_0_3_1_gear_cdc.md", f"{n03_dir}/node_0_3_1_gear_cdc/CORE_0_3_1_gear_cdc.md"),
        ("SUPPORT_chunker_contract.md", f"{n03_dir}/SUPPORT_chunker_contract.md"),
    ]
    parsed_docs = []
    for name, path in doc_specs:
        raw = read_rcg_file(path)
        fm, hdr, body = parse_planplan_doc(raw)
        raw_tok = count_tokens(raw)
        hdr_tok = count_tokens(hdr)
        body_tok = count_tokens(body)
        parsed_docs.append((name, raw_tok, hdr_tok, body_tok, fm, hdr, body))

    # 2. Upward Pyramid Pass with Split-Budget Envelope + Frontmatter-Driven Role Dispatch
    comp_sys = (
        "You are the QwenGraphRCG Upward Compressor. The frontmatter header is already extracted by Python; "
        "DO NOT repeat YAML frontmatter or metadata. Extract ONLY constants, values, function signatures, "
        "parameter names, formulas, and rules explicitly present in the source document. "
        "NEVER invent or alter types, constant values, or parameter lists."
    )
    l1_rows = []
    for name, raw_tok, hdr_tok, body_tok, fm, hdr, body in parsed_docs:
        is_topology_core = name.startswith("CORE_") and body_tok <= 350
        if is_topology_core:
            comp_txt = "[Topology Node — Deterministic Frontmatter] (body_gen_tok=0)"
            rec = {
                "stage": f"upward_L0_to_L1:{name}",
                "role": "compressor_deterministic",
                "prompt_n": 0,
                "gen_n": 0,
                "tok_s": 0.0,
                "thermal_c": 0,
                "frontmatter_header_tok": hdr_tok,
                "body_gen_tok": 0,
                "budget_cap_tok": BODY_COMPRESS_BUDGET_TOK,
                "completion": comp_txt,
            }
            ratio = round(raw_tok / max(hdr_tok, 1), 2)
            l1_rows.append((name, raw_tok, hdr_tok, 0, ratio, hdr, comp_txt, rec))
            continue

        scaffold = build_frontmatter_scaffold("compress", fm, hdr)
        rec = call_qwen(
            role="compressor",
            stage=f"upward_L0_to_L1:{name}",
            tick=0,
            system_prompt=comp_sys,
            user_prompt=f"{scaffold}\n\n[Source Clean Body — `{name}`]\n{body}",
            n_predict=BODY_COMPRESS_BUDGET_TOK,
            trace_records=traces,
        )
        rec["frontmatter_header_tok"] = hdr_tok
        rec["body_gen_tok"] = rec["gen_n"]
        rec["budget_cap_tok"] = BODY_COMPRESS_BUDGET_TOK
        ratio = round(raw_tok / max(hdr_tok + rec["gen_n"], 1), 2)
        l1_rows.append((name, raw_tok, hdr_tok, rec["gen_n"], ratio, hdr, rec["completion"], rec))

    l1_combined = "\n\n".join(
        (
            f"### {n}\n[Topology Node Header]\n{hdr}"
            if rec.get("role") == "compressor_deterministic"
            else f"### {n}\n[Frontmatter]\n{hdr}\n[Compressed Body]\n{comp}"
        )
        for n, _, _, _, _, hdr, comp, rec in l1_rows
    )
    l1_fm_tok = sum(r[2] for r in l1_rows)
    l1_body_tok = sum(r[3] for r in l1_rows)

    core03_fm, core03_hdr, _ = parsed_docs[0][4], parsed_docs[0][5], parsed_docs[0][6]
    l2_scaffold = build_frontmatter_scaffold("compress", core03_fm, core03_hdr)
    l2_rec = call_qwen(
        role="compressor",
        stage="upward_L1_to_L2:top_levels",
        tick=0,
        system_prompt=comp_sys,
        user_prompt=(
            f"{l2_scaffold}\n\n"
            "Synthesize all Level-1 rows into ONE global `top_levels(pyramid)` technical specification "
            "governing `chunker.py` across both sub-nodes (`0_3_0_fixed_and_dispatch` and `0_3_1_gear_cdc`). "
            "Use ONLY exact signatures, constant values, parameter names, and formulas from the specification rows; "
            "NEVER guess or alter parameter lists.\n\n"
            f"{l1_combined}"
        ),
        n_predict=BODY_COMPRESS_BUDGET_TOK,
        trace_records=traces,
    )
    l2_hdr_tok = count_tokens(core03_hdr)
    l2_rec["frontmatter_header_tok"] = l2_hdr_tok
    l2_rec["body_gen_tok"] = l2_rec["gen_n"]
    l2_rec["budget_cap_tok"] = BODY_COMPRESS_BUDGET_TOK
    top_levels_summary = l2_rec["completion"]

    total_l0_tok = sum(r[1] for r in l1_rows)
    l2_tok = l2_rec["gen_n"]
    upward_md_lines = [
        "---",
        "id: qwen_graph_rcg.pyramid_memory.support.upward_pyramid",
        "---",
        "",
        "# SUPPORT — upward_pyramid",
        "",
        "Live upward local->global compression produced by untuned Qwen2.5-Coder-7B-Instruct (`compressor` role) with Split-Budget Envelopes + Frontmatter Scaffold (`task=chunker`).",
        "",
        "## Split-Budget Token Accounting",
        "",
        f"- **Frontmatter budget (`FRONTMATTER_BUDGET_TOK`):** `{FRONTMATTER_BUDGET_TOK}` (0 LLM tokens generated)",
        f"- **Body compression budget (`BODY_COMPRESS_BUDGET_TOK`):** `{BODY_COMPRESS_BUDGET_TOK}`",
        f"- **Level 0 raw tokens:** `{total_l0_tok}`",
        f"- **Level 1 frontmatter header tokens:** `{l1_fm_tok}` | **body generated tokens:** `{l1_body_tok}` (total `{l1_fm_tok + l1_body_tok}`, ratio `{round(total_l0_tok / max(l1_fm_tok + l1_body_tok, 1), 2)}x`)",
        f"- **Level 2 `top_levels` frontmatter header tokens:** `{l2_hdr_tok}` | **body generated tokens:** `{l2_tok}` / `{BODY_COMPRESS_BUDGET_TOK}` cap (overall ratio `{round(total_l0_tok / max(l2_hdr_tok + l2_tok, 1), 2)}x`)",
        "",
        "## Level 0 -> Level 1 Rows",
        "",
    ]
    for name, raw_t, hdr_t, gen_t, ratio, hdr, comp_txt, rec in l1_rows:
        upward_md_lines.extend([
            f"### {name} (`raw={raw_t}` -> `fm={hdr_t}` + `body={gen_t}/{BODY_COMPRESS_BUDGET_TOK}` tok, `{ratio}x`, `{rec['tok_s']} tok/s`, `{rec['thermal_c']}C`)",
            "",
            "```text",
            hdr,
            "```",
            "",
            comp_txt,
            "",
        ])
    upward_md_lines.extend([
        f"## Level 1 -> Level 2 `top_levels(pyramid)` (`fm={l2_hdr_tok}` + `body={l2_tok}/{BODY_COMPRESS_BUDGET_TOK}` tok, `{l2_rec['tok_s']} tok/s`, `{l2_rec['thermal_c']}C`)",
        "",
        top_levels_summary,
        "",
    ])
    write_rcg_file(
        f"{RCG_PLANNING}/node_0_0_pyramid_memory/SUPPORT_upward_pyramid.md",
        "\n".join(upward_md_lines),
    )

    # 3. Downward Pyramid Pass (Infuser Qwen with Co-Node Exclusion Scaffold, BODY_INFUSE_BUDGET_TOK=800)
    inf_sys = (
        "You are the QwenGraphRCG Downward Infuser. Follow the Frontmatter Slot Fill-In Template strictly: "
        "specify ONLY the symbols owned by the target sub-node, and NEVER specify or repeat symbols listed under "
        "Excluded Sibling Co-Node Symbols. Extract ONLY constants, values, function signatures, parameter names, "
        "formulas, and rules explicitly present in the source document. NEVER invent or alter types, constant values, or parameter lists."
    )
    subnode_specs = [
        (
            "0_3_0_fixed_and_dispatch",
            f"{n03_dir}/node_0_3_0_fixed_and_dispatch/CORE_0_3_0_fixed_and_dispatch.md",
            f"{n03_dir}/node_0_3_0_fixed_and_dispatch/SUPPORT_infused_brief.md",
            "qwen_graph_rcg.chunker_rcg.fixed_and_dispatch.support.infused_brief",
        ),
        (
            "0_3_1_gear_cdc",
            f"{n03_dir}/node_0_3_1_gear_cdc/CORE_0_3_1_gear_cdc.md",
            f"{n03_dir}/node_0_3_1_gear_cdc/SUPPORT_infused_brief.md",
            "qwen_graph_rcg.chunker_rcg.gear_cdc.support.infused_brief",
        ),
    ]
    subnode_parsed = {}
    for node_label, core_path, target_path, sup_id in subnode_specs:
        raw = read_rcg_file(core_path)
        fm, hdr, body = parse_planplan_doc(raw)
        subnode_parsed[node_label] = (core_path, target_path, sup_id, fm, hdr, body)

    infused_briefs: dict[str, tuple[str, dict]] = {}
    downward_lines = [
        "---",
        "id: qwen_graph_rcg.pyramid_memory.support.downward_infusion",
        "---",
        "",
        "# SUPPORT — downward_infusion",
        "",
        "Live downward global->local infusion produced by untuned Qwen2.5-Coder-7B-Instruct (`infuser` role) with Split-Budget Envelopes + Co-Node Exclusion Scaffold (`task=chunker`).",
        "",
    ]
    for node_label, _, _, _ in subnode_specs:
        _, target_path, sup_id, fm, hdr, body = subnode_parsed[node_label]
        siblings = [
            (sib_lbl, subnode_parsed[sib_lbl][3])
            for sib_lbl in subnode_parsed
            if sib_lbl != node_label
        ]
        inf_scaffold = build_frontmatter_scaffold("infuse", fm, hdr, sibling_fm_list=siblings)
        fm_tok = count_tokens(hdr)
        rec = call_qwen(
            role="infuser",
            stage=f"downward_infuse:{node_label}",
            tick=0,
            system_prompt=inf_sys,
            user_prompt=(
                f"{inf_scaffold}\n\n"
                f"Global `top_levels(pyramid)`:\n{top_levels_summary}\n\n"
                f"Level-1 Compressed Rows:\n{l1_combined}\n\n"
                f"Target Sub-Node Body (`{node_label}`):\n{body}"
            ),
            n_predict=BODY_INFUSE_BUDGET_TOK,
            trace_records=traces,
        )
        rec["frontmatter_header_tok"] = fm_tok
        rec["body_gen_tok"] = rec["gen_n"]
        rec["budget_cap_tok"] = BODY_INFUSE_BUDGET_TOK
        infused_briefs[node_label] = (rec["completion"], rec)
        write_rcg_file(
            target_path,
            f"---\nid: {sup_id}\n---\n\n# SUPPORT — infused_brief\n\n{rec['completion']}\n",
        )
        downward_lines.extend([
            f"## {node_label} (`fm={fm_tok}` + `body={rec['gen_n']}/{BODY_INFUSE_BUDGET_TOK}` tok, `prompt_n={rec['prompt_n']}`, `{rec['tok_s']} tok/s`, `{rec['thermal_c']}C`)",
            "",
            rec["completion"],
            "",
        ])
    write_rcg_file(
        f"{RCG_PLANNING}/node_0_0_pyramid_memory/SUPPORT_downward_infusion.md",
        "\n".join(downward_lines),
    )

    # 4 & 5. Three-Qwen Trinity Cycle + Leaf Coder + Reflective Repair Loop (up to 3 ticks)
    trinity_log_lines = [
        "---",
        "id: qwen_graph_rcg.chunker_rcg.support.trinity_trace",
        "---",
        "",
        "# SUPPORT — trinity_trace",
        "",
        "Three-Qwen Trinity (`state` -> `context` -> `service`) + Leaf Coder + `CHECK_0_3_chunker_rcg.py` trace (untuned `Qwen2.5-Coder-7B-Instruct`).",
        "",
    ]

    brief_0 = infused_briefs["0_3_0_fixed_and_dispatch"][0]
    brief_1 = infused_briefs["0_3_1_gear_cdc"][0]
    feedback = ""
    passed = False
    check_stdout = ""
    check_stderr = ""
    winning_tick = None

    for tick in (1, 2, 3):
        tick_prefix = f"Tick {tick}"
        repair_note = f"\n\nPrevious tick CHECK traceback:\n{feedback}" if feedback else ""

        s_rec = call_qwen(
            role="trinity_state",
            stage=f"trinity_state_tick{tick}",
            tick=tick,
            system_prompt=(
                "You are Trinity State Qwen. Output compact JSON specifying all module-level constants, "
                "bitmasks, seeds, buffer/rolling-hash state variables, and return dict keys/schemas required by the sub-node briefs."
            ),
            user_prompt=f"Infused sub-node briefs:\n[0_3_0_fixed_and_dispatch]\n{brief_0}\n\n[0_3_1_gear_cdc]\n{brief_1}{repair_note}",
            n_predict=450,
            trace_records=traces,
        )
        c_rec = call_qwen(
            role="trinity_context",
            stage=f"trinity_context_tick{tick}",
            tick=tick,
            system_prompt=(
                "You are Trinity Context Qwen. Output compact JSON specifying Python stdlib-only imports, "
                "module boundary invariants, streaming binary file handle contracts, determinism constraints, and error handling."
            ),
            user_prompt=(
                f"Infused sub-node briefs:\n[0_3_0_fixed_and_dispatch]\n{brief_0}\n\n[0_3_1_gear_cdc]\n{brief_1}\n\n"
                f"State stack:\n{s_rec['completion']}{repair_note}"
            ),
            n_predict=400,
            trace_records=traces,
        )
        v_rec = call_qwen(
            role="trinity_service",
            stage=f"trinity_service_tick{tick}",
            tick=tick,
            system_prompt=(
                "You are Trinity Service Qwen. Output compact JSON specifying exact function signatures, "
                "rolling hash formulas, mask calculation, min_size skip / max_size cut / EOF tail rules, dispatch logic, and benchmark timing."
            ),
            user_prompt=(
                f"Infused sub-node briefs:\n[0_3_0_fixed_and_dispatch]\n{brief_0}\n\n[0_3_1_gear_cdc]\n{brief_1}\n\n"
                f"State stack:\n{s_rec['completion']}\n\nContext stack:\n{c_rec['completion']}{repair_note}"
            ),
            n_predict=550,
            trace_records=traces,
        )

        coder_rec = call_qwen(
            role="leaf_coder",
            stage=f"leaf_coder_tick{tick}",
            tick=tick,
            system_prompt=(
                "You are Leaf Coder Qwen. Synthesize the complete, clean, stdlib-only Python module `chunker.py` "
                "implementing both infused sub-node contracts and the Trinity stacks inside ```python ... ``` fences. "
                "Output pure code only."
            ),
            user_prompt=(
                "Synthesize the complete stdlib-only `chunker.py` module implementing the infused sub-node contracts "
                "and Trinity stacks inside ```python ... ``` fences. Ensure all module constants (`MASK64`, `GEAR_SEED`, "
                "`READ_BLOCK`, `FIXED`, `CONTENT_DEFINED`, `GEAR`) and all 7 functions (`gear_table`, `mask_for_average`, "
                "`iter_fixed`, `iter_content_defined`, `iter_pieces`, `piece_name`, `benchmark`) are defined cleanly.\n\n"
                f"Infused sub-node briefs:\n[0_3_0_fixed_and_dispatch]\n{brief_0}\n\n[0_3_1_gear_cdc]\n{brief_1}\n\n"
                f"Trinity State:\n{s_rec['completion']}\n\n"
                f"Trinity Context:\n{c_rec['completion']}\n\n"
                f"Trinity Service:\n{v_rec['completion']}{repair_note}"
            ),
            n_predict=1400,
            trace_records=traces,
            temperature=0.1,
        )

        code_text = extract_python_code(coder_rec["completion"])
        write_rcg_file(f"{RCG_ROOT}/Projects/chunker_engine/__init__.py", "")
        write_rcg_file(f"{RCG_ROOT}/Projects/chunker_engine/chunker.py", code_text)

        chk = exec_rcg_check(f"python3 {n03_dir}/CHECK_0_3_chunker_rcg.py", timeout=120)
        check_stdout = chk.stdout.strip()
        check_stderr = chk.stderr.strip()
        passed = chk.returncode == 0
        reward = 1.0 if passed else 0.0
        for r in traces:
            if r["tick"] == tick:
                r["check_reward"] = reward

        trinity_log_lines.extend([
            f"## {tick_prefix} (CHECK reward=`{reward}`)",
            "",
            f"### State Core (`{s_rec['gen_n']}/450 tok`, `{s_rec['tok_s']} tok/s`, `{s_rec['thermal_c']}C`)",
            "```json",
            s_rec["completion"],
            "```",
            "",
            f"### Context Core (`{c_rec['gen_n']}/400 tok`, `{c_rec['tok_s']} tok/s`, `{c_rec['thermal_c']}C`)",
            "```json",
            c_rec["completion"],
            "```",
            "",
            f"### Service Core (`{v_rec['gen_n']}/550 tok`, `{v_rec['tok_s']} tok/s`, `{v_rec['thermal_c']}C`)",
            "```json",
            v_rec["completion"],
            "```",
            "",
            f"### Leaf Coder (`{coder_rec['gen_n']}/1400 tok`, `{coder_rec['tok_s']} tok/s`, `{coder_rec['thermal_c']}C`)",
            "",
            f"### CHECK_0_3_chunker_rcg.py (`rc={chk.returncode}`)",
            "```text",
            (check_stdout + ("\n" + check_stderr if check_stderr else "")).strip(),
            "```",
            "",
        ])

        if passed:
            winning_tick = tick
            break
        feedback = f"stdout:\n{check_stdout}\nstderr:\n{check_stderr}"

    final_reward = 1.0 if passed else 0.0
    for r in traces:
        if r["check_reward"] is None:
            r["check_reward"] = final_reward

    write_rcg_file(f"{n03_dir}/SUPPORT_trinity_trace.md", "\n".join(trinity_log_lines))
    jsonl_body = "\n".join(json.dumps(r, ensure_ascii=False) for r in traces) + "\n"
    write_rcg_file(f"{RCG_ROOT}/traces/trace_bundle_chunker.jsonl", jsonl_body)

    plan_res = exec_rcg_check(f"bash {PLAN_SH} dash {RCG_PLANNING} && bash {PLAN_SH} check {RCG_PLANNING} --strict")
    print("=== CHECK_0_3_chunker_rcg.py ===", flush=True)
    print(check_stdout, flush=True)
    if check_stderr:
        print(check_stderr, flush=True)
    print("=== plan.sh check --strict ===", flush=True)
    print(plan_res.stdout.strip(), flush=True)
    if plan_res.stderr.strip():
        print(plan_res.stderr.strip(), flush=True)
    print(
        f"=== TASK=chunker | TRACE COUNT: {len(traces)} | PASSED: {passed} | WINNING_TICK: {winning_tick} ===",
        flush=True,
    )
    return 0 if (passed and plan_res.returncode == 0) else 1


def run_pipeline() -> int:
    traces: list[dict] = []

    # 1. Raw data read (#185) from PseudoCoup-LLM_Deslop (strictly read-only)
    p_lang_parts = f"{DESLOP_ROOT}/Planning/node_0_1_extract_lang_parts/node_0_1_1_parts/SUPPORT_lang_parts.md"
    p_words_core = f"{DESLOP_ROOT}/Planning/node_0_1_extract_lang_parts/node_0_1_1_parts/node_0_1_1_0_words/CORE_0_1_1_0_words.md"
    p_brainstorm = f"{DESLOP_ROOT}/Planning/node_0_1_extract_lang_parts/node_0_1_1_parts/node_0_1_1_0_words/SUPPORT_brainstorming.md"

    raw_docs = [
        ("SUPPORT_lang_parts.md", vm_read_file(p_lang_parts)),
        ("CORE_0_1_1_0_words.md", vm_read_file(p_words_core)),
        ("SUPPORT_brainstorming.md", vm_read_file(p_brainstorm)),
    ]

    # 2. Upward Pyramid Pass (Compressor Qwen, n_predict=260)
    l0_raw_tokens = {}
    l1_rows = []
    comp_sys = (
        "You are the QwenGraphRCG Upward Compressor. Strip YAML frontmatter and metadata boilerplate, "
        "and compress documents into dense technical rows preserving every exact class/function signature, "
        "constructor parameter name, module path pattern, data structure shape, and architectural constraint."
    )
    for name, doc_text in raw_docs:
        raw_tok = count_tokens(doc_text)
        l0_raw_tokens[name] = raw_tok
        rec = call_qwen(
            role="compressor",
            stage=f"upward_L0_to_L1:{name}",
            tick=0,
            system_prompt=comp_sys,
            user_prompt=(
                f"Strip YAML frontmatter and metadata boilerplate from `{name}`, then compress it into "
                "dense technical rows preserving every exact class/function signature, constructor parameter name, "
                f"module path pattern, data structure shape, and architectural constraint.\n\n{doc_text}"
            ),
            n_predict=260,
            trace_records=traces,
        )
        ratio = round(raw_tok / max(rec["gen_n"], 1), 2)
        l1_rows.append((name, raw_tok, rec["gen_n"], ratio, rec["completion"], rec))

    l1_combined = "\n\n".join(f"### {n}\n{c}" for n, _, _, _, c, _ in l1_rows)
    l2_rec = call_qwen(
        role="compressor",
        stage="upward_L1_to_L2:top_levels",
        tick=0,
        system_prompt=comp_sys,
        user_prompt=(
            "Synthesize these Level-1 compressed rows into ONE global `top_levels(pyramid)` technical "
            "summary governing all sub-nodes. Preserve every exact class/function signature, constructor "
            "parameter name, module path pattern, data structure shape, and architectural constraint.\n\n"
            f"{l1_combined}"
        ),
        n_predict=260,
        trace_records=traces,
    )
    top_levels_summary = l2_rec["completion"]

    total_l0_tok = sum(l0_raw_tokens.values())
    total_l1_tok = sum(r[2] for r in l1_rows)
    l2_tok = l2_rec["gen_n"]
    upward_md_lines = [
        "---",
        "id: qwen_graph_rcg.pyramid_memory.support.upward_pyramid",
        "---",
        "",
        "# SUPPORT — upward_pyramid",
        "",
        "Live upward local->global compression produced by Qwen2.5-Coder-7B-Instruct (`compressor` role).",
        "",
        "## Compression Summary",
        "",
        f"- **Level 0 raw tokens:** {total_l0_tok}",
        f"- **Level 1 compressed tokens:** {total_l1_tok} (ratio `{round(total_l0_tok / max(total_l1_tok, 1), 2)}x`)",
        f"- **Level 2 `top_levels` tokens:** {l2_tok} (overall ratio `{round(total_l0_tok / max(l2_tok, 1), 2)}x`)",
        "",
        "## Level 0 -> Level 1 Rows",
        "",
    ]
    for name, raw_t, gen_t, ratio, comp_txt, rec in l1_rows:
        upward_md_lines.extend([
            f"### {name} (`{raw_t}` -> `{gen_t}` tok, `{ratio}x`, `{rec['tok_s']} tok/s`, `{rec['thermal_c']}C`)",
            "",
            comp_txt,
            "",
        ])
    upward_md_lines.extend([
        f"## Level 1 -> Level 2 `top_levels(pyramid)` (`{total_l1_tok}` -> `{l2_tok}` tok, `{l2_rec['tok_s']} tok/s`, `{l2_rec['thermal_c']}C`)",
        "",
        top_levels_summary,
        "",
    ])
    vm_write_file(
        f"{RCG_ROOT}/Planning/node_0_0_pyramid_memory/SUPPORT_upward_pyramid.md",
        "\n".join(upward_md_lines),
    )

    # 3. Downward Pyramid Pass (Infuser Qwen, n_predict=260)
    inf_sys = (
        "You are the QwenGraphRCG Downward Infuser. Given the global `top_levels(pyramid)` summary, "
        "Level-1 compressed rows, and the target sub-node's CORE responsibility document, output a concise "
        "implementation contract strictly for the symbols owned by that sub-node (omitting symbols owned by co-nodes). "
        "Preserve exact class/function names, constructor parameters, module import paths, and constraints."
    )
    subnode_specs = [
        (
            "0_1_0_shapes_and_loader",
            f"{RCG_ROOT}/Planning/node_0_1_words_rcg/node_0_1_0_shapes_and_loader/CORE_0_1_0_shapes_and_loader.md",
            f"{RCG_ROOT}/Planning/node_0_1_words_rcg/node_0_1_0_shapes_and_loader/SUPPORT_infused_brief.md",
            "qwen_graph_rcg.words_rcg.shapes_and_loader.support.infused_brief",
        ),
        (
            "0_1_1_table_and_identifier",
            f"{RCG_ROOT}/Planning/node_0_1_words_rcg/node_0_1_1_table_and_identifier/CORE_0_1_1_table_and_identifier.md",
            f"{RCG_ROOT}/Planning/node_0_1_words_rcg/node_0_1_1_table_and_identifier/SUPPORT_infused_brief.md",
            "qwen_graph_rcg.words_rcg.table_and_identifier.support.infused_brief",
        ),
    ]
    infused_briefs: dict[str, tuple[str, dict]] = {}
    downward_lines = [
        "---",
        "id: qwen_graph_rcg.pyramid_memory.support.downward_infusion",
        "---",
        "",
        "# SUPPORT — downward_infusion",
        "",
        "Live downward global->local infusion produced by Qwen2.5-Coder-7B-Instruct (`infuser` role).",
        "",
    ]
    for node_label, core_path, target_path, sup_id in subnode_specs:
        core_responsibility = vm_read_file(core_path)
        rec = call_qwen(
            role="infuser",
            stage=f"downward_infuse:{node_label}",
            tick=0,
            system_prompt=inf_sys,
            user_prompt=(
                f"Global `top_levels(pyramid)`:\n{top_levels_summary}\n\n"
                f"Level-1 Compressed Rows:\n{l1_combined}\n\n"
                f"Target Sub-Node Responsibility (`{node_label}`):\n{core_responsibility}"
            ),
            n_predict=260,
            trace_records=traces,
        )
        infused_briefs[node_label] = (rec["completion"], rec)
        vm_write_file(
            target_path,
            f"---\nid: {sup_id}\n---\n\n# SUPPORT — infused_brief\n\n{rec['completion']}\n",
        )
        downward_lines.extend([
            f"## {node_label} (`{rec['prompt_n']}` -> `{rec['gen_n']}` tok, `{rec['tok_s']} tok/s`, `{rec['thermal_c']}C`)",
            "",
            rec["completion"],
            "",
        ])
    vm_write_file(
        f"{RCG_ROOT}/Planning/node_0_0_pyramid_memory/SUPPORT_downward_infusion.md",
        "\n".join(downward_lines),
    )

    # 4 & 5. Three-Qwen Trinity Cycle + Leaf Coder + Reflective Repair Loop (up to 3 ticks)
    trinity_log_lines = [
        "---",
        "id: qwen_graph_rcg.words_rcg.support.trinity_trace",
        "---",
        "",
        "# SUPPORT — trinity_trace",
        "",
        "Three-Qwen Trinity (`state` -> `context` -> `service`) + Leaf Coder + `CHECK_0_1_words_rcg.py` trace.",
        "",
    ]

    brief_0 = infused_briefs["0_1_0_shapes_and_loader"][0]
    brief_1 = infused_briefs["0_1_1_table_and_identifier"][0]
    feedback = ""
    passed = False
    check_stdout = ""
    check_stderr = ""

    for tick in (1, 2, 3):
        tick_prefix = f"Tick {tick}"
        repair_note = f"\n\nPrevious tick CHECK traceback:\n{feedback}" if feedback else ""

        s_rec = call_qwen(
            role="trinity_state",
            stage=f"trinity_state_tick{tick}",
            tick=tick,
            system_prompt=(
                "You are Trinity State Qwen. Output compact JSON specifying the exact data-shape classes, "
                "constructor parameters, field attributes, and lookup/collection state required by the sub-node briefs."
            ),
            user_prompt=f"Infused sub-node briefs:\n[0_1_0]\n{brief_0}\n\n[0_1_1]\n{brief_1}{repair_note}",
            n_predict=200,
            trace_records=traces,
        )
        c_rec = call_qwen(
            role="trinity_context",
            stage=f"trinity_context_tick{tick}",
            tick=tick,
            system_prompt=(
                "You are Trinity Context Qwen. Output compact JSON specifying module boundaries, "
                "dynamic import patterns, architectural invariants, and forbidden hardcoded assumptions."
            ),
            user_prompt=(
                f"Infused sub-node briefs:\n[0_1_0]\n{brief_0}\n\n[0_1_1]\n{brief_1}\n\n"
                f"State stack:\n{s_rec['completion']}{repair_note}"
            ),
            n_predict=200,
            trace_records=traces,
        )
        v_rec = call_qwen(
            role="trinity_service",
            stage=f"trinity_service_tick{tick}",
            tick=tick,
            system_prompt=(
                "You are Trinity Service Qwen. Output compact JSON specifying function signatures, "
                "execution flow, record/attribute handling, filtering, ordering, and return contracts."
            ),
            user_prompt=(
                f"Infused sub-node briefs:\n[0_1_0]\n{brief_0}\n\n[0_1_1]\n{brief_1}\n\n"
                f"State stack:\n{s_rec['completion']}\n\nContext stack:\n{c_rec['completion']}{repair_note}"
            ),
            n_predict=200,
            trace_records=traces,
        )

        coder_rec = call_qwen(
            role="leaf_coder",
            stage=f"leaf_coder_tick{tick}",
            tick=tick,
            system_prompt=(
                "You are Leaf Coder Qwen. Synthesize the complete Python module implementing the infused "
                "sub-node contracts and Trinity stacks inside ```python ... ``` fences. Output pure code only."
            ),
            user_prompt=(
                "Synthesize the complete Python module implementing the infused sub-node contracts "
                "and Trinity stacks inside ```python ... ``` fences. Output pure code only.\n\n"
                f"Infused sub-node briefs:\n[0_1_0]\n{brief_0}\n\n[0_1_1]\n{brief_1}\n\n"
                f"Trinity State:\n{s_rec['completion']}\n\n"
                f"Trinity Context:\n{c_rec['completion']}\n\n"
                f"Trinity Service:\n{v_rec['completion']}{repair_note}"
            ),
            n_predict=650,
            trace_records=traces,
            temperature=0.1,
        )

        code_text = extract_python_code(coder_rec["completion"])
        vm_write_file(f"{RCG_ROOT}/Projects/words_engine/parts/__init__.py", "")
        vm_write_file(f"{RCG_ROOT}/Projects/words_engine/parts/words.py", code_text)

        chk = vm_exec(f"python3 {RCG_ROOT}/Planning/node_0_1_words_rcg/CHECK_0_1_words_rcg.py")
        check_stdout = chk.stdout.strip()
        check_stderr = chk.stderr.strip()
        passed = chk.returncode == 0
        reward = 1.0 if passed else 0.0
        for r in traces:
            if r["tick"] == tick:
                r["check_reward"] = reward

        trinity_log_lines.extend([
            f"## {tick_prefix} (CHECK reward=`{reward}`)",
            "",
            f"### State Core (`{s_rec['tok_s']} tok/s`, `{s_rec['thermal_c']}C`)",
            "```json",
            s_rec["completion"],
            "```",
            "",
            f"### Context Core (`{c_rec['tok_s']} tok/s`, `{c_rec['thermal_c']}C`)",
            "```json",
            c_rec["completion"],
            "```",
            "",
            f"### Service Core (`{v_rec['tok_s']} tok/s`, `{v_rec['thermal_c']}C`)",
            "```json",
            v_rec["completion"],
            "```",
            "",
            f"### CHECK_0_1_words_rcg.py (`rc={chk.returncode}`)",
            "```text",
            (check_stdout + ("\n" + check_stderr if check_stderr else "")).strip(),
            "```",
            "",
        ])

        if passed:
            break
        feedback = f"stdout:\n{check_stdout}\nstderr:\n{check_stderr}"

    # Assign final check reward to tick 0 pyramid traces as trajectory outcome
    final_reward = 1.0 if passed else 0.0
    for r in traces:
        if r["check_reward"] is None:
            r["check_reward"] = final_reward

    vm_write_file(
        f"{RCG_ROOT}/Planning/node_0_1_words_rcg/SUPPORT_trinity_trace.md",
        "\n".join(trinity_log_lines),
    )

    # 6. Export traces/trace_bundle.jsonl
    jsonl_body = "\n".join(json.dumps(r, ensure_ascii=False) for r in traces) + "\n"
    vm_write_file(f"{RCG_ROOT}/traces/trace_bundle.jsonl", jsonl_body)

    # 7. Strict PlanPlan check after all SUPPORT_*.md artifacts are written
    plan_res = vm_exec(f"bash {PLAN_SH} dash {RCG_PLANNING} && bash {PLAN_SH} check {RCG_PLANNING} --strict")
    print("=== CHECK_0_1_words_rcg.py ===", flush=True)
    print(check_stdout, flush=True)
    if check_stderr:
        print(check_stderr, flush=True)
    print("=== plan.sh check --strict ===", flush=True)
    print(plan_res.stdout.strip(), flush=True)
    if plan_res.stderr.strip():
        print(plan_res.stderr.strip(), flush=True)
    print(f"=== TRACE COUNT: {len(traces)} | PASSED: {passed} ===", flush=True)
    return 0 if (passed and plan_res.returncode == 0) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="QwenGraphRCG host runner")
    parser.add_argument(
        "--task",
        choices=["chunker", "words"],
        default="chunker",
        help="RCG validation task to execute (default: chunker)",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "llama_cpp", "openai"],
        default=BACKEND_MODE if BACKEND_MODE in ("auto", "llama_cpp", "openai") else "auto",
        help="LLM API backend: llama_cpp (/completion), openai (/v1/chat/completions), or auto",
    )
    parser.add_argument(
        "--openai",
        action="store_true",
        help="Shortcut for --backend openai (for Colab vLLM / OpenAI-compatible tunnels)",
    )
    parser.add_argument(
        "--llm-url",
        default=None,
        help="Override QWEN_LLM_URL (e.g. https://example-colab-tunnel.trycloudflare.com or http://127.0.0.1:8091)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Optional Bearer API key (overrides QWEN_API_KEY)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name for OpenAI-compatible backend (overrides QWEN_MODEL)",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Force local host filesystem mode (skip work VM SSH)",
    )
    parser.add_argument(
        "--local-rcg-root",
        default=None,
        help=f"Local RCG mirror root (auto-used if work VM SSH is down; default: {LOCAL_MIRROR_DEFAULT})",
    )
    args = parser.parse_args()
    if args.openai:
        BACKEND_MODE = "openai"
    elif args.backend:
        BACKEND_MODE = args.backend
    if args.llm_url:
        LLM_BASE_URL = args.llm_url
    if args.api_key is not None:
        OPENAI_API_KEY = args.api_key
    if args.model:
        OPENAI_MODEL = args.model
    init_rcg_root(force_local=args.local, local_root=args.local_rcg_root)
    if args.task == "words":
        sys.exit(run_pipeline())
    sys.exit(run_chunker_pipeline())
