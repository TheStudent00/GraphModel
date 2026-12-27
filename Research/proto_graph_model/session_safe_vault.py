"""Session-safe Two-Tier Node Vault with cross-restart KV handle invalidation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from Research.functional_v1.latent_vault import (
        DeepStackEntry,
        TwoTierLatentVault,
        WarmHeader as VaultWarmHeader,
        _l2_normalize_64,
    )
except ImportError:
    from latent_vault import (  # type: ignore
        DeepStackEntry,
        TwoTierLatentVault,
        WarmHeader as VaultWarmHeader,
        _l2_normalize_64,
    )

VALID_DESIGNATIONS = ("super_node", "node", "sub_node", "co_node")


def deterministic_sig64(text: str) -> List[float]:
    """Deterministic 64-dim L2-normalized token/trigram signature for text."""
    acc = [0.0] * 64
    cleaned = str(text or "").strip().lower()
    if not cleaned:
        return acc
    tokens = [tok for tok in cleaned.replace("\n", " ").split(" ") if tok]
    features: List[str] = list(tokens[:128])
    compact = " ".join(tokens[:64])
    for i in range(max(0, len(compact) - 2)):
        features.append(compact[i : i + 3])
    for feat in features:
        digest = hashlib.sha256(feat.encode("utf-8")).digest()
        idx = digest[0] & 63
        sign = 1.0 if (digest[1] & 1) == 0 else -1.0
        acc[idx] += sign
    return _l2_normalize_64(acc)


def fetch_colab_session_fingerprint(
    health_url: str = "http://127.0.0.1:18771/health",
    timeout_s: float = 3.0,
) -> Optional[str]:
    """Derive a session fingerprint from a live Colab /health endpoint."""
    try:
        with urllib.request.urlopen(health_url, timeout=float(timeout_s)) as resp:
            info = json.loads(resp.read().decode("utf-8"))
        if not isinstance(info, dict):
            return None
        for key in ("session_id", "boot_id", "server_session_id", "started_at"):
            val = info.get(key)
            if val:
                return f"colab::{val}"
        parts = [
            str(info.get("model", "")),
            str(info.get("gpu", "")),
            str(info.get("engine", "")),
            str(info.get("quant", "")),
        ]
        raw = "|".join(parts)
        return f"colab_cfg::{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}"
    except Exception:
        return None


def _atomic_write_json(path: Path, payload: Any) -> None:
    os.makedirs(path.parent, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


class SessionSafeNodeVault:
    """Wraps TwoTierLatentVault with session-bound KV handles and non-empty gen cache."""

    def __init__(
        self,
        vault_dir: str | Path,
        model_id: str = "Qwen/Qwen2.5-Coder-14B-Instruct",
        server_session_fingerprint: Optional[str] = None,
    ) -> None:
        self.vault_dir = Path(vault_dir)
        self.model_id = str(model_id)
        self.vault = TwoTierLatentVault(self.vault_dir, model_id=self.model_id)
        self.session_state_path = self.vault_dir / "session_state.json"
        self.kv_handles_path = self.vault_dir / "kv_handles.json"
        self.gen_cache_path = self.vault_dir / "gen_cache.json"

        self.server_session_fingerprint: str = ""
        self.kv_handles: Dict[str, Dict[str, Any]] = {}
        self._gen_cache: Dict[str, Dict[str, Any]] = {}
        self.invalidated_handles_total: int = 0
        self.rejected_empty_generations: int = 0
        self.deep_load_count: int = 0

        self._load_sidecars()
        if server_session_fingerprint:
            self.invalidate_stale_handles(str(server_session_fingerprint))

    def _load_sidecars(self) -> None:
        if self.session_state_path.exists():
            raw = json.loads(self.session_state_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self.server_session_fingerprint = str(raw.get("server_session_fingerprint", ""))
                self.invalidated_handles_total = int(raw.get("invalidated_handles_total", 0))
        if self.kv_handles_path.exists():
            raw = json.loads(self.kv_handles_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self.kv_handles = dict(raw)
        if self.gen_cache_path.exists():
            raw = json.loads(self.gen_cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._gen_cache = {
                    k: v
                    for k, v in raw.items()
                    if self._is_non_empty_generation(v)
                }

    def _persist_sidecars(self) -> None:
        _atomic_write_json(
            self.session_state_path,
            {
                "server_session_fingerprint": self.server_session_fingerprint,
                "invalidated_handles_total": self.invalidated_handles_total,
                "updated_at": time.time(),
            },
        )
        _atomic_write_json(self.kv_handles_path, self.kv_handles)
        _atomic_write_json(self.gen_cache_path, self._gen_cache)

    @staticmethod
    def _is_non_empty_generation(payload: Any) -> bool:
        if not isinstance(payload, dict):
            return False
        text = str(payload.get("text", "") or "").strip()
        code = str(payload.get("code", "") or "").strip()
        return bool(text or code)

    def invalidate_stale_handles(self, session_id: str) -> Dict[str, Any]:
        """Drop ONLY KV handle IDs whose session fingerprint differs from session_id."""
        new_fp = str(session_id or "").strip()
        prev_fp = self.server_session_fingerprint
        dropped_ids: List[str] = []

        if new_fp:
            kept: Dict[str, Dict[str, Any]] = {}
            for lid, meta in self.kv_handles.items():
                stored_fp = str(meta.get("session_fingerprint", ""))
                if stored_fp == new_fp and meta.get("valid", True):
                    kept[lid] = meta
                else:
                    dropped_ids.append(lid)
            self.kv_handles = kept

            # Clear stale latent_id fields on DeepStackEntry while preserving text/certainty/sig64.
            dropped_set = set(dropped_ids)
            for entry in self.vault.content_cache.values():
                if entry.latent_id and (
                    entry.latent_id in dropped_set
                    or entry.latent_id not in self.kv_handles
                ):
                    if prev_fp != new_fp or entry.latent_id in dropped_set:
                        if entry.latent_id not in dropped_set:
                            dropped_ids.append(entry.latent_id)
                            dropped_set.add(entry.latent_id)
                        entry.latent_id = ""
            for entry in self.vault.stack_entries:
                if entry.latent_id and entry.latent_id in dropped_set:
                    entry.latent_id = ""

            self.server_session_fingerprint = new_fp
            self.invalidated_handles_total += len(dropped_ids)
            self.vault.persist()
            self._persist_sidecars()

        return {
            "previous_session": prev_fp,
            "active_session": self.server_session_fingerprint,
            "invalidated_count": len(dropped_ids),
            "invalidated_handle_ids": dropped_ids,
            "remaining_valid_handles": len(self.kv_handles),
        }

    def put_node(
        self,
        node_id: str,
        designation: str = "node",
        super_node_id: Optional[str] = None,
        anchor_summary: str = "",
        canonical_text: Optional[str] = None,
        entry_kind: str = "context",
        certainty_u: float = 0.5,
        certainty_f: Optional[float] = None,
        rung_band: int = 2,
        verified_rung0: bool = False,
        latent_id: str = "",
        sig64: Optional[Sequence[float]] = None,
        backend: Any = None,
        export_snapshot: bool = False,
        rollup_super_node: bool = False,
    ) -> Tuple[VaultWarmHeader, Optional[DeepStackEntry]]:
        """Register/update a node header and optionally append a session-tracked deep payload."""
        desig = designation if designation in VALID_DESIGNATIONS else "node"
        cf = float(certainty_u if certainty_f is None else certainty_f)
        hdr = self.vault.register_node(
            node_id=node_id,
            designation=desig,
            super_node_id=super_node_id,
            anchor_summary=anchor_summary,
            certainty_u=float(certainty_u),
            certainty_f=cf,
            rung_band=0 if verified_rung0 else int(rung_band),
        )
        hdr.certainty_u = float(certainty_u)
        hdr.certainty_f = cf
        hdr.rung_band = 0 if verified_rung0 else int(rung_band)

        entry: Optional[DeepStackEntry] = None
        if canonical_text is not None:
            if backend is not None:
                entry, _ = self.vault.encode_and_append(
                    node_id=node_id,
                    entry_kind=entry_kind,
                    canonical_text=canonical_text,
                    backend=backend,
                    certainty_u=float(certainty_u),
                    rung_band=0 if verified_rung0 else int(rung_band),
                    verified_rung0=bool(verified_rung0),
                    export_snapshot=export_snapshot,
                    rollup_super_node=rollup_super_node,
                )
            else:
                chash = self.vault.content_key(node_id, entry_kind, canonical_text)
                vec = _l2_normalize_64(sig64) if sig64 is not None else deterministic_sig64(canonical_text)
                entry = DeepStackEntry(
                    content_hash=chash,
                    node_id=node_id,
                    entry_kind=entry_kind,
                    model_id=self.model_id,
                    canonical_text=canonical_text,
                    certainty_u=float(certainty_u),
                    rung_band=0 if verified_rung0 else int(rung_band),
                    latent_id=str(latent_id or ""),
                    kv_layers=0,
                    kv_seq_len=len(canonical_text.split()),
                    sig64=vec,
                    top_tokens=canonical_text.split()[:8],
                    created_at=time.time(),
                    verified_rung0=bool(verified_rung0),
                    falsified=False,
                )
                self.vault.content_cache[chash] = entry
                self.vault.stack_entries.append(entry)
                if chash not in hdr.stack_entry_hashes:
                    hdr.stack_entry_hashes.append(chash)
                self.vault.recompute_key_sig64(node_id, rollup_super_node=rollup_super_node)

            if entry is not None and entry.latent_id:
                self.kv_handles[entry.latent_id] = {
                    "session_fingerprint": self.server_session_fingerprint,
                    "content_hash": entry.content_hash,
                    "node_id": node_id,
                    "valid": True,
                    "recorded_at": time.time(),
                }
        elif sig64 is not None:
            hdr.key_sig64 = _l2_normalize_64(sig64)
        elif anchor_summary and all(abs(x) < 1e-12 for x in hdr.key_sig64):
            hdr.key_sig64 = deterministic_sig64(anchor_summary)

        self.vault.persist()
        self._persist_sidecars()
        return hdr, entry

    def get_header(self, node_id: str) -> Optional[VaultWarmHeader]:
        """Return compact WarmHeader without loading deep payloads."""
        return self.vault.headers.get(node_id)

    def load_deep_payload(
        self,
        node_id: str,
        include_falsified: bool = False,
    ) -> List[Dict[str, Any]]:
        """Load deep stack entries for a single surviving node, annotating KV handle validity."""
        hdr = self.vault.headers.get(node_id)
        if hdr is None:
            return []
        self.deep_load_count += 1
        out: List[Dict[str, Any]] = []
        for chash in hdr.stack_entry_hashes:
            ent = self.vault.content_cache.get(chash)
            if ent is None:
                continue
            if (not include_falsified) and ent.falsified:
                continue
            rec = asdict(ent)
            lid = str(ent.latent_id or "")
            hmeta = self.kv_handles.get(lid) if lid else None
            rec["handle_valid"] = bool(
                lid
                and hmeta is not None
                and hmeta.get("valid", False)
                and str(hmeta.get("session_fingerprint", "")) == self.server_session_fingerprint
            )
            out.append(rec)
        return out

    def get_cached_generation(self, cache_key: str) -> Optional[Dict[str, Any]]:
        """Retrieve a non-empty cached generation; auto-purge if empty/corrupted."""
        val = self._gen_cache.get(str(cache_key))
        if val is None:
            return None
        if not self._is_non_empty_generation(val):
            self._gen_cache.pop(str(cache_key), None)
            self._persist_sidecars()
            return None
        return dict(val)

    def put_cached_generation(self, cache_key: str, payload: Dict[str, Any]) -> bool:
        """Persist a generation payload ONLY when non-empty text or code is present."""
        if not self._is_non_empty_generation(payload):
            self.rejected_empty_generations += 1
            return False
        self._gen_cache[str(cache_key)] = dict(payload)
        self._persist_sidecars()
        return True

    def to_summary(self) -> Dict[str, Any]:
        """Return compact diagnostic summary of vault state."""
        return {
            "vault_dir": str(self.vault_dir),
            "model_id": self.model_id,
            "server_session_fingerprint": self.server_session_fingerprint,
            "num_headers": len(self.vault.headers),
            "num_deep_entries": len(self.vault.content_cache),
            "valid_kv_handles": len(self.kv_handles),
            "invalidated_handles_total": self.invalidated_handles_total,
            "cached_generations": len(self._gen_cache),
            "rejected_empty_generations": self.rejected_empty_generations,
            "deep_load_count": self.deep_load_count,
        }
