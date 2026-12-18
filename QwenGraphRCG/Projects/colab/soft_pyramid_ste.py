#!/usr/bin/env python3
"""Differentiable Vocabulary-Simplex Soft-Token Pyramid (Gumbel-Softmax + STE)
and GRPO LoRA policy-gradient trainer over `traces/trace_bundle.jsonl`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class VocabularySimplexSTE(nn.Module):
    """Differentiable Gumbel-Softmax + Straight-Through Estimator over frozen Qwen embedding matrix E."""

    def __init__(self, tau: float = 0.7, use_gumbel: bool = True) -> None:
        super().__init__()
        self.tau = tau
        self.use_gumbel = use_gumbel

    def forward(
        self,
        logits: torch.Tensor,
        embedding_matrix: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            logits: Compressor logits z of shape [B, K, V].
            embedding_matrix: Frozen Qwen token embedding matrix E of shape [V, D].
        Returns:
            e_ste: [B, K, D] (forward equals E[tok_ids], backward routes gradients through e_soft = p @ E)
            tok_ids: [B, K] discrete token IDs for human-readable `tokenizer.decode(tok_ids)`
            p: [B, K, V] simplex probabilities
        """
        if self.use_gumbel and self.training:
            u = torch.empty_like(logits).uniform_(1e-6, 1.0 - 1e-6)
            g = -torch.log(-torch.log(u))
            z_eff = logits + g
        else:
            z_eff = logits

        p = F.softmax(z_eff / self.tau, dim=-1)
        e_soft = torch.matmul(p, embedding_matrix)
        tok_ids = logits.argmax(dim=-1)
        e_hard = F.embedding(tok_ids, embedding_matrix)
        e_ste = e_hard - e_soft.detach() + e_soft
        return e_ste, tok_ids, p


class SoftPyramidPipeline(nn.Module):
    """Connects Compressor logits -> STE soft tokens -> Infuser -> Leaf Coder `inputs_embeds`."""

    def __init__(self, model: nn.Module, tau: float = 0.7) -> None:
        super().__init__()
        self.model = model
        self.ste = VocabularySimplexSTE(tau=tau, use_gumbel=True)

    def get_frozen_embeddings(self) -> torch.Tensor:
        emb = self.model.get_input_embeddings().weight
        return emb.detach()

    def forward_pyramid(
        self,
        compressor_logits: torch.Tensor,
        prefix_embeds: torch.Tensor,
        target_embeds: torch.Tensor,
        target_labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        E = self.get_frozen_embeddings()
        e_ste, tok_ids, _ = self.ste(compressor_logits, E)
        inputs_embeds = torch.cat([prefix_embeds, e_ste, target_embeds], dim=1)
        pad_prefix = torch.full(
            (prefix_embeds.size(0), prefix_embeds.size(1) + e_ste.size(1)),
            -100,
            dtype=target_labels.dtype,
            device=target_labels.device,
        )
        full_labels = torch.cat([pad_prefix, target_labels], dim=1)
        out = self.model(inputs_embeds=inputs_embeds, labels=full_labels)
        return out.loss, tok_ids


class GRPOLoRATrainer:
    """GRPO policy-gradient trainer over `traces/trace_bundle.jsonl` for 5 LoRA slots."""

    ADAPTER_SLOTS = ("compressor", "infuser", "state", "context", "service")
    ROLE_TO_SLOT = {
        "compressor": "compressor",
        "infuser": "infuser",
        "trinity_state": "state",
        "trinity_context": "context",
        "trinity_service": "service",
    }

    def __init__(self, model: Any, tokenizer: Any, lr: float = 1e-4, clip_eps: float = 0.2) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.lr = lr
        self.clip_eps = clip_eps

    @staticmethod
    def load_trace_bundle(jsonl_path: str | Path) -> list[dict]:
        rows: list[dict] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    @staticmethod
    def compute_group_advantages(rewards: list[float]) -> torch.Tensor:
        r = torch.tensor(rewards, dtype=torch.float32)
        if r.numel() <= 1:
            return torch.zeros_like(r)
        return (r - r.mean()) / (r.std(unbiased=False) + 1e-8)

    def train_slot_step(self, slot: str, samples: list[dict], optimizer: torch.optim.Optimizer) -> float:
        if not samples:
            return 0.0
        if hasattr(self.model, "set_adapter"):
            self.model.set_adapter(slot)
        rewards = [float(s.get("check_reward") or 0.0) for s in samples]
        advantages = self.compute_group_advantages(rewards)
        total_loss = torch.tensor(0.0, device=next(self.model.parameters()).device)

        for sample, adv in zip(samples, advantages):
            text = sample["prompt"] + sample["completion"]
            enc = self.tokenizer(text, return_tensors="pt").to(total_loss.device)
            prompt_len = len(self.tokenizer(sample["prompt"])["input_ids"])
            labels = enc["input_ids"].clone()
            labels[:, :prompt_len] = -100
            out = self.model(**enc, labels=labels)
            nll = out.loss
            pg_loss = nll * (1.0 - adv.detach().clamp(-1.0, 1.0))
            total_loss = total_loss + pg_loss / len(samples)

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        return float(total_loss.detach().cpu())


def verify_ste_gradient() -> None:
    """Self-test proving gradients flow through VocabularySimplexSTE into logits z."""
    torch.manual_seed(0)
    V, D, B, K = 32, 16, 2, 4
    E = torch.randn(V, D, requires_grad=False)
    z = torch.randn(B, K, V, requires_grad=True)
    ste = VocabularySimplexSTE(tau=0.7, use_gumbel=False)
    e_ste, tok_ids, p = ste(z, E)
    assert torch.allclose(e_ste, F.embedding(tok_ids, E)), "Forward STE must match discrete E[tok_ids]"
    loss = (e_ste ** 2).mean()
    loss.backward()
    assert z.grad is not None and z.grad.abs().sum().item() > 0.0, "Non-zero gradient required on z"
    print(f"PASS: verify_ste_gradient (tok_ids={tok_ids.tolist()}, grad_norm={z.grad.norm().item():.4f})")


if __name__ == "__main__":
    verify_ste_gradient()
