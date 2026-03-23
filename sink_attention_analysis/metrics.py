from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence

import torch


@dataclass
class AttentionArtifacts:
    logits: torch.Tensor
    a: torch.Tensor
    d: torch.Tensor
    p: torch.Tensor
    col_l2_sq: torch.Tensor
    prefix_mass_curve: Dict[int, float]
    alpha_tail_curve: Dict[int, float]


def stable_causal_attention(q: torch.Tensor, k: torch.Tensor, compute_dtype: torch.dtype = torch.float32) -> AttentionArtifacts:
    qf = q.to(compute_dtype)
    kf = k.to(compute_dtype)
    scale = 1.0 / math.sqrt(q.shape[-1])
    logits = torch.matmul(qf, kf.transpose(-1, -2)) * scale
    n = logits.shape[-1]
    causal_mask = torch.triu(torch.ones(n, n, device=logits.device, dtype=torch.bool), diagonal=1)
    logits = logits.masked_fill(causal_mask, float("-inf"))
    row_max = torch.max(logits, dim=-1, keepdim=True).values
    stable_logits = logits - row_max
    a = torch.exp(stable_logits)
    a = a.masked_fill(causal_mask, 0.0)
    d = a.sum(dim=-1)
    p = a / d.unsqueeze(-1)
    col_l2_sq = (p * p).sum(dim=0)
    return AttentionArtifacts(
        logits=logits,
        a=a,
        d=d,
        p=p,
        col_l2_sq=col_l2_sq,
        prefix_mass_curve={},
        alpha_tail_curve={},
    )


def alpha_full(col_l2_sq: torch.Tensor) -> float:
    n = col_l2_sq.numel()
    return float(n * torch.max(col_l2_sq).item())


def alpha_tail(col_l2_sq: torch.Tensor, s: int) -> float:
    tail = col_l2_sq[s:]
    if tail.numel() == 0:
        return 0.0
    return float(col_l2_sq.numel() * torch.max(tail).item())


def prefix_mass(p: torch.Tensor, s: int) -> float:
    if s <= 0:
        return 0.0
    return float(p[:, :s].sum(dim=-1).mean().item())


def approximate_a(a: torch.Tensor, s: int, m: int, seed: int) -> torch.Tensor:
    n = a.shape[-1]
    prefix = torch.arange(min(s, n), device=a.device)
    tail = torch.arange(min(s, n), n, device=a.device)
    a_hat = torch.zeros_like(a)
    if prefix.numel() > 0:
        a_hat[:, prefix] = a[:, prefix]
    if tail.numel() == 0 or m <= 0:
        return a_hat
    gen = torch.Generator(device=a.device)
    gen.manual_seed(seed)
    sample_size = min(m, tail.numel())
    perm = torch.randperm(tail.numel(), generator=gen, device=a.device)[:sample_size]
    selected = tail[perm]
    weight = tail.numel() / sample_size
    a_hat[:, selected] = a[:, selected] * weight
    return a_hat


def exact_sink_approx(a: torch.Tensor, s: int, m: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    a_hat = approximate_a(a, s=s, m=m, seed=seed)
    d_hat = a_hat.sum(dim=-1)
    p_hat = a_hat / d_hat.clamp_min(1e-12).unsqueeze(-1)
    return a_hat, p_hat


def approx_all(a: torch.Tensor, m: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    return exact_sink_approx(a, s=0, m=m, seed=seed)


def approximation_metrics(p: torch.Tensor, p_hat: torch.Tensor, d: torch.Tensor, d_hat: torch.Tensor) -> Dict[str, float]:
    err = p_hat - p
    row_l2 = torch.linalg.norm(err, dim=-1)
    rel_frob = float(torch.linalg.norm(err).item() / (torch.linalg.norm(p).item() + 1e-12))
    rel_d = torch.abs(d_hat - d) / (torch.abs(d) + 1e-12)
    return {
        "rel_frob": rel_frob,
        "row_mean_l2": float(row_l2.mean().item()),
        "max_row_l2": float(row_l2.max().item()),
        "rel_d_err": float(torch.linalg.norm(d_hat - d).item() / (torch.linalg.norm(d).item() + 1e-12)),
        "mean_row_rel_d_err": float(rel_d.mean().item()),
    }


def summarize_curves(col_l2_sq: torch.Tensor, p: torch.Tensor, s_values: Sequence[int]) -> Dict[str, Dict[int, float]]:
    return {
        "alpha_tail": {int(s): alpha_tail(col_l2_sq, int(s)) for s in s_values},
        "prefix_mass": {int(s): prefix_mass(p, int(s)) for s in s_values},
    }


def topk_sink_set(col_l2_sq: torch.Tensor, s: int) -> List[int]:
    if s <= 0:
        return []
    s = min(s, col_l2_sq.numel())
    indices = torch.topk(col_l2_sq, k=s).indices.tolist()
    return [int(idx) for idx in sorted(indices)]
