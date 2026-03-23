from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch

from .metrics import AttentionArtifacts, alpha_full, alpha_tail, prefix_mass, stable_causal_attention
from .selection_v2 import selection_indices


@dataclass
class ApproximationArtifactsV2:
    a_hat: torch.Tensor
    d_hat: torch.Tensor
    p_hat: torch.Tensor
    y_hat: torch.Tensor
    sink_indices: torch.Tensor
    sampled_tail_indices: torch.Tensor


@dataclass
class StructuralMetricsV2:
    alpha_full: float
    alpha_tail: float
    prefix_mass: float
    sink_score_mean: float



def exact_output_from_p(p: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return p @ v



def _tail_sample_indices(n: int, sink_indices: torch.Tensor, m: int, seed: int, device: torch.device) -> torch.Tensor:
    all_indices = torch.arange(n, device=device, dtype=torch.long)
    tail_mask = torch.ones(n, device=device, dtype=torch.bool)
    if sink_indices.numel() > 0:
        tail_mask[sink_indices] = False
    tail_indices = all_indices[tail_mask]
    if tail_indices.numel() == 0 or m <= 0:
        return torch.empty(0, device=device, dtype=torch.long)
    sample_size = min(int(m), int(tail_indices.numel()))
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    chosen = torch.randperm(tail_indices.numel(), generator=gen, device=device)[:sample_size]
    return tail_indices[chosen].sort().values



def approximate_with_sink_set(
    a: torch.Tensor,
    v: torch.Tensor,
    sink_indices: torch.Tensor,
    m: int,
    tail_seed: int,
) -> ApproximationArtifactsV2:
    device = a.device
    n = a.shape[-1]
    a_hat = torch.zeros_like(a)
    if sink_indices.numel() > 0:
        a_hat[:, sink_indices] = a[:, sink_indices]
    sampled_tail = _tail_sample_indices(n=n, sink_indices=sink_indices, m=m, seed=tail_seed, device=device)
    if sampled_tail.numel() > 0:
        tail_total = n - sink_indices.numel()
        weight = float(tail_total) / float(sampled_tail.numel())
        a_hat[:, sampled_tail] = a[:, sampled_tail] * weight
    d_hat = a_hat.sum(dim=-1)
    p_hat = a_hat / d_hat.clamp_min(1e-12).unsqueeze(-1)
    y_hat = p_hat @ v
    return ApproximationArtifactsV2(
        a_hat=a_hat,
        d_hat=d_hat,
        p_hat=p_hat,
        y_hat=y_hat,
        sink_indices=sink_indices,
        sampled_tail_indices=sampled_tail,
    )



def run_method(
    method: str,
    a: torch.Tensor,
    p: torch.Tensor,
    v: torch.Tensor,
    col_l2_sq: torch.Tensor,
    s: int,
    m: int,
    seed: int,
) -> ApproximationArtifactsV2:
    n = a.shape[-1]
    if method == "approx_all":
        sink_indices = torch.empty(0, device=a.device, dtype=torch.long)
    elif method == "exact_sink_prefix":
        sink_indices = selection_indices("prefix", n=n, s=s, seed=seed, device=a.device)
    elif method == "exact_sink_random":
        sink_indices = selection_indices("random", n=n, s=s, seed=seed, device=a.device)
    elif method == "exact_sink_oracle":
        sink_indices = selection_indices("oracle", n=n, s=s, seed=seed, col_l2_sq=col_l2_sq, device=a.device)
    else:
        raise ValueError(f"Unsupported method={method}")
    return approximate_with_sink_set(a=a, v=v, sink_indices=sink_indices, m=m, tail_seed=seed + 10_000)



def compute_approximation_metrics(
    p: torch.Tensor,
    p_hat: torch.Tensor,
    d: torch.Tensor,
    d_hat: torch.Tensor,
    y: torch.Tensor,
    y_hat: torch.Tensor,
    include_cosine: bool = True,
) -> Dict[str, float]:
    p_err = p_hat - p
    y_err = y_hat - y
    p_row_l2 = torch.linalg.norm(p_err, dim=-1)
    y_row_l2 = torch.linalg.norm(y_err, dim=-1)
    rel_d = torch.abs(d_hat - d) / (torch.abs(d) + 1e-12)
    metrics = {
        "rel_frob": float(torch.linalg.norm(p_err).item() / (torch.linalg.norm(p).item() + 1e-12)),
        "row_mean_l2": float(p_row_l2.mean().item()),
        "max_row_l2": float(p_row_l2.max().item()),
        "rel_d_err": float(torch.linalg.norm(d_hat - d).item() / (torch.linalg.norm(d).item() + 1e-12)),
        "mean_row_rel_d_err": float(rel_d.mean().item()),
        "rel_out_frob": float(torch.linalg.norm(y_err).item() / (torch.linalg.norm(y).item() + 1e-12)),
        "row_mean_out_l2": float(y_row_l2.mean().item()),
        "max_row_out_l2": float(y_row_l2.max().item()),
    }
    if include_cosine:
        cos = torch.nn.functional.cosine_similarity(y_hat, y, dim=-1, eps=1e-12)
        metrics["mean_row_cosine"] = float(cos.mean().item())
    return metrics



def compute_structural_metrics(attn: AttentionArtifacts, s: int, sink_indices: torch.Tensor) -> StructuralMetricsV2:
    sink_score_mean = float(attn.col_l2_sq[sink_indices].mean().item()) if sink_indices.numel() > 0 else 0.0
    return StructuralMetricsV2(
        alpha_full=alpha_full(attn.col_l2_sq),
        alpha_tail=alpha_tail(attn.col_l2_sq, s),
        prefix_mass=prefix_mass(attn.p, s),
        sink_score_mean=sink_score_mean,
    )


__all__ = [
    "AttentionArtifacts",
    "ApproximationArtifactsV2",
    "StructuralMetricsV2",
    "stable_causal_attention",
    "exact_output_from_p",
    "run_method",
    "compute_approximation_metrics",
    "compute_structural_metrics",
]
