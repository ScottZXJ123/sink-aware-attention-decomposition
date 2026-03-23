from __future__ import annotations

from typing import List

import torch


def clamp_s(s: int, n: int) -> int:
    return max(0, min(int(s), int(n)))


def prefix_sink_indices(n: int, s: int, device: torch.device | None = None) -> torch.Tensor:
    s = clamp_s(s, n)
    return torch.arange(s, device=device, dtype=torch.long)


def random_sink_indices(n: int, s: int, seed: int, device: torch.device | None = None) -> torch.Tensor:
    s = clamp_s(s, n)
    if s == 0:
        return torch.empty(0, device=device, dtype=torch.long)
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    return torch.randperm(n, generator=gen, device=device)[:s].sort().values


def oracle_sink_indices(col_l2_sq: torch.Tensor, s: int) -> torch.Tensor:
    s = clamp_s(s, col_l2_sq.numel())
    if s == 0:
        return torch.empty(0, device=col_l2_sq.device, dtype=torch.long)
    return torch.topk(col_l2_sq, k=s).indices.sort().values


def selection_indices(selection_type: str, n: int, s: int, seed: int, col_l2_sq: torch.Tensor | None = None, device: torch.device | None = None) -> torch.Tensor:
    if selection_type == "prefix":
        return prefix_sink_indices(n=n, s=s, device=device)
    if selection_type == "random":
        return random_sink_indices(n=n, s=s, seed=seed, device=device)
    if selection_type == "oracle":
        if col_l2_sq is None:
            raise ValueError("oracle selection requires col_l2_sq")
        return oracle_sink_indices(col_l2_sq=col_l2_sq, s=s)
    raise ValueError(f"Unsupported selection_type={selection_type}")


def sink_index_list(indices: torch.Tensor) -> List[int]:
    return [int(x) for x in indices.tolist()]
