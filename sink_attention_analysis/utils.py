from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import torch


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class JsonlWriter:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        ensure_dir(self.path.parent)

    def write_all(self, rows: Iterable[Dict[str, Any]]) -> None:
        with self.path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")


def save_optional_tensor(tensor: torch.Tensor, path: str | Path, enabled: bool) -> None:
    if not enabled:
        return
    path = Path(path)
    ensure_dir(path.parent)
    torch.save(tensor.cpu(), path)


def resolve_dtype(dtype_name: str) -> torch.dtype:
    table = {
        "float16": torch.float16,
        "half": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    key = dtype_name.lower()
    if key not in table:
        raise ValueError(f"Unsupported dtype: {dtype_name}")
    return table[key]


def flatten_dict(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [dict(row) for row in rows]
