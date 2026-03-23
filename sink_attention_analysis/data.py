from __future__ import annotations

from typing import List

from datasets import load_dataset


def load_text_samples(
    dataset_name: str,
    dataset_split: str,
    text_field: str,
    num_samples: int,
    seed: int,
    dataset_config_name: str | None = None,
    streaming: bool = False,
    shuffle_buffer_size: int = 1000,
) -> List[str]:
    dataset = load_dataset(
        dataset_name,
        dataset_config_name,
        split=dataset_split,
        streaming=streaming,
    )
    if streaming:
        shuffled = dataset.shuffle(seed=seed, buffer_size=shuffle_buffer_size)
    else:
        shuffled = dataset.shuffle(seed=seed)
    texts: List[str] = []
    for row in shuffled:
        text = row[text_field]
        if isinstance(text, str) and text.strip():
            texts.append(text)
        if len(texts) >= num_samples:
            break
    if len(texts) < num_samples:
        raise ValueError(f"Requested {num_samples} samples but only found {len(texts)} non-empty rows")
    return texts
