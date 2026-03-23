from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence

import torch


@dataclass
class PackedSequenceBatch:
    n: int
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    pack_ids: List[str]



def _flatten_token_stream(token_lists: Iterable[Sequence[int]], eos_token_id: int) -> List[int]:
    stream: List[int] = []
    for tokens in token_lists:
        stream.extend(list(tokens))
        stream.append(int(eos_token_id))
    return stream



def pack_texts_to_fixed_lengths(
    tokenizer,
    texts: Sequence[str],
    n_values: Sequence[int],
    sequences_per_n: int,
) -> Dict[int, PackedSequenceBatch]:
    encoded = tokenizer(list(texts), add_special_tokens=False)["input_ids"]
    eos_token_id = tokenizer.eos_token_id
    if eos_token_id is None:
        raise ValueError("Tokenizer must provide eos_token_id for packing")
    stream = _flatten_token_stream(encoded, eos_token_id=eos_token_id)
    if not stream:
        raise ValueError("No tokens were produced for packing")

    outputs: Dict[int, PackedSequenceBatch] = {}
    total_tokens = len(stream)
    for n in n_values:
        required = int(n) * int(sequences_per_n)
        if total_tokens < required:
            raise ValueError(
                f"Not enough tokens for n={n}: need {required}, found {total_tokens}. Increase dataset size or lower sequences_per_n."
            )
        ids = torch.tensor(stream[:required], dtype=torch.long).view(sequences_per_n, n)
        mask = torch.ones_like(ids)
        pack_ids = [f"pack_n{n}_idx{i}" for i in range(sequences_per_n)]
        outputs[int(n)] = PackedSequenceBatch(n=int(n), input_ids=ids, attention_mask=mask, pack_ids=pack_ids)
    return outputs
