from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .utils import resolve_dtype


@dataclass
class LayerHeadTensors:
    sample_id: int
    layer_idx: int
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor


class HookedCausalLM:
    def __init__(self, model_name: str, device: str, dtype: str) -> None:
        torch_dtype = resolve_dtype(dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype)
        self.model.to(device)
        self.model.eval()
        self.device = device
        self.model_name = model_name

    def _attention_geometry(self, attention: torch.nn.Module) -> tuple[int, int]:
        num_heads = getattr(attention, "num_attention_heads", None)
        if num_heads is None:
            num_heads = getattr(attention, "num_heads", None)
        if num_heads is None:
            num_heads = getattr(self.model.config, "num_attention_heads", None)
        if num_heads is None:
            raise AttributeError("Could not determine attention head count")

        head_size = getattr(attention, "head_size", None)
        if head_size is None:
            hidden_size = getattr(attention, "hidden_size", None)
            if hidden_size is None:
                hidden_size = getattr(self.model.config, "hidden_size", None)
            if hidden_size is None:
                raise AttributeError("Could not determine attention hidden size")
            head_size = hidden_size // num_heads

        return int(num_heads), int(head_size)

    def tokenize(self, texts: Sequence[str], max_length: int) -> dict:
        return self.tokenizer(
            list(texts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )

    def collect_qkv(self, texts: Sequence[str], layer_indices: Sequence[int], max_length: int) -> List[LayerHeadTensors]:
        batch = self.tokenize(texts, max_length=max_length)
        batch = {k: v.to(self.device) for k, v in batch.items()}
        outputs = self.model(**batch, output_hidden_states=True, use_cache=False)
        hidden_states = outputs.hidden_states
        records: List[LayerHeadTensors] = []
        layers = self.model.gpt_neox.layers
        for sample_id in range(batch["input_ids"].shape[0]):
            attention_mask = batch["attention_mask"][sample_id]
            seq_len = int(attention_mask.sum().item())
            input_ids = batch["input_ids"][sample_id, :seq_len].detach().cpu()
            sample_hidden = [hs[sample_id : sample_id + 1, :seq_len] for hs in hidden_states]
            for layer_idx in layer_indices:
                layer = layers[layer_idx]
                layer_input = sample_hidden[layer_idx].to(self.device)
                with torch.no_grad():
                    normed = layer.input_layernorm(layer_input)
                    qkv = layer.attention.query_key_value(normed)
                num_heads, head_size = self._attention_geometry(layer.attention)
                qkv = qkv.view(1, seq_len, num_heads, 3 * head_size)
                query, key, value = torch.chunk(qkv, 3, dim=-1)
                records.append(
                    LayerHeadTensors(
                        sample_id=sample_id,
                        layer_idx=layer_idx,
                        input_ids=input_ids,
                        attention_mask=attention_mask[:seq_len].detach().cpu(),
                        q=query.squeeze(0).permute(1, 0, 2).detach().cpu(),
                        k=key.squeeze(0).permute(1, 0, 2).detach().cpu(),
                        v=value.squeeze(0).permute(1, 0, 2).detach().cpu(),
                    )
                )
        return records
