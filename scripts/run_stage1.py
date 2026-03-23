from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import pandas as pd
import torch
from tqdm import tqdm

from sink_attention_analysis.config import load_config
from sink_attention_analysis.data import load_text_samples
from sink_attention_analysis.metrics import alpha_full, stable_causal_attention, summarize_curves, topk_sink_set
from sink_attention_analysis.modeling import HookedCausalLM
from sink_attention_analysis.plotting import (
    plot_col_curve,
    plot_curve_by_s,
    plot_selection_comparison,
)
from sink_attention_analysis.utils import JsonlWriter, ensure_dir, save_optional_tensor, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def random_selection_score(col_l2_sq: torch.Tensor, s: int, trial: int, seed: int) -> float:
    if s <= 0:
        return 0.0
    gen = torch.Generator()
    gen.manual_seed(seed + trial)
    perm = torch.randperm(col_l2_sq.numel(), generator=gen)[: min(s, col_l2_sq.numel())]
    return float(col_l2_sq[perm].mean().item())


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    set_seed(config["seed"])
    out_dir = ensure_dir(config["output_dir"])
    texts = load_text_samples(**config["dataset"])
    model = HookedCausalLM(config["model"]["name"], config["device"], config["model"]["dtype"])
    records = model.collect_qkv(texts, config["analysis"]["layers"], config["analysis"]["max_length"])
    s_values = config["analysis"]["s_values"]

    col_rows: List[Dict] = []
    summary_rows: List[Dict] = []
    selection_rows: List[Dict] = []

    for record in tqdm(records, desc="stage1"):
        head_indices = config["analysis"]["heads"]
        for head_idx in head_indices:
            q = record.q[head_idx]
            k = record.k[head_idx]
            artifacts = stable_causal_attention(q, k, compute_dtype=torch.float32)
            save_optional_tensor(
                artifacts.p,
                out_dir / "tensors" / f"sample{record.sample_id}_layer{record.layer_idx}_head{head_idx}_p.pt",
                config["analysis"].get("save_intermediate_tensors", False),
            )
            curve_data = summarize_curves(artifacts.col_l2_sq, artifacts.p, s_values)
            afull = alpha_full(artifacts.col_l2_sq)
            for col_idx, value in enumerate(artifacts.col_l2_sq.tolist()):
                col_rows.append(
                    {
                        "sample_id": record.sample_id,
                        "layer_idx": record.layer_idx,
                        "head_idx": head_idx,
                        "column_index": col_idx,
                        "col_l2_sq": value,
                    }
                )
            for s in s_values:
                summary_rows.append(
                    {
                        "sample_id": record.sample_id,
                        "layer_idx": record.layer_idx,
                        "head_idx": head_idx,
                        "s": s,
                        "alpha_full": afull,
                        "alpha_tail": curve_data["alpha_tail"][s],
                        "prefix_mass": curve_data["prefix_mass"][s],
                    }
                )
                oracle_set = topk_sink_set(artifacts.col_l2_sq, s)
                prefix_score = float(artifacts.col_l2_sq[:s].mean().item()) if s > 0 else 0.0
                oracle_score = float(artifacts.col_l2_sq[oracle_set].mean().item()) if oracle_set else 0.0
                selection_rows.append({
                    "sample_id": record.sample_id,
                    "layer_idx": record.layer_idx,
                    "head_idx": head_idx,
                    "s": s,
                    "selection": "prefix",
                    "score": prefix_score,
                })
                selection_rows.append({
                    "sample_id": record.sample_id,
                    "layer_idx": record.layer_idx,
                    "head_idx": head_idx,
                    "s": s,
                    "selection": "oracle",
                    "score": oracle_score,
                })
                for trial in range(config["analysis"]["random_trials"]):
                    selection_rows.append({
                        "sample_id": record.sample_id,
                        "layer_idx": record.layer_idx,
                        "head_idx": head_idx,
                        "s": s,
                        "selection": "random",
                        "score": random_selection_score(artifacts.col_l2_sq, s, trial, config["seed"]),
                        "trial": trial,
                    })

    col_df = pd.DataFrame(col_rows)
    summary_df = pd.DataFrame(summary_rows)
    selection_df = pd.DataFrame(selection_rows)
    col_df.to_csv(out_dir / "stage1_col_l2_sq.csv", index=False)
    summary_df.to_csv(out_dir / "stage1_summary.csv", index=False)
    selection_df.to_csv(out_dir / "stage1_selection.csv", index=False)
    JsonlWriter(out_dir / "stage1_summary.jsonl").write_all(summary_rows)

    plot_col_curve(col_df, out_dir / "plots" / "01_avg_col_l2_sq.png")
    plot_curve_by_s(summary_df, "alpha_tail", "alpha_tail(s)", "alpha_tail vs s", out_dir / "plots" / "02_alpha_tail_vs_s.png")
    plot_curve_by_s(summary_df, "prefix_mass", "prefix_mass(s)", "prefix_mass vs s", out_dir / "plots" / "03_prefix_mass_vs_s.png")
    plot_selection_comparison(selection_df, out_dir / "plots" / "04_selection_comparison.png")

    print(f"Wrote stage 1 outputs to {Path(out_dir).resolve()}")


if __name__ == "__main__":
    main()
