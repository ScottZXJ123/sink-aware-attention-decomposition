from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import pandas as pd
import torch
from tqdm import tqdm

from sink_attention_analysis.config import load_config
from sink_attention_analysis.data import load_text_samples
from sink_attention_analysis.metrics_v2 import (
    compute_approximation_metrics,
    compute_structural_metrics,
    exact_output_from_p,
    run_method,
    stable_causal_attention,
)
from sink_attention_analysis.modeling import HookedCausalLM
from sink_attention_analysis.packing_v2 import pack_texts_to_fixed_lengths
from sink_attention_analysis.plotting_v2 import (
    plot_alpha_tail_vs_output_error,
    plot_best_s_heatmap,
    plot_denominator_error_vs_s,
    plot_output_rel_frob_vs_m,
    plot_output_rel_frob_vs_s,
    plot_prefix_mass_gain,
    plot_probability_rel_frob_vs_m,
    plot_selection_comparison_output,
)
from sink_attention_analysis.selection_v2 import selection_indices, sink_index_list
from sink_attention_analysis.utils import JsonlWriter, ensure_dir, set_seed


METHODS = ["approx_all", "exact_sink_prefix", "exact_sink_random", "exact_sink_oracle"]



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser.parse_args()



def collect_qkv_grid(model: HookedCausalLM, packed_by_n: Dict[int, object], layers: List[int]) -> Dict[int, List[Dict]]:
    outputs: Dict[int, List[Dict]] = {}
    gpt_layers = model.model.gpt_neox.layers
    for n, batch in packed_by_n.items():
        batch_inputs = {
            "input_ids": batch.input_ids.to(model.device),
            "attention_mask": batch.attention_mask.to(model.device),
        }
        with torch.no_grad():
            out = model.model(**batch_inputs, output_hidden_states=True, use_cache=False)
        hidden_states = out.hidden_states
        records: List[Dict] = []
        for sample_idx in range(batch.input_ids.shape[0]):
            for layer_idx in layers:
                layer = gpt_layers[layer_idx]
                layer_input = hidden_states[layer_idx][sample_idx : sample_idx + 1]
                with torch.no_grad():
                    normed = layer.input_layernorm(layer_input)
                    qkv = layer.attention.query_key_value(normed)
                num_heads = layer.attention.num_attention_heads
                head_size = layer.attention.head_size
                qkv = qkv.view(1, n, num_heads, 3 * head_size)
                q, k, v = torch.chunk(qkv, 3, dim=-1)
                records.append(
                    {
                        "n": n,
                        "pack_id": batch.pack_ids[sample_idx],
                        "sample_idx": sample_idx,
                        "layer_idx": layer_idx,
                        "q": q.squeeze(0).permute(1, 0, 2).detach().cpu(),
                        "k": k.squeeze(0).permute(1, 0, 2).detach().cpu(),
                        "v": v.squeeze(0).permute(1, 0, 2).detach().cpu(),
                    }
                )
        outputs[n] = records
    return outputs



def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    set_seed(config["base_seed"])
    out_dir = ensure_dir(config["output_dir"])
    plots_dir = ensure_dir(out_dir / "plots")

    texts = load_text_samples(**config["dataset"])
    model = HookedCausalLM(config["model"]["name"], config["device"], config["model"]["dtype"])
    packed_by_n = pack_texts_to_fixed_lengths(
        tokenizer=model.tokenizer,
        texts=texts,
        n_values=config["stage2_v2"]["n_values"],
        sequences_per_n=config["stage2_v2"]["sequences_per_n"],
    )
    qkv_by_n = collect_qkv_grid(model, packed_by_n=packed_by_n, layers=config["stage2_v2"]["layers"])

    rows: List[Dict] = []
    baseline_lookup: Dict[tuple, Dict] = {}

    for n, records in qkv_by_n.items():
        for record in tqdm(records, desc=f"stage2_v2_n{n}"):
            for head_idx in config["stage2_v2"]["heads"]:
                q = record["q"][head_idx].to(model.device)
                k = record["k"][head_idx].to(model.device)
                v = record["v"][head_idx].to(model.device, dtype=torch.float32)
                attn = stable_causal_attention(q, k, compute_dtype=torch.float32)
                y = exact_output_from_p(attn.p, v)
                for seed in config["stage2_v2"]["seeds"]:
                    for m in config["stage2_v2"]["m_values"]:
                        approx_all_art = run_method(
                            method="approx_all",
                            a=attn.a,
                            p=attn.p,
                            v=v,
                            col_l2_sq=attn.col_l2_sq,
                            s=0,
                            m=m,
                            seed=seed,
                        )
                        approx_all_metrics = compute_approximation_metrics(
                            p=attn.p,
                            p_hat=approx_all_art.p_hat,
                            d=attn.d,
                            d_hat=approx_all_art.d_hat,
                            y=y,
                            y_hat=approx_all_art.y_hat,
                            include_cosine=config["stage2_v2"].get("include_mean_row_cosine", True),
                        )
                        base_key = (record["pack_id"], record["layer_idx"], head_idx, n, seed, m)
                        baseline_lookup[base_key] = approx_all_metrics
                        rows.append(
                            {
                                "pack_id": record["pack_id"],
                                "sample_idx": record["sample_idx"],
                                "n": n,
                                "layer_idx": record["layer_idx"],
                                "head_idx": head_idx,
                                "seed": seed,
                                "m": m,
                                "s": 0,
                                "selection_type": "none",
                                "method": "approx_all",
                                "sink_indices": "[]",
                                "sampled_tail_count": int(approx_all_art.sampled_tail_indices.numel()),
                                **approx_all_metrics,
                                "alpha_full": float(n * torch.max(attn.col_l2_sq).item()),
                                "alpha_tail": float(n * torch.max(attn.col_l2_sq).item()),
                                "prefix_mass": 0.0,
                                "sink_score_mean": 0.0,
                                "output_gain_vs_approx_all": 0.0,
                                "denom_gain_vs_approx_all": 0.0,
                            }
                        )
                        for s in config["stage2_v2"]["s_values"]:
                            for selection_type, method in [
                                ("prefix", "exact_sink_prefix"),
                                ("random", "exact_sink_random"),
                                ("oracle", "exact_sink_oracle"),
                            ]:
                                art = run_method(
                                    method=method,
                                    a=attn.a,
                                    p=attn.p,
                                    v=v,
                                    col_l2_sq=attn.col_l2_sq,
                                    s=s,
                                    m=m,
                                    seed=seed,
                                )
                                sink_indices = selection_indices(
                                    selection_type=selection_type,
                                    n=n,
                                    s=s,
                                    seed=seed,
                                    col_l2_sq=attn.col_l2_sq,
                                    device=attn.col_l2_sq.device,
                                )
                                structural = compute_structural_metrics(attn, s=s, sink_indices=sink_indices)
                                metrics = compute_approximation_metrics(
                                    p=attn.p,
                                    p_hat=art.p_hat,
                                    d=attn.d,
                                    d_hat=art.d_hat,
                                    y=y,
                                    y_hat=art.y_hat,
                                    include_cosine=config["stage2_v2"].get("include_mean_row_cosine", True),
                                )
                                baseline = baseline_lookup[base_key]
                                rows.append(
                                    {
                                        "pack_id": record["pack_id"],
                                        "sample_idx": record["sample_idx"],
                                        "n": n,
                                        "layer_idx": record["layer_idx"],
                                        "head_idx": head_idx,
                                        "seed": seed,
                                        "m": m,
                                        "s": s,
                                        "selection_type": selection_type,
                                        "method": method,
                                        "sink_indices": str(sink_index_list(sink_indices)),
                                        "sampled_tail_count": int(art.sampled_tail_indices.numel()),
                                        **metrics,
                                        "alpha_full": structural.alpha_full,
                                        "alpha_tail": structural.alpha_tail,
                                        "prefix_mass": structural.prefix_mass,
                                        "sink_score_mean": structural.sink_score_mean,
                                        "output_gain_vs_approx_all": baseline["rel_out_frob"] - metrics["rel_out_frob"],
                                        "denom_gain_vs_approx_all": baseline["mean_row_rel_d_err"] - metrics["mean_row_rel_d_err"],
                                    }
                                )

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(out_dir / "stage2_v2_metrics.csv", index=False)
    JsonlWriter(out_dir / "stage2_v2_metrics.jsonl").write_all(rows)

    numeric_cols = [
        "rel_frob", "row_mean_l2", "max_row_l2", "rel_d_err", "mean_row_rel_d_err",
        "rel_out_frob", "row_mean_out_l2", "max_row_out_l2", "mean_row_cosine",
        "alpha_full", "alpha_tail", "prefix_mass", "sink_score_mean",
        "output_gain_vs_approx_all", "denom_gain_vs_approx_all",
    ]
    group_cols = ["n", "layer_idx", "head_idx", "method", "selection_type", "s", "m"]
    agg_spec = {f"{col}_mean": (col, "mean") for col in numeric_cols}
    agg_spec.update({f"{col}_std": (col, "std") for col in numeric_cols})
    agg_spec["num_trials"] = ("pack_id", "count")
    summary = metrics_df.groupby(group_cols, as_index=False).agg(**agg_spec)
    summary.to_csv(out_dir / "stage2_v2_summary.csv", index=False)

    best_configs = summary[summary["method"] != "approx_all"].sort_values("rel_out_frob_mean").groupby(["n", "layer_idx", "head_idx"], as_index=False).first()
    best_configs.to_csv(out_dir / "stage2_v2_best_configs.csv", index=False)

    corr_rows: List[Dict] = []
    for n, subdf in summary[summary["method"] != "approx_all"].groupby("n"):
        alpha_corr = subdf["alpha_tail_mean"].corr(subdf["rel_out_frob_mean"])
        prefix_out_corr = subdf["prefix_mass_mean"].corr(subdf["output_gain_vs_approx_all_mean"])
        prefix_den_corr = subdf["prefix_mass_mean"].corr(subdf["denom_gain_vs_approx_all_mean"])
        corr_rows.append(
            {
                "n": n,
                "alpha_tail_to_output_error_corr": alpha_corr,
                "prefix_mass_to_output_gain_corr": prefix_out_corr,
                "prefix_mass_to_denom_gain_corr": prefix_den_corr,
            }
        )
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(out_dir / "stage2_v2_correlations.csv", index=False)

    plot_output_rel_frob_vs_m(summary, plots_dir / "01_output_rel_frob_vs_m.png")
    plot_probability_rel_frob_vs_m(summary, plots_dir / "02_probability_rel_frob_vs_m.png")
    plot_output_rel_frob_vs_s(summary, fixed_m=config["stage2_v2"]["plot_fixed_m"], path=plots_dir / "03_output_rel_frob_vs_s.png")
    plot_denominator_error_vs_s(summary, plots_dir / "04_denominator_error_vs_s.png")
    plot_selection_comparison_output(summary, fixed_m=config["stage2_v2"]["plot_fixed_m"], path=plots_dir / "05_prefix_random_oracle_output_error.png")
    plot_best_s_heatmap(summary, fixed_m=config["stage2_v2"]["plot_fixed_m"], path=plots_dir / "06_best_s_heatmap.png")
    plot_alpha_tail_vs_output_error(summary[summary["method"] != "approx_all"], plots_dir / "07_alpha_tail_vs_output_error.png")
    plot_prefix_mass_gain(summary[summary["method"] != "approx_all"], "output_gain_vs_approx_all_mean", "output gain vs approx_all", "prefix_mass vs output gain", plots_dir / "08_prefix_mass_vs_output_gain.png")
    plot_prefix_mass_gain(summary[summary["method"] != "approx_all"], "denom_gain_vs_approx_all_mean", "denominator gain vs approx_all", "prefix_mass vs denominator gain", plots_dir / "09_prefix_mass_vs_denom_gain.png")

    print(f"Wrote stage2_v2 outputs to {Path(out_dir).resolve()}")


if __name__ == "__main__":
    main()
