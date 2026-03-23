from __future__ import annotations

import argparse
from typing import Dict, List

import pandas as pd
import torch
from tqdm import tqdm

from sink_attention_analysis.config import load_config
from sink_attention_analysis.data import load_text_samples
from sink_attention_analysis.metrics import approx_all, approximation_metrics, exact_sink_approx, stable_causal_attention
from sink_attention_analysis.modeling import HookedCausalLM
from sink_attention_analysis.plotting import plot_denominator_error, plot_rel_frob_vs_m, plot_rel_frob_vs_s
from sink_attention_analysis.utils import JsonlWriter, ensure_dir, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    set_seed(config["seed"])
    out_dir = ensure_dir(config["output_dir"])
    texts = load_text_samples(**config["dataset"])
    model = HookedCausalLM(config["model"]["name"], config["device"], config["model"]["dtype"])
    records = model.collect_qkv(texts, [config["stage2"]["layer"]], max_length=max(config["stage2"]["n_values"]))
    stage2_rows: List[Dict] = []

    for record in tqdm(records, desc="stage2"):
        head_idx = config["stage2"]["head"]
        q = record.q[head_idx]
        k = record.k[head_idx]
        for n in config["stage2"]["n_values"]:
            if q.shape[0] < n:
                continue
            artifacts = stable_causal_attention(q[:n], k[:n], compute_dtype=torch.float32)
            true_d = artifacts.d
            for m in config["stage2"]["m_values"]:
                a_hat_all, p_hat_all = approx_all(artifacts.a, m=m, seed=config["seed"] + n + m)
                metrics_all = approximation_metrics(artifacts.p, p_hat_all, true_d, a_hat_all.sum(dim=-1))
                stage2_rows.append({
                    "sample_id": record.sample_id,
                    "layer_idx": record.layer_idx,
                    "head_idx": head_idx,
                    "method": "approx_all",
                    "s": 0,
                    "m": m,
                    "n": n,
                    **metrics_all,
                })
                for s in config["stage2"]["s_values"]:
                    a_hat, p_hat = exact_sink_approx(artifacts.a, s=s, m=m, seed=config["seed"] + n + m + s)
                    metrics = approximation_metrics(artifacts.p, p_hat, true_d, a_hat.sum(dim=-1))
                    stage2_rows.append({
                        "sample_id": record.sample_id,
                        "layer_idx": record.layer_idx,
                        "head_idx": head_idx,
                        "method": "exact_sink_approx_tail",
                        "s": s,
                        "m": m,
                        "n": n,
                        **metrics,
                    })

    stage2_df = pd.DataFrame(stage2_rows)
    stage2_df.to_csv(out_dir / "stage2_metrics.csv", index=False)
    JsonlWriter(out_dir / "stage2_metrics.jsonl").write_all(stage2_rows)
    plot_rel_frob_vs_m(stage2_df[stage2_df["method"] == "exact_sink_approx_tail"], out_dir / "plots" / "05_rel_frob_vs_m.png")
    fixed_m = config["stage2"]["plot_fixed_m"]
    plot_rel_frob_vs_s(stage2_df[stage2_df["method"] == "exact_sink_approx_tail"], fixed_m, out_dir / "plots" / "06_rel_frob_vs_s.png")
    plot_denominator_error(stage2_df[stage2_df["method"] == "exact_sink_approx_tail"], out_dir / "plots" / "07_denominator_error_vs_s.png")

    summary = stage2_df.groupby(["method", "s", "m"], as_index=False)[["rel_frob", "mean_row_rel_d_err"]].mean()
    summary.to_csv(out_dir / "stage2_summary.csv", index=False)
    print(f"Wrote stage 2 outputs to {out_dir}")


if __name__ == "__main__":
    main()
