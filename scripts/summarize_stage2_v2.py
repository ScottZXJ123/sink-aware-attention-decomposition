from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage2-v2-dir", required=True)
    return parser.parse_args()



def main() -> None:
    args = parse_args()
    root = Path(args.stage2_v2_dir)
    summary = pd.read_csv(root / "stage2_v2_summary.csv")
    corr = pd.read_csv(root / "stage2_v2_correlations.csv")
    best = pd.read_csv(root / "stage2_v2_best_configs.csv")

    lines = ["# Stage2_v2 result summary", ""]
    lines.append("## Approx-all baseline vs sink-aware methods")
    lines.append("")
    baseline = summary[summary["method"] == "approx_all"].groupby("n", as_index=False)[["rel_out_frob_mean", "rel_frob_mean"]].mean()
    for row in baseline.itertuples(index=False):
        lines.append(f"- n={row.n}: approx_all mean rel_out_frob={row.rel_out_frob_mean:.4f}, mean rel_frob={row.rel_frob_mean:.4f}")

    lines.extend(["", "## Best sink-aware configs per n/layer/head", ""])
    for row in best.sort_values(["n", "layer_idx", "head_idx"]).itertuples(index=False):
        lines.append(
            f"- n={row.n}, layer={row.layer_idx}, head={row.head_idx}: {row.method} with s={row.s}, m={row.m}, rel_out_frob={row.rel_out_frob_mean:.4f}±{row.rel_out_frob_std:.4f}"
        )

    lines.extend(["", "## Structural correlations", ""])
    for row in corr.itertuples(index=False):
        lines.append(
            f"- n={row.n}: corr(alpha_tail, output_error)={row.alpha_tail_to_output_error_corr:.4f}, corr(prefix_mass, output_gain)={row.prefix_mass_to_output_gain_corr:.4f}, corr(prefix_mass, denom_gain)={row.prefix_mass_to_denom_gain_corr:.4f}"
        )

    out = root / "result_summary_v2.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
