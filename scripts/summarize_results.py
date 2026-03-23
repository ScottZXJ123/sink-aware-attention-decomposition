from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage1-dir", required=True)
    parser.add_argument("--stage2-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stage1 = pd.read_csv(Path(args.stage1_dir) / "stage1_summary.csv")
    stage2 = pd.read_csv(Path(args.stage2_dir) / "stage2_metrics.csv")

    best_prefix_mass = stage1.groupby("s", as_index=False)["prefix_mass"].mean().sort_values("prefix_mass", ascending=False).head(3)
    best_rel_frob = stage2.groupby(["method", "s", "m"], as_index=False)["rel_frob"].mean().sort_values("rel_frob").head(5)

    lines = ["# Auto-generated sink-aware summary", "", "## Stage 1", ""]
    for row in best_prefix_mass.itertuples(index=False):
        lines.append(f"- s={row.s}: mean prefix_mass={row.prefix_mass:.4f}")
    lines.extend(["", "## Stage 2", ""])
    for row in best_rel_frob.itertuples(index=False):
        lines.append(f"- {row.method}, s={row.s}, m={row.m}: mean rel_frob={row.rel_frob:.4f}")

    out_path = Path(args.stage2_dir) / "result_summary.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out_path)


if __name__ == "__main__":
    main()
