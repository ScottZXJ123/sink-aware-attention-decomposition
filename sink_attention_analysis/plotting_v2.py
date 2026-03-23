from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .utils import ensure_dir


def _save(fig, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)



def plot_output_rel_frob_vs_m(df: pd.DataFrame, path: str | Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    axes = axes.flatten()
    for ax, (n, subdf) in zip(axes, sorted(df.groupby("n"))):
        grouped = subdf.groupby(["method", "m"], as_index=False)["rel_out_frob_mean"].mean()
        for method, method_df in grouped.groupby("method"):
            ax.plot(method_df["m"], method_df["rel_out_frob_mean"], marker="o", label=method)
        ax.set_title(f"n={n}")
        ax.set_xlabel("m")
        ax.set_ylabel("output rel_frob")
        ax.legend(fontsize=8)
    _save(fig, path)



def plot_probability_rel_frob_vs_m(df: pd.DataFrame, path: str | Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    axes = axes.flatten()
    for ax, (n, subdf) in zip(axes, sorted(df.groupby("n"))):
        grouped = subdf.groupby(["method", "m"], as_index=False)["rel_frob_mean"].mean()
        for method, method_df in grouped.groupby("method"):
            ax.plot(method_df["m"], method_df["rel_frob_mean"], marker="o", label=method)
        ax.set_title(f"n={n}")
        ax.set_xlabel("m")
        ax.set_ylabel("probability rel_frob")
        ax.legend(fontsize=8)
    _save(fig, path)



def plot_output_rel_frob_vs_s(df: pd.DataFrame, fixed_m: int, path: str | Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    axes = axes.flatten()
    data = df[df["m"] == fixed_m]
    for ax, (n, subdf) in zip(axes, sorted(data.groupby("n"))):
        grouped = subdf.groupby(["method", "s"], as_index=False)["rel_out_frob_mean"].mean()
        for method, method_df in grouped.groupby("method"):
            ax.plot(method_df["s"], method_df["rel_out_frob_mean"], marker="o", label=method)
        ax.set_title(f"n={n}, m={fixed_m}")
        ax.set_xlabel("s")
        ax.set_ylabel("output rel_frob")
        ax.legend(fontsize=8)
    _save(fig, path)



def plot_denominator_error_vs_s(df: pd.DataFrame, path: str | Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    axes = axes.flatten()
    for ax, (n, subdf) in zip(axes, sorted(df.groupby("n"))):
        grouped = subdf.groupby(["method", "s"], as_index=False)["mean_row_rel_d_err_mean"].mean()
        for method, method_df in grouped.groupby("method"):
            ax.plot(method_df["s"], method_df["mean_row_rel_d_err_mean"], marker="o", label=method)
        ax.set_title(f"n={n}")
        ax.set_xlabel("s")
        ax.set_ylabel("mean row rel_d_err")
        ax.legend(fontsize=8)
    _save(fig, path)



def plot_selection_comparison_output(df: pd.DataFrame, fixed_m: int, path: str | Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    axes = axes.flatten()
    data = df[(df["method"] != "approx_all") & (df["m"] == fixed_m)]
    for ax, (n, subdf) in zip(axes, sorted(data.groupby("n"))):
        grouped = subdf.groupby(["method", "s"], as_index=False)["rel_out_frob_mean"].mean()
        for method, method_df in grouped.groupby("method"):
            ax.plot(method_df["s"], method_df["rel_out_frob_mean"], marker="o", label=method)
        ax.set_title(f"n={n}, m={fixed_m}")
        ax.set_xlabel("s")
        ax.set_ylabel("output rel_frob")
        ax.legend(fontsize=8)
    _save(fig, path)



def plot_best_s_heatmap(df: pd.DataFrame, fixed_m: int, path: str | Path) -> None:
    subset = df[(df["m"] == fixed_m) & (df["method"] != "approx_all")]
    best = subset.sort_values("rel_out_frob_mean").groupby(["n", "layer_idx", "head_idx"], as_index=False).first()
    for n, subdf in best.groupby("n"):
        pivot = subdf.pivot(index="layer_idx", columns="head_idx", values="s")
        fig, ax = plt.subplots(figsize=(6, 4))
        im = ax.imshow(pivot.values, aspect="auto")
        ax.set_xticks(range(len(pivot.columns)), labels=list(pivot.columns))
        ax.set_yticks(range(len(pivot.index)), labels=list(pivot.index))
        ax.set_xlabel("head")
        ax.set_ylabel("layer")
        ax.set_title(f"Best s heatmap (n={n}, m={fixed_m})")
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                ax.text(j, i, int(pivot.values[i, j]), ha="center", va="center", color="white")
        fig.colorbar(im, ax=ax, shrink=0.8)
        save_path = Path(path)
        suffix = save_path.suffix
        stem = save_path.stem
        _save(fig, save_path.with_name(f"{stem}_n{n}{suffix}"))



def plot_alpha_tail_vs_output_error(df: pd.DataFrame, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(df["alpha_tail_mean"], df["rel_out_frob_mean"], alpha=0.6)
    ax.set_xlabel("Stage1 alpha_tail mean")
    ax.set_ylabel("Stage2 output rel_frob mean")
    ax.set_title("alpha_tail vs output error")
    _save(fig, path)



def plot_prefix_mass_gain(df: pd.DataFrame, gain_col: str, ylabel: str, title: str, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(df["prefix_mass_mean"], df[gain_col], alpha=0.6)
    ax.set_xlabel("Stage1 prefix_mass mean")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    _save(fig, path)
