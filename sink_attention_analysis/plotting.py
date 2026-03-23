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


def plot_col_curve(df: pd.DataFrame, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    grouped = df.groupby("column_index", as_index=False)["col_l2_sq"].mean()
    ax.plot(grouped["column_index"], grouped["col_l2_sq"], linewidth=1.5)
    ax.set_xlabel("Column index")
    ax.set_ylabel("Average ||P[:, j]||^2")
    ax.set_title("Average column L2 norm squared")
    _save(fig, path)


def plot_curve_by_s(df: pd.DataFrame, value_col: str, ylabel: str, title: str, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    grouped = df.groupby("s", as_index=False)[value_col].mean()
    ax.plot(grouped["s"], grouped[value_col], marker="o")
    ax.set_xlabel("s")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    _save(fig, path)


def plot_selection_comparison(df: pd.DataFrame, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    grouped = df.groupby(["selection", "s"], as_index=False)["score"].mean()
    for selection, subdf in grouped.groupby("selection"):
        ax.plot(subdf["s"], subdf["score"], marker="o", label=selection)
    ax.set_xlabel("s")
    ax.set_ylabel("Mean selected column score")
    ax.set_title("Prefix vs random vs oracle sink selection")
    ax.legend()
    _save(fig, path)


def plot_rel_frob_vs_m(df: pd.DataFrame, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    grouped = df.groupby(["s", "m"], as_index=False)["rel_frob"].mean()
    for s, subdf in grouped.groupby("s"):
        ax.plot(subdf["m"], subdf["rel_frob"], marker="o", label=f"s={s}")
    ax.set_xlabel("m")
    ax.set_ylabel("rel_frob")
    ax.set_title("rel_frob vs m")
    ax.legend(ncol=2)
    _save(fig, path)


def plot_rel_frob_vs_s(df: pd.DataFrame, fixed_m: int, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    filtered = df[df["m"] == fixed_m]
    grouped = filtered.groupby("s", as_index=False)["rel_frob"].mean()
    ax.plot(grouped["s"], grouped["rel_frob"], marker="o")
    ax.set_xlabel("s")
    ax.set_ylabel("rel_frob")
    ax.set_title(f"rel_frob vs s (m={fixed_m})")
    _save(fig, path)


def plot_denominator_error(df: pd.DataFrame, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    grouped = df.groupby("s", as_index=False)["mean_row_rel_d_err"].mean()
    ax.plot(grouped["s"], grouped["mean_row_rel_d_err"], marker="o")
    ax.set_xlabel("s")
    ax.set_ylabel("mean_row_rel_d_err")
    ax.set_title("Denominator error vs s")
    _save(fig, path)
