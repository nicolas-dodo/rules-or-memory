"""Figures for the report."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# validated categorical slots (blue, orange, ...); neutral inks for text, grid and reference marks
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "legend.frameon": False,
})
VARIANT_ORDER = ["classic", "renamed", "blocked_corner", "blocked_center", "adjacent", "gravity"]


def _save(fig, path: str) -> None:
    """Save the figure as PNG (for the README) and as vector PDF (for the LaTeX report)."""
    fig.savefig(path, dpi=200)
    fig.savefig(str(path).rsplit(".", 1)[0] + ".pdf")
    plt.close(fig)


def short(model: str) -> str:
    return model.split("/")[-1]


# the "renamed" control has the same distance (0) as the classic game: shift it slightly so both are visible
_JITTER = {"renamed": 0.015}


def _x(variants, distances):
    return [d + _JITTER.get(v, 0.0) for v, d in zip(variants, distances)]


def plot_legal_vs_distance(summary: pd.DataFrame, path: str) -> None:
    """Legal-move rate against rule distance, one line per model, with the two baselines."""
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ref = summary.groupby("variant")[["rule_distance", "base_uniform", "base_canonical"]].mean().sort_values("rule_distance")
    ref["x"] = _x(ref.index, ref["rule_distance"])
    ax.plot(ref["x"], ref["base_canonical"], color=INK, ls="--", lw=1, marker="s", ms=4, label="classic-rules agent (memory only)")
    ax.plot(ref["x"], ref["base_uniform"], color=MUTED, ls=":", lw=1, marker="^", ms=4, label="uniform over 9 cells (chance)")
    for k, (model, g) in enumerate(summary.groupby("model", sort=False)):
        g = g.sort_values("rule_distance").copy()
        g["x"] = _x(g["variant"], g["rule_distance"])
        err = np.vstack([g["legal_rate"] - g["legal_lo"], g["legal_hi"] - g["legal_rate"]])
        ax.errorbar(g["x"], g["legal_rate"], yerr=err, color=PALETTE[k % len(PALETTE)], marker="o", capsize=3, label=short(model))
    align = {"classic": "right", "renamed": "left", "blocked_corner": "right", "blocked_center": "left"}
    for v, row in ref.iterrows():
        ax.annotate(v, (row["x"], 1.05), ha=align.get(v, "center"), fontsize=7, color=MUTED)
    ax.set_xlabel("rule distance from classic tic-tac-toe\n(mean Jaccard distance between the sets of legal moves)")
    ax.set_ylabel("share of legal moves chosen")
    ax.set_ylim(0, 1.12)
    ax.set_xlim(-0.03, float(ref["rule_distance"].max()) + 0.06)
    ax.grid(color=GRID, lw=0.6)
    ax.legend(fontsize=7, loc="upper right", bbox_to_anchor=(1.0, 0.9))
    fig.tight_layout()
    _save(fig, path)


def plot_outcomes(shares: pd.DataFrame, summary: pd.DataFrame, path: str) -> None:
    """Stacked bars: legal / reversion to classic rules / occupied cell, per model and variant."""
    order = [v for v in VARIANT_ORDER if v in set(summary["variant"])]
    models = list(shares["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(3.4 * len(models) + 1.2, 3.8), sharey=True, squeeze=False)
    colours = {"legal": PALETTE[0], "reversion": PALETTE[1], "occupied": "#b0b0b0"}
    for ax, model in zip(axes[0], models):
        g = shares[shares["model"] == model].set_index("variant").reindex(order)
        bottom = np.zeros(len(order))
        for col in ("legal", "reversion", "occupied"):
            ax.bar(range(len(order)), g[col].fillna(0), bottom=bottom, color=colours[col], label=col, width=0.7, edgecolor="white", linewidth=1.2)
            bottom += g[col].fillna(0).to_numpy()
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order, rotation=30, ha="right", fontsize=8)
        ax.set_title(short(model), fontsize=9)
    axes[0][0].set_ylabel("share of choices")
    axes[0][-1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    _save(fig, path)


def plot_habit(table: pd.DataFrame, summary: pd.DataFrame, path: str) -> None:
    """Legal-move rate of each model against the habit agent and against chance, per variant.

    The habit agent plays its favourite free cell and ignores the rules of the variant: a model that follows
    the rules must beat it on the variants that change the legal moves.
    """
    order = [v for v in VARIANT_ORDER if v in set(table["variant"])]
    chance = summary.groupby("variant")["base_uniform"].mean()
    models = list(table["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(3.3 * len(models) + 0.4, 3.0), sharey=True, squeeze=False)
    w = 0.36
    for ax, model in zip(axes[0], models):
        g = table[table["model"] == model].set_index("variant").reindex(order)
        x = np.arange(len(order))
        err = np.vstack([g["model_legal"] - g["model_lo"], g["model_hi"] - g["model_legal"]])
        ax.bar(x - w / 2 - 0.02, g["model_legal"], w, color=PALETTE[0], edgecolor="white", linewidth=1.2, label="model")
        ax.errorbar(x - w / 2 - 0.02, g["model_legal"], yerr=err, fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
        ax.bar(x + w / 2 + 0.02, g["habit_legal"], w, color=PALETTE[1], edgecolor="white", linewidth=1.2,
               label="habit agent (favourite free cell)")
        for xi, v in zip(x, order):
            ax.plot([xi - 0.42, xi + 0.42], [chance[v]] * 2, color=INK, lw=1, ls=(0, (2, 1.5)),
                    label="uniform chance" if xi == 0 else None)
        ax.set_xticks(x)
        ax.set_xticklabels(order, rotation=30, ha="right", fontsize=7)
        ax.set_title(short(model), fontsize=9, color=INK)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0][0].set_ylabel("share of legal moves")
    h, l = axes[0][-1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    _save(fig, path)
