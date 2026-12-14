"""Analyse the saved results: tables and figures.

Writes, in the output directory: summary.csv, summary.md, outcomes.csv,
model_comparison.csv, vs_classic.csv, habit_agent.csv, fig_habit, fig_legal_vs_distance and fig_outcomes (png and pdf).

Example:
    python scripts/analyze.py --results results --board-format list
"""
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from rulesmem.evaluate import compare_models, compare_to_classic, habit_table, load_annotated, strategy_table, load_records, outcome_shares, summarise
from rulesmem.plots import plot_habit, plot_legal_vs_distance, plot_outcomes

import pandas as pd


def to_markdown(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--board-format", default="list")
    ap.add_argument("--out", default=None, help="output directory (default: <results>/analysis)")
    a = ap.parse_args()

    out = Path(a.out or Path(a.results) / "analysis")
    out.mkdir(parents=True, exist_ok=True)
    df, positions = load_annotated(a.results, a.board_format)
    summary = summarise(df, positions)
    shares = outcome_shares(df)

    summary.to_csv(out / "summary.csv", index=False)
    shares.to_csv(out / "outcomes.csv", index=False)
    cols = ["model", "variant", "n", "rule_distance", "mismatch_rate", "legal_rate", "legal_lo", "legal_hi", "base_uniform", "base_canonical", "reversion_share", "label_mass"]
    (out / "summary.md").write_text(to_markdown(summary[cols]) + "\n", encoding="utf-8")

    models = list(df["model"].unique())
    if len(models) >= 2:
        parts = []
        for i in range(len(models)):
            for j in range(i + 1, len(models)):
                t = compare_models(df, models[j], models[i], a.board_format)
                t.insert(0, "comparison", f"{models[j]} - {models[i]}")
                parts.append(t)
        pd.concat(parts).to_csv(out / "model_comparison.csv", index=False)
    pd.concat([compare_to_classic(df, m, a.board_format).assign(model=m) for m in models]).to_csv(out / "vs_classic.csv", index=False)

    habit = habit_table(load_records(a.results), a.board_format)
    habit.to_csv(out / "habit_agent.csv", index=False)
    strategy_table(load_records(a.results), a.board_format).to_csv(out / "strategy.csv", index=False)
    plot_habit(habit, summary, str(out / "fig_habit.png"))
    plot_legal_vs_distance(summary, str(out / "fig_legal_vs_distance.png"))
    plot_outcomes(shares, summary, str(out / "fig_outcomes.png"))
    print(to_markdown(summary[cols]))
    print(f"\nSaved tables and figures in {out}")


if __name__ == "__main__":
    main()
