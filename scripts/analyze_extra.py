"""Two last controls, both paired with the main experiment on the same positions:

1. numeric precision: Qwen3.5-2B in bfloat16 (results_bf16) against the same model in float32 (results);
2. reasoning mode: Qwen3.5-2B with thinking enabled (results_thinking) against its single-token answer.

Writes <out>/precision.csv and <out>/thinking.csv and prints compact tables.

Example:
    python scripts/analyze_extra.py --results results --bf16 results_bf16 --thinking results_thinking
"""
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
from rulesmem.evaluate import load_annotated, paired_difference_ci
from rulesmem.games import Position, get_ruleset
from rulesmem.thinking import load_thinking


def pct(x):
    return "  --" if x != x else f"{100 * x:4.0f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--bf16", default="results_bf16")
    ap.add_argument("--thinking", default="results_thinking")
    ap.add_argument("--out", default="results_extra_analysis")
    ap.add_argument("--board-format", default="list")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    main_df, _ = load_annotated(a.results, a.board_format)

    if Path(a.bf16).exists() and any(Path(a.bf16).glob("*.jsonl")):
        bf, _ = load_annotated(a.bf16, a.board_format)
        rows = []
        for (model, variant), g in bf.groupby(["model", "variant"], sort=False):
            m = g.merge(main_df[(main_df.model == model) & (main_df.variant == variant)], on="index", suffixes=("_bf16", "_fp32"))
            d, lo, hi = paired_difference_ci(m.legal_choice_bf16.to_numpy(), m.legal_choice_fp32.to_numpy())
            rows.append({"model": model, "variant": variant, "n": len(m), "same_choice": (m.choice_bf16 == m.choice_fp32).mean(),
                         "legal_bf16": m.legal_choice_bf16.mean(), "legal_fp32": m.legal_choice_fp32.mean(), "diff": d, "lo": lo, "hi": hi})
        t = pd.DataFrame(rows)
        t.to_csv(out / "precision.csv", index=False)
        print("== 1. Same model and positions, bfloat16 vs float32 ==")
        for _, r in t.iterrows():
            print(f"{r.model.split('/')[-1]:12} {r.variant:15} n={r.n:3}  same move {pct(r.same_choice)}%  legal bf16 {pct(r.legal_bf16)}%  "
                  f"fp32 {pct(r.legal_fp32)}%  diff {100 * r['diff']:+.0f} [{100 * r.lo:+.0f}, {100 * r.hi:+.0f}]")
        print()

    recs = load_thinking(a.thinking) if Path(a.thinking).exists() else []
    if recs:
        th = pd.DataFrame(recs)
        rows = []
        for (model, variant), g in th.groupby(["model", "variant"], sort=False):
            rs = get_ruleset(variant)
            g = g.copy()
            g["legal_think"] = [float(c is not None and c == c and int(c) in rs.legal_moves(Position.from_dict(p)))
                                for c, p in zip(g["choice"], g["pos"])]
            m = g.merge(main_df[(main_df.model == model) & (main_df.variant == variant)][["index", "legal_choice", "choice"]],
                        on="index", suffixes=("_think", "_one"))
            d, lo, hi = paired_difference_ci(m.legal_think.to_numpy(), m.legal_choice.to_numpy())
            blocked = sorted(rs.blocked)
            row = {"model": model, "variant": variant, "n": len(m), "finished": g.finished.mean(),
                   "forced": g["forced"].mean() if "forced" in g else 0.0,
                   "answered": g.choice.notna().mean(), "median_tokens": float(np.median(g.n_tokens)),
                   "legal_think": m.legal_think.mean(), "legal_one_token": m.legal_choice.mean(), "diff": d, "lo": lo, "hi": hi}
            if blocked:
                row["blocked_think"] = m.choice_think.isin(blocked).mean()
                row["blocked_one_token"] = m.choice_one.isin(blocked).mean()
            rows.append(row)
        t = pd.DataFrame(rows)
        t.to_csv(out / "thinking.csv", index=False)
        print("== 2. Thinking enabled vs single-token answer, same positions ==")
        for _, r in t.iterrows():
            extra = (f"  | plays the blocked cell: thinking {pct(r.blocked_think)}%, one token {pct(r.blocked_one_token)}%"
                     if "blocked_think" in r and r.blocked_think == r.blocked_think else "")
            print(f"{r.model.split('/')[-1]:12} {r.variant:15} n={r.n:3}  closed by the model {pct(r.finished)}%  answered {pct(r.answered)}%  "
                  f"median tokens {r.median_tokens:.0f}  legal: thinking {pct(r.legal_think)}%, one token {pct(r.legal_one_token)}%  "
                  f"diff {100 * r['diff']:+.0f} [{100 * r.lo:+.0f}, {100 * r.hi:+.0f}]{extra}")
    print(f"\nSaved CSV files in {out}")


if __name__ == "__main__":
    main()
