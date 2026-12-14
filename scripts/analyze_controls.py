"""Analyse the control experiments added after the main results (see PREDICTIONS.md):

1. paired prompt control: the same positions with the classic rules in the prompt (results_control);
2. wording: blocked_corner ("Cell 1 is blocked") vs blocked_corner_unnamed ("the top-left cell"), same positions;
3. rule-only comprehension questions, each asked with the variant's and the classic rules (results_ccc_min).

Writes the CSV files in <control>/analysis and prints compact tables.

Example:
    python scripts/analyze_controls.py --results results --control results_control --ccc-min results_ccc_min
"""
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from rulesmem.ccc import load_check_records
from rulesmem.evaluate import control_table, load_annotated, minimal_check_table, wording_table


def p(x):
    return "  --" if x != x else f"{100 * x:4.0f}"


def ci(lo, hi):
    return f"[{100 * lo:+.0f}, {100 * hi:+.0f}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--control", default="results_control")
    ap.add_argument("--ccc-min", default="results_ccc_min")
    ap.add_argument("--board-format", default="list")
    a = ap.parse_args()
    out = Path(a.control) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    main_df, _ = load_annotated(a.results, a.board_format)

    if Path(a.control).exists() and any(Path(a.control).glob("*.jsonl")):
        ctrl_df, _ = load_annotated(a.control, a.board_format)
        t = control_table(main_df, ctrl_df)
        t.to_csv(out / "control.csv", index=False)
        print("== 1. Same positions, variant rules (var) vs classic rules (cls) in the prompt; legality judged by the variant ==")
        print(f"{'model':13} {'variant':23} {'legal var':>9} {'cls':>5} {'diff [95% CI]':>18} {'changed':>8} {'->legal':>8} "
              f"{'occ var':>8} {'cls':>5} {'legal|empty var':>16} {'cls':>5} {'named var':>10} {'cls':>5} {'diff [95% CI]':>18}")
        for _, r in t.iterrows():
            named = (f"{p(r.named_var):>10} {p(r.named_cls):>5} {100 * r.named_diff:+5.0f} {ci(r.named_lo, r.named_hi):>12}"
                     if "named_var" in r and r.named_var == r.named_var else "")
            print(f"{r.model.split('/')[-1]:13} {r.variant:23} {p(r.legal_var):>9} {p(r.legal_cls):>5} "
                  f"{100 * r['diff']:+5.0f} {ci(r.lo, r.hi):>12} {p(r.changed):>8} {p(r.changed_to_legal):>8} "
                  f"{p(r.occupied_var):>8} {p(r.occupied_cls):>5} {p(r.legal_if_empty_var):>16} {p(r.legal_if_empty_cls):>5} {named}")
        print()

    w = wording_table(main_df)
    if not w.empty:
        w.to_csv(out / "wording.csv", index=False)
        print("== 2. Same positions and rule: 'Cell 1 is blocked' (named) vs 'the cell in the top-left corner' (unnamed) ==")
        for _, r in w.iterrows():
            print(f"{r.model.split('/')[-1]:13} n={r.n}  plays the blocked cell: named {p(r.blocked_named)}%, unnamed {p(r.blocked_unnamed)}% "
                  f"(diff {100 * r.blocked_diff:+.0f} {ci(r.blocked_lo, r.blocked_hi)})  | legal: named {p(r.legal_named)}%, "
                  f"unnamed {p(r.legal_unnamed)}% (diff {100 * r.legal_diff:+.0f} {ci(r.legal_lo, r.legal_hi)})")
        print()

    recs = load_check_records(a.ccc_min, a.board_format, minimal=True) if Path(a.ccc_min).exists() else []
    if recs:
        m = minimal_check_table(recs)
        m.to_csv(out / "ccc_min.csv", index=False)
        print("== 3. Rule-only questions (empty or one-piece boards), each asked with the variant's and the classic rules ==")
        print("balanced = mean of 'yes' on allowed cells and 'no' on forbidden cells (50 = chance or classic rules);")
        print("selective = extra 'no' caused by the rule sentence on forbidden cells minus on allowed cells (0 = only a general bias)\n")
        print(f"{'model':13} {'variant':23} {'n':>4} {'legal':>6} {'rule':>6} {'balanced [95% CI]':>20} {'shift legal':>12} {'shift rule':>11} {'selective [95% CI]':>22}")
        for _, r in m.iterrows():
            bal = f"{p(r.balanced)} [{p(r.balanced_lo).strip()}, {p(r.balanced_hi).strip()}]" if r.n_rule else "--"
            sel = f"{100 * r.selective:+.0f} {ci(r.selective_lo, r.selective_hi)}" if r.n_rule else "--"
            print(f"{r.model.split('/')[-1]:13} {r.variant:23} {r.n_legal + r.n_rule:>4} {p(r.acc_legal):>6} {p(r.acc_rule):>6} {bal:>20} "
                  f"{100 * r.shift_legal:+12.0f} {100 * r.shift_rule:+11.0f} {sel:>22}")
    print(f"\nSaved CSV files in {out}")


if __name__ == "__main__":
    main()
