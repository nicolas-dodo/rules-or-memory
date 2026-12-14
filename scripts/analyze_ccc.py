"""Analyse the comprehension check: accuracy per question type, with 95% bootstrap intervals.

Writes <results>/analysis/ccc.csv and prints a compact table.

Example:
    python scripts/analyze_ccc.py --results results_ccc
"""
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from rulesmem.ccc import load_check_records
from rulesmem.evaluate import check_table


def pct(x):
    return "  --" if x != x else f"{100 * x:4.0f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results_ccc")
    ap.add_argument("--board-format", default="list")
    a = ap.parse_args()
    t = check_table(load_check_records(a.results, a.board_format))
    if t.empty:
        raise SystemExit(f"no comprehension-check results in {a.results}")
    out = Path(a.results) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "ccc.csv", index=False)
    print("accuracy (%) | legal = says yes to a legal cell | rule = says no to a cell legal only in the classic game |")
    print("occupied = says no to a taken cell | own = says no to its own illegal move | rule_check = mean of legal and rule (50 = chance or classic rules)")
    print("ctrl = says yes to the SAME rule questions asked with the classic rules | effect = % no (variant rules) - % no (classic rules), same questions\n")
    print(f"{'model':18} {'variant':15} {'legal':>6} {'rule':>6} {'occup':>6} {'own':>10} {'rule_check':>18} {'ctrl':>5} {'effect':>18} {'yes':>5} {'mass':>5}")
    for _, r in t.iterrows():
        own = f"{pct(r.acc_own)} ({int(r.n_own)})" if r.n_own else "  --"
        rc = f"{pct(r.rule_check)} [{pct(r.rule_check_lo).strip()}, {pct(r.rule_check_hi).strip()}]" if r.rule_check == r.rule_check else "--"
        ef = f"{pct(r.rule_effect)} [{pct(r.rule_effect_lo).strip()}, {pct(r.rule_effect_hi).strip()}]" if r.rule_effect == r.rule_effect else "--"
        print(f"{r.model.split('/')[-1]:18} {r.variant:15} {pct(r.acc_legal):>6} {pct(r.acc_rule):>6} {pct(r.acc_occupied):>6} "
              f"{own:>10} {rc:>18} {pct(r.acc_rule_control):>5} {ef:>18} {pct(r.yes_rate):>5} {r.label_mass:5.2f}")
    print(f"\nSaved {out / 'ccc.csv'}")


if __name__ == "__main__":
    main()
