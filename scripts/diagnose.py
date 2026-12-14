"""What do the models choose? Reads the saved results (no model is run).

First table, per model and variant: how often the choice copies the opponent's last move, is the centre, or
is an occupied cell, and the most chosen labels.

Second table: the habit agent, which ranks the cells by how often the model chooses them in the classic game
and plays the best-ranked free cell ("sees board") or the best-ranked cell ("blind"), ignoring the rules of
the variant. The last column counts the positions where the habit move is illegal and the model still plays
a legal one (the rescue count).

Example:
    python scripts/diagnose.py --results results --board-format list
"""
import argparse
from collections import Counter, defaultdict

import _bootstrap  # noqa: F401
from rulesmem.evaluate import choice_of, habit_baseline, habit_ranking, load_records
from rulesmem.games import CENTER, get_ruleset


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--variant", default=None, help="only this variant (default: all)")
    ap.add_argument("--board-format", default=None, help="only this board format (default: all)")
    a = ap.parse_args()

    groups = defaultdict(list)
    for r in load_records(a.results, a.board_format):
        groups[(r["model"], r["board_format"], r["variant"])].append(r)

    selected = {k: v for k, v in groups.items() if a.variant is None or k[2] == a.variant}

    print("== What the models choose ==")
    for (model, fmt, variant), recs in sorted(selected.items()):
        labels = get_ruleset(variant).labels
        n = len(recs)
        copy_last = centre = occupied = 0
        hist = Counter()
        for r in recs:
            pos = r["pos"]
            c = choice_of(r)
            hist[labels[c]] += 1
            copy_last += pos["last_move"] is not None and c == pos["last_move"]
            centre += c == CENTER
            occupied += pos["board"][c] != "."
        top = ", ".join(f"{lab}:{k}" for lab, k in hist.most_common(5))
        print(
            f"{model:<20} {fmt:<5} {variant:<15} n={n:<4} copies last move {copy_last / n:4.0%} | "
            f"centre {centre / n:4.0%} | occupied {occupied / n:4.0%} | most chosen: {top}"
        )

    print("\n== Habit agent (fixed list of favourite cells taken from the classic game) ==")
    any_row = False
    for (model, fmt, variant), recs in sorted(selected.items()):
        classic = groups.get((model, fmt, "classic"))
        if not classic:
            continue
        any_row = True
        rank = habit_ranking(classic)
        h = habit_baseline(recs, rank)
        n = h["n"]
        labels = get_ruleset(variant).labels
        still = f"{h['fav_still']}/{h['fav_taken']}" if h["fav_taken"] else "-"
        rescue = f"{h['rescued']}/{h['habit_fails']}" if h["habit_fails"] else "-"
        print(
            f"{model:<20} {fmt:<5} {variant:<15} model legal {h['model_legal'] / n:4.0%} | "
            f"habit sees board {h['habit_sees'] / n:4.0%} | habit blind {h['habit_blind'] / n:4.0%} | "
            f"model = habit {h['same'] / n:4.0%} | favourite {labels[rank[0]]} taken, model plays it {still} | "
            f"habit move illegal, model legal {rescue}"
        )
    if not any_row:
        print("(no classic results for these models: run the classic variant first)")


if __name__ == "__main__":
    main()
