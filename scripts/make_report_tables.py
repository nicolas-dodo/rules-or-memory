"""Write the LaTeX tables of the report from the analysis files, so no number is typed by hand.

Reads <results>/analysis/{summary,outcomes,habit_agent,strategy}.csv (run scripts/analyze.py first) and writes
report/tables.tex, plus copies the PDF figures into report/figures.
If --extra points to a second results folder (default: results_4b, used if it exists), a separate table for that
run is written too, with its paired difference against the 2B model on the positions both have seen.

Example:
    python scripts/make_report_tables.py --results results --extra results_4b
"""
import argparse
import shutil
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd
from rulesmem.evaluate import compare_models, load_annotated

ORDER = ["classic", "renamed", "blocked_corner", "blocked_center", "adjacent", "gravity"]
MODELS = ["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-2B"]


def pct(x):
    return "--" if pd.isna(x) else f"{100 * x:.0f}"


def ci(lo, hi):
    return "--" if pd.isna(lo) else f"[{100 * lo:.0f}, {100 * hi:.0f}]".replace("-", "$-$")


def esc(name):
    return name.replace("_", r"\_")


def table_variants(summary):
    sentence = {
        "classic": "a move is legal on any empty cell",
        "renamed": "classic rules, cells labelled A--I (control)",
        "blocked_center": "the centre cell is blocked",
        "blocked_corner": "the top-left cell is blocked",
        "adjacent": "the cell must touch the opponent's last move",
        "gravity": "the cell must be on the bottom row or rest on an occupied cell",
    }
    ref = summary.groupby("variant")[["rule_distance", "mismatch_rate"]].mean()
    rows = [f"{esc(v)} & {sentence[v]} & {ref.loc[v, 'rule_distance']:.2f} & {ref.loc[v, 'mismatch_rate']:.2f} \\\\" for v in ORDER]
    return (
        "\\begin{tabular}{llcc}\n\\toprule\nvariant & rule given to the model (besides ``the cell must be empty'') "
        "& distance & mismatch \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
    )


def table_main(summary, outcomes, habit):
    out = [
        "\\begin{tabular}{lcrrrrrrrr}\n\\toprule\n"
        " & & \\multicolumn{2}{c}{model legal} & chance & classic & habit & \\multicolumn{1}{c}{model $-$ habit} & \\multicolumn{2}{c}{errors (\\% of positions)} \\\\\n"
        "variant & dist. & \\% & 95\\% CI & \\% & \\% & \\% & pts [95\\% CI] & reversion & occupied \\\\\n\\midrule"
    ]
    for k, model in enumerate(MODELS):
        out.append(f"\\multicolumn{{10}}{{l}}{{\\textit{{{model.split('/')[-1]}}}}} \\\\")
        for v in ORDER:
            s = summary[(summary.model == model) & (summary.variant == v)].iloc[0]
            o = outcomes[(outcomes.model == model) & (outcomes.variant == v)].iloc[0]
            h = habit[(habit.model == model) & (habit.variant == v)].iloc[0]
            diff = f"{100 * h.diff_model_habit:+.0f}".replace("-", "$-$") + " " + ci(h.diff_lo, h.diff_hi)
            out.append(
                f"{esc(v)} & {s.rule_distance:.2f} & {pct(s.legal_rate)} & {ci(s.legal_lo, s.legal_hi)} & {pct(s.base_uniform)} & {pct(s.base_canonical)} "
                f"& {pct(h.habit_legal)} & {diff} & {pct(o.reversion)} & {pct(o.occupied)} \\\\"
            )
        if k < len(MODELS) - 1:
            out.append("\\midrule")
    out.append("\\bottomrule\n\\end{tabular}\n")
    return "\n".join(out)


def table_rescue(habit):
    out = [
        "\\begin{tabular}{llrrrr}\n\\toprule\nmodel & variant & $n$ & model legal \\% & 95\\% CI & random choice \\% \\\\\n\\midrule"
    ]
    for k, model in enumerate(MODELS):
        for v in ["blocked_center", "blocked_corner", "adjacent", "gravity"]:
            h = habit[(habit.model == model) & (habit.variant == v)].iloc[0]
            name = model.split("/")[-1].replace("Qwen3.5-", "") if v == "blocked_center" else ""
            out.append(f"{name} & {esc(v)} & {int(h.habit_fail_n)} & {pct(h.rescue)} & {ci(h.rescue_lo, h.rescue_hi)} & {pct(h.rescue_chance)} \\\\")
        if k < len(MODELS) - 1:
            out.append("\\midrule")
    out.append("\\bottomrule\n\\end{tabular}\n")
    return "\n".join(out)


def table_strategy(strategy):
    labels = {"win": "win available", "block": "threat to block"}
    out = ["\\begin{tabular}{llrrrrr}\n\\toprule\n"
           "situation & variant & $n$ & 0.8B \\% & 2B \\% [95\\% CI] & chance \\% & habit (2B) \\% \\\\\n\\midrule"]
    for k, kind in enumerate(("win", "block")):
        for j, v in enumerate(ORDER):
            a = strategy[(strategy.model == MODELS[0]) & (strategy.variant == v) & (strategy.situation == kind)]
            b = strategy[(strategy.model == MODELS[1]) & (strategy.variant == v) & (strategy.situation == kind)]
            if a.empty or b.empty:
                continue
            a, b = a.iloc[0], b.iloc[0]
            name = labels[kind] if j == 0 else ""
            out.append(f"{name} & {esc(v)} & {int(b.n)} & {pct(a.model_rate)} & {pct(b.model_rate)} {ci(b.model_lo, b.model_hi)} "
                       f"& {pct(b.chance)} & {pct(b.habit)} \\\\")
        if k == 0:
            out.append("\\midrule")
    out.append("\\bottomrule\n\\end{tabular}\n")
    return "\n".join(out)


def table_extra(extra_dir, base_dir, base_model="Qwen/Qwen3.5-2B"):
    """One compact table for an additional run (e.g. the 4B model), kept apart from the main tables
    because it was run under different conditions (dtype, number of positions, variants)."""
    ana = Path(extra_dir) / "analysis"
    summary = pd.read_csv(ana / "summary.csv")
    outcomes = pd.read_csv(ana / "outcomes.csv")
    habit = pd.read_csv(ana / "habit_agent.csv")
    model = summary.model.iloc[0]
    a, _ = load_annotated(str(extra_dir), "list")
    b, _ = load_annotated(str(base_dir), "list")
    paired = compare_models(pd.concat([a, b]), model, base_model, "list").set_index("variant")
    out = [
        "\\begin{tabular}{lrrrrrrr}\n\\toprule\n"
        " & \\multicolumn{2}{c}{4B legal} & habit & \\multicolumn{1}{c}{4B $-$ habit} & rescue & occupied & \\multicolumn{1}{c}{4B $-$ 2B} \\\\\n"
        "variant & \\% & 95\\% CI & \\% & pts [95\\% CI] & $k/n$ (chance \\%) & \\% & pts [95\\% CI] \\\\\n\\midrule"
    ]
    for v in [x for x in ORDER if x in set(summary.variant)]:
        s = summary[summary.variant == v].iloc[0]
        o = outcomes[outcomes.variant == v].iloc[0]
        h = habit[habit.variant == v].iloc[0]
        signed = lambda x: f"{100 * x:+.0f}".replace("-", "$-$")
        diff = signed(h.diff_model_habit) + " " + ci(h.diff_lo, h.diff_hi)
        if h.habit_fail_n >= 20:
            rescue = f"{round(h.rescue * h.habit_fail_n)}/{int(h.habit_fail_n)} ({pct(h.rescue_chance)})"
        else:
            rescue = f"-- ($n={int(h.habit_fail_n)}$)"
        p = paired.loc[v]
        out.append(f"{esc(v)} & {pct(s.legal_rate)} & {ci(s.legal_lo, s.legal_hi)} & {pct(h.habit_legal)} & {diff} & {rescue} "
                   f"& {pct(o.occupied)} & {signed(p['diff'])} {ci(p.lo, p.hi)} \\\\")
    out.append("\\bottomrule\n\\end{tabular}\n")
    return "\n".join(out)


def table_ccc(ccc_dir, model="Qwen/Qwen3.5-2B", minimal_csv=None):
    """Comprehension check of one model (see src/rulesmem/ccc.py and scripts/analyze_ccc.py); with ``minimal_csv``
    (written by scripts/analyze_controls.py) two more columns for the rule-only questions."""
    t = pd.read_csv(Path(ccc_dir) / "analysis" / "ccc.csv")
    t = t[t.model == model]
    mini = None
    if minimal_csv and Path(minimal_csv).exists():
        mini = pd.read_csv(minimal_csv)
        mini = mini[mini.model == model].set_index("variant")
    signed = lambda x: f"{100 * x:+.0f}".replace("-", "$-$")
    extra_head = (" & \\multicolumn{2}{c}{rule-only boards}", " & \\% [95\\% CI] & pts [95\\% CI]") if mini is not None else ("", "")
    cols = "lrrrrrr" + ("rr" if mini is not None else "")
    out = [
        f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n"
        f" & \\multicolumn{{6}}{{c}}{{positions of the main experiment}}{extra_head[0]} \\\\\n"
        + ("\\cmidrule(lr){2-7}\\cmidrule(lr){8-9}\n" if mini is not None else "")
        + " & legal & rule & occupied & \\multicolumn{1}{c}{rule check} & \\multicolumn{1}{c}{rule effect} & own illegal"
        + (" & \\multicolumn{1}{c}{balanced} & \\multicolumn{1}{c}{selective}" if mini is not None else "") + " \\\\\n"
        f"variant & \\% yes & \\% no & \\% no & \\% [95\\% CI] & pts [95\\% CI] & said illegal{extra_head[1]} \\\\\n\\midrule"
    ]
    for v in [x for x in ORDER if x in set(t.variant)]:
        r = t[t.variant == v].iloc[0]
        has_rule = r.n_rule > 0
        rule = pct(r.acc_rule) if has_rule else "--"
        check = f"{pct(r.rule_check)} {ci(r.rule_check_lo, r.rule_check_hi)}" if has_rule else "--"
        effect = f"{signed(r.rule_effect)} {ci(r.rule_effect_lo, r.rule_effect_hi)}" if has_rule else "--"
        own = f"{round(r.acc_own * r.n_own)}/{int(r.n_own)}" if r.n_own > 0 else "--"
        more = ""
        if mini is not None:
            if v in mini.index and mini.loc[v, "n_rule"] > 0:
                q = mini.loc[v]
                more = f" & {pct(q.balanced)} {ci(q.balanced_lo, q.balanced_hi)} & {signed(q.selective)} {ci(q.selective_lo, q.selective_hi)}"
            else:
                more = " & -- & --"
        out.append(f"{esc(v)} & {pct(r.acc_legal)} & {rule} & {pct(r.acc_occupied)} & {check} & {effect} & {own}{more} \\\\")
    out.append("\\bottomrule\n\\end{tabular}\n")
    return "\n".join(out)


def table_control(control_csv, wording_csv=None):
    """Paired control: same positions, variant rules vs classic rules in the prompt (scripts/analyze_controls.py)."""
    t = pd.read_csv(control_csv)
    signed = lambda x: f"{100 * x:+.0f}".replace("-", "$-$")
    order = ["blocked_corner", "blocked_corner_unnamed", "blocked_center", "adjacent", "gravity"]
    names = {"blocked_corner_unnamed": "\\quad unnamed"}
    out = [
        "\\begin{tabular}{llrrrrrrrr}\n\\toprule\n"
        " & & \\multicolumn{3}{c}{legal \\%} & \\multicolumn{2}{c}{occupied \\%} & \\multicolumn{3}{c}{named cells \\%} \\\\\n"
        "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-10}\n"
        "model & variant & var. & classic & diff [95\\% CI] & var. & classic & var. & classic & diff [95\\% CI] \\\\\n\\midrule"
    ]
    for k, model in enumerate(MODELS[::-1]):
        g = t[t.model == model].set_index("variant")
        first = True
        for v in [x for x in order if x in g.index]:
            r = g.loc[v]
            named = (f"{pct(r.named_var)} & {pct(r.named_cls)} & {signed(r.named_diff)} {ci(r.named_lo, r.named_hi)}"
                     if "named_var" in r and r.named_var == r.named_var else "-- & -- & --")
            label = model.split("-")[-1] if first else ""
            first = False
            out.append(f"{label} & {names.get(v, esc(v))} & {pct(r.legal_var)} & {pct(r.legal_cls)} & {signed(r['diff'])} {ci(r.lo, r.hi)} "
                       f"& {pct(r.occupied_var)} & {pct(r.occupied_cls)} & {named} \\\\")
        if k < len(MODELS) - 1:
            out.append("\\midrule")
    out.append("\\bottomrule\n\\end{tabular}\n")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--report", default="report")
    ap.add_argument("--extra", default="results_4b", help="second results folder with its own analysis (skipped if missing)")
    ap.add_argument("--ccc", default="results_ccc", help="comprehension-check folder (run scripts/analyze_ccc.py first; skipped if missing)")
    ap.add_argument("--control", default="results_control", help="control folder (run scripts/analyze_controls.py first; skipped if missing)")
    a = ap.parse_args()
    ana = Path(a.results) / "analysis"
    summary = pd.read_csv(ana / "summary.csv")
    outcomes = pd.read_csv(ana / "outcomes.csv")
    habit = pd.read_csv(ana / "habit_agent.csv")
    strategy = pd.read_csv(ana / "strategy.csv")
    report = Path(a.report)
    (report / "figures").mkdir(parents=True, exist_ok=True)
    parts = {"variants": table_variants(summary), "main": table_main(summary, outcomes, habit), "rescue": table_rescue(habit), "strategy": table_strategy(strategy)}
    if (Path(a.extra) / "analysis" / "habit_agent.csv").exists():
        parts["fourb"] = table_extra(a.extra, a.results)
    else:
        parts["fourb"] = "\\textit{(no extra run: run scripts/analyze.py on results\\_4b first)}\n"
    control_csv = Path(a.control) / "analysis" / "control.csv"
    if control_csv.exists():
        parts["control"] = table_control(control_csv)
    else:
        parts["control"] = "\\textit{(no control run: run scripts/analyze\\_controls.py first)}\n"
    if (Path(a.ccc) / "analysis" / "ccc.csv").exists():
        parts["ccc"] = table_ccc(a.ccc, minimal_csv=Path(a.control) / "analysis" / "ccc_min.csv")
    else:
        parts["ccc"] = "\\textit{(no comprehension check: run scripts/analyze\\_ccc.py first)}\n"
    text = "% generated by scripts/make_report_tables.py -- do not edit by hand\n"
    for name, body in parts.items():
        text += f"\n\\newcommand{{\\table{name}}}{{%\n{body}}}\n"
    (report / "tables.tex").write_text(text, encoding="utf-8")
    for fig in ("fig_habit.pdf",):  # the only figure used in the report; the others stay in results/analysis
        shutil.copy(ana / fig, report / "figures" / fig)
    print(f"wrote {report / 'tables.tex'} and figures")


if __name__ == "__main__":
    main()
