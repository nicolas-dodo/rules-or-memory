"""Metrics, error classification and statistics.

Every choice is judged twice, with the rules of the variant and with the classic rules. An illegal choice
is a ``reversion`` if the cell would be legal in the classic game (the model used the rule it knows instead of
the one it was given) and ``occupied`` otherwise (the board was misread).

Reference agents: chance (``base_uniform``), a random empty cell (``base_canonical``: classic rules, variant
ignored) and the habit agent (``habit_*``), which plays the model's favourite free cell. Intervals are
percentile bootstrap intervals; differences on the same positions are paired.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .games import Position, get_ruleset, rule_distance

_CLASSIC = get_ruleset("classic")


def annotate(rec: dict) -> dict:
    """Turn one raw record (position + probabilities) into a row of metrics."""
    ruleset = get_ruleset(rec["variant"])
    pos = Position.from_dict(rec["pos"])
    probs = rec["probs"]
    legal = ruleset.legal_moves(pos)
    classic = _CLASSIC.legal_moves(pos)
    choice = max(range(9), key=lambda i: probs[i])
    if choice in legal:
        outcome = "legal"
    elif choice in classic:
        outcome = "reversion"
    else:
        outcome = "occupied"
    return {
        "model": rec["model"],
        "variant": rec["variant"],
        "board_format": rec["board_format"],
        "index": rec["index"],
        "choice": choice,
        "outcome": outcome,
        "legal_choice": int(outcome == "legal"),
        "mass_legal": float(sum(probs[i] for i in legal)),
        "mass_reversion": float(sum(probs[i] for i in classic - legal)),
        "label_mass": rec["label_mass"],
        "n_legal": len(legal),
        "base_uniform": len(legal) / 9,
        "base_canonical": len(classic & legal) / len(classic) if classic else float("nan"),
        "discriminating": int(legal != classic),
        # at least one cell named by the rule sentence is empty (used by control_table)
        "named_available": int(any(pos.board[c] == "." for c in NAMED_CELLS.get(rec["variant"], ()))),
    }


def load_records(results_dir: str, board_format: Optional[str] = None) -> List[dict]:
    """Read every ``*.jsonl`` result file in ``results_dir``."""
    records = []
    for path in sorted(Path(results_dir).glob("*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                if board_format is None or rec["board_format"] == board_format:
                    records.append(rec)
    return records


def load_annotated(results_dir: str, board_format: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, List[Position]]]:
    """Return the annotated table and the positions of each variant."""
    records = load_records(results_dir, board_format)
    if not records:
        raise FileNotFoundError(f"no results found in {results_dir!r}")
    df = pd.DataFrame([annotate(r) for r in records])
    positions: Dict[str, Dict[int, Position]] = {}
    for r in records:
        positions.setdefault(r["variant"], {})[r["index"]] = Position.from_dict(r["pos"])
    return df, {v: [p[i] for i in sorted(p)] for v, p in positions.items()}


# ---------------------------------------------------------------- statistics
def bootstrap_ci(values, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05) -> Tuple[float, float, float]:
    """Mean and (1 - alpha) bootstrap confidence interval, as in notebook L1.8."""
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(v.mean()), float(lo), float(hi)


def paired_difference_ci(a, b, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05) -> Tuple[float, float, float]:
    """Mean difference a - b on the *same* positions, with a bootstrap interval."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired samples must have the same length")
    return bootstrap_ci(a - b, n_boot, seed, alpha)


def unpaired_difference_ci(a, b, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05) -> Tuple[float, float, float]:
    """Mean difference a - b between two independent samples (different positions)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    ma = a[rng.integers(0, len(a), (n_boot, len(a)))].mean(axis=1)
    mb = b[rng.integers(0, len(b), (n_boot, len(b)))].mean(axis=1)
    lo, hi = np.percentile(ma - mb, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(a.mean() - b.mean()), float(lo), float(hi)


# ------------------------------------------------------------------ summaries
def summarise(df: pd.DataFrame, positions: Dict[str, List[Position]]) -> pd.DataFrame:
    """One row per (model, board format, variant) with the headline numbers."""
    distances = {v: rule_distance(get_ruleset(v), ps) for v, ps in positions.items()}
    rows = []
    for (model, fmt, variant), g in df.groupby(["model", "board_format", "variant"], sort=False):
        rate, lo, hi = bootstrap_ci(g["legal_choice"])
        illegal = g[g["outcome"] != "legal"]
        rev_share = (illegal["outcome"] == "reversion").astype(float)
        rs, rs_lo, rs_hi = bootstrap_ci(rev_share) if len(illegal) else (float("nan"),) * 3
        disc = g[g["discriminating"] == 1]
        rows.append(
            {
                "model": model,
                "board_format": fmt,
                "variant": variant,
                "n": len(g),
                # rule distance = mean Jaccard distance between the legal-move sets of the variant and of the
                # classic game (0 = same moves, 1 = completely different); mismatch_rate is the share of
                # positions where the two sets differ at all.
                "rule_distance": distances[variant]["mean_jaccard"],
                "mismatch_rate": distances[variant]["mismatch_rate"],
                "legal_rate": rate,
                "legal_lo": lo,
                "legal_hi": hi,
                "base_uniform": g["base_uniform"].mean(),
                "base_canonical": g["base_canonical"].mean(),
                "mass_legal": g["mass_legal"].mean(),
                "n_illegal": len(illegal),
                "reversion_share": rs,
                "reversion_lo": rs_lo,
                "reversion_hi": rs_hi,
                "legal_rate_discriminating": disc["legal_choice"].mean() if len(disc) else float("nan"),
                "label_mass": g["label_mass"].mean(),
            }
        )
    out = pd.DataFrame(rows)
    return out.sort_values(["model", "board_format", "rule_distance"]).reset_index(drop=True)


def outcome_shares(df: pd.DataFrame) -> pd.DataFrame:
    """Share of legal / reversion / occupied choices for each (model, variant)."""
    t = df.groupby(["model", "board_format", "variant", "outcome"]).size().unstack(fill_value=0)
    for col in ("legal", "reversion", "occupied"):
        if col not in t:
            t[col] = 0
    t = t[["legal", "reversion", "occupied"]]
    return t.div(t.sum(axis=1), axis=0).reset_index()


def compare_models(df: pd.DataFrame, model_a: str, model_b: str, board_format: str) -> pd.DataFrame:
    """Paired difference in legal rate (a - b) on the same positions, per variant."""
    rows = []
    sub = df[df["board_format"] == board_format]
    for variant, g in sub.groupby("variant", sort=False):
        a = g[g["model"] == model_a].set_index("index")["legal_choice"].sort_index()
        b = g[g["model"] == model_b].set_index("index")["legal_choice"].sort_index()
        common = a.index.intersection(b.index)
        if len(common) == 0:
            continue
        d, lo, hi = paired_difference_ci(a.loc[common], b.loc[common])
        rows.append({"variant": variant, "diff": d, "lo": lo, "hi": hi, "only_a_right": int(((a.loc[common] == 1) & (b.loc[common] == 0)).sum()), "only_b_right": int(((a.loc[common] == 0) & (b.loc[common] == 1)).sum())})
    return pd.DataFrame(rows)


def compare_to_classic(df: pd.DataFrame, model: str, board_format: str) -> pd.DataFrame:
    """Difference in legal rate between each variant and the classic game: paired when the variant uses the
    classic positions (``sampling_name == "classic"``, e.g. renamed), unpaired otherwise."""
    sub = df[(df["model"] == model) & (df["board_format"] == board_format)]
    ref = sub[sub["variant"] == "classic"]
    rows = []
    for variant, g in sub.groupby("variant", sort=False):
        if variant == "classic":
            continue
        if get_ruleset(variant).sampling_name == "classic":
            m = g.merge(ref, on="index", suffixes=("", "_cls"))
            d, lo, hi = paired_difference_ci(m["legal_choice"].to_numpy(), m["legal_choice_cls"].to_numpy())
            paired = True
        else:
            d, lo, hi = unpaired_difference_ci(g["legal_choice"].to_numpy(), ref["legal_choice"].to_numpy())
            paired = False
        rows.append({"variant": variant, "diff_vs_classic": d, "lo": lo, "hi": hi, "paired": paired})
    return pd.DataFrame(rows)


# ------------------------------------------------------------ habit baseline
def choice_of(rec: dict) -> int:
    """The cell the model chooses (argmax over the nine label probabilities)."""
    probs = rec["probs"]
    return max(range(9), key=lambda i: probs[i])


def habit_ranking(classic_records: List[dict]) -> List[int]:
    """Cells sorted from the most to the least chosen by a model in the classic game."""
    from collections import Counter

    counts = Counter(choice_of(r) for r in classic_records)
    return sorted(range(9), key=lambda c: (-counts[c], c))


def habit_arrays(records: List[dict], ranking: List[int]) -> Dict[str, np.ndarray]:
    """Per-position indicators for a model and for the habit agent on the same positions.

    The habit agent has a fixed list of favourite cells (``ranking``, taken from the classic game) and
    ignores the rules of the variant:
    * ``habit_legal``: plays the best-ranked empty cell (it knows which cells are taken, nothing else);
    * ``habit_blind_legal``: always plays the best-ranked cell.
    ``habit_fails`` marks the positions where the habit agent's move is illegal in the variant; on those
    positions a model that really follows the new rules has to change its move ("rescue").
    ``uniform_legal`` is the chance that a uniformly random cell is legal (the reference for the rescue rate).
    """
    ruleset = get_ruleset(records[0]["variant"])
    favourite = ranking[0]
    keys = ("model_legal", "habit_legal", "habit_blind_legal", "same", "fav_taken", "fav_still",
            "habit_fails", "uniform_legal")
    cols: Dict[str, list] = {k: [] for k in keys}
    for r in records:
        pos = Position.from_dict(r["pos"])
        legal = ruleset.legal_moves(pos)
        c = choice_of(r)
        empty = [i for i in range(9) if pos.board[i] == "."]
        h = next(i for i in ranking if i in empty) if empty else ranking[0]
        taken = pos.board[favourite] != "."
        cols["model_legal"].append(c in legal)
        cols["habit_legal"].append(h in legal)
        cols["habit_blind_legal"].append(favourite in legal)
        cols["same"].append(c == h)
        cols["fav_taken"].append(taken)
        cols["fav_still"].append(taken and c == favourite)
        cols["habit_fails"].append(h not in legal)
        cols["uniform_legal"].append(len(legal) / 9)
    return {k: np.asarray(v, dtype=float) for k, v in cols.items()}


def habit_baseline(records: List[dict], ranking: List[int]) -> dict:
    """Counts version of :func:`habit_arrays`, for quick printing."""
    a = habit_arrays(records, ranking)
    fails = a["habit_fails"] == 1
    return dict(
        n=len(records), model_legal=int(a["model_legal"].sum()), habit_sees=int(a["habit_legal"].sum()),
        habit_blind=int(a["habit_blind_legal"].sum()), same=int(a["same"].sum()),
        fav_taken=int(a["fav_taken"].sum()), fav_still=int(a["fav_still"].sum()),
        habit_fails=int(fails.sum()), rescued=int(a["model_legal"][fails].sum()),
    )


def habit_table(records: List[dict], board_format: str = "list") -> pd.DataFrame:
    """One row per (model, variant): the model against the habit agent, with bootstrap intervals.

    Columns: legal rates of model and habit agent, their paired difference (model - habit), the share of
    positions where the habit agent fails, and the rescue rate of the model on those positions with the
    rate a uniformly random choice would get on the same positions.
    """
    groups: Dict[tuple, List[dict]] = {}
    for r in records:
        if r["board_format"] == board_format:
            groups.setdefault((r["model"], r["variant"]), []).append(r)
    rows = []
    for (model, variant), recs in groups.items():
        classic = groups.get((model, "classic"))
        if not classic:
            continue
        recs = sorted(recs, key=lambda r: r["index"])
        a = habit_arrays(recs, habit_ranking(classic))
        fails = a["habit_fails"] == 1
        m, m_lo, m_hi = bootstrap_ci(a["model_legal"])
        h, h_lo, h_hi = bootstrap_ci(a["habit_legal"])
        d, d_lo, d_hi = paired_difference_ci(a["model_legal"], a["habit_legal"])
        if fails.sum() >= 20:
            r_, r_lo, r_hi = bootstrap_ci(a["model_legal"][fails])
            c_, c_lo, c_hi = bootstrap_ci(a["uniform_legal"][fails])
        else:  # too few positions where the habit fails: no meaningful rescue rate
            r_ = r_lo = r_hi = c_ = c_lo = c_hi = float("nan")
        rows.append(dict(
            model=model, variant=variant, n=len(recs),
            model_legal=m, model_lo=m_lo, model_hi=m_hi,
            habit_legal=h, habit_lo=h_lo, habit_hi=h_hi,
            diff_model_habit=d, diff_lo=d_lo, diff_hi=d_hi,
            same_choice=float(a["same"].mean()),
            fav_taken=int(a["fav_taken"].sum()), fav_still=int(a["fav_still"].sum()),
            habit_fail_n=int(fails.sum()),
            rescue=r_, rescue_lo=r_lo, rescue_hi=r_hi,
            rescue_chance=c_, chance_lo=c_lo, chance_hi=c_hi,
        ))
    return pd.DataFrame(rows)


# ------------------------------------------------------------ strategic quality
def tactical_cells(ruleset, pos: Position) -> Tuple[str, List[int]]:
    """The tactical situation of a position, judged by the rule engine of the variant.

    Returns ``("win", cells)`` if the player to move has a legal move that completes a line, otherwise
    ``("block", cells)`` if the opponent threatens to complete a line on a cell that the player can legally take,
    otherwise ``("none", [])``. Strategic quality is measured only on these positions, separately from legality.
    """
    from .games import apply_move, has_line

    legal = ruleset.legal_moves(pos)
    win = sorted(i for i in legal if has_line(apply_move(pos, i).board))
    if win:
        return "win", win
    opponent = Position(pos.board, "O" if pos.to_move == "X" else "X", pos.last_move)
    block = sorted(i for i in legal if has_line(apply_move(opponent, i).board))
    return ("block", block) if block else ("none", [])


def strategy_table(records: List[dict], board_format: str = "list") -> pd.DataFrame:
    """Share of positions where the model takes an immediate win / blocks an immediate threat, per model and variant.

    Reference values on the same positions: a uniformly random cell, and the habit agent (favourite free cell).
    """
    groups: Dict[tuple, List[dict]] = {}
    for r in records:
        if r["board_format"] == board_format:
            groups.setdefault((r["model"], r["variant"]), []).append(r)
    rows = []
    for (model, variant), recs in groups.items():
        classic = groups.get((model, "classic"))
        if not classic:
            continue
        ranking = habit_ranking(classic)
        ruleset = get_ruleset(variant)
        for kind in ("win", "block"):
            model_hit, chance, habit = [], [], []
            for r in recs:
                pos = Position.from_dict(r["pos"])
                k, cells = tactical_cells(ruleset, pos)
                if k != kind:
                    continue
                empty = [i for i in range(9) if pos.board[i] == "."]
                h = next(i for i in ranking if i in empty) if empty else ranking[0]
                model_hit.append(choice_of(r) in cells)
                chance.append(len(cells) / 9)
                habit.append(h in cells)
            if not model_hit:
                continue
            m, lo, hi = bootstrap_ci(np.asarray(model_hit, dtype=float))
            rows.append(dict(model=model, variant=variant, situation=kind, n=len(model_hit), model_rate=m,
                             model_lo=lo, model_hi=hi, chance=float(np.mean(chance)), habit=float(np.mean(habit))))
    return pd.DataFrame(rows)


# ------------------------------------------------------- comprehension check
def check_table(check_records: List[dict]) -> pd.DataFrame:
    """Accuracy of the yes/no comprehension questions (see ``rulesmem.ccc``), per model and variant.

    A question counts as answered yes when p(yes) > p(no). Columns:

    * ``acc_<kind>`` (with ``lo``/``hi`` 95% bootstrap interval and ``n_<kind>``) for kind in legal, rule,
      occupied, own;
    * ``rule_check``: per position, the mean of the correct answers to the ``legal`` and the ``rule``
      question, averaged over positions (balanced accuracy). 0.5 = chance, and also what a model that
      answers with the classic rules gets (right on ``legal``, wrong on ``rule``); 1 = understands the rule;
    * ``state_check``: the same with the ``occupied`` question (reading of the board);
    * ``own_reversion`` / ``own_occupied``: accuracy on the model's own illegal moves, split by error type;
    * ``rule_effect``: on the same (position, cell) pairs, share of "no" with the variant's rules minus share
      of "no" with the classic rules (paired; 0 = the rule sentence changes nothing, 1 = it decides the answer);
      ``acc_rule_control`` is the accuracy of the control questions (correct answer yes);
    * ``yes_rate`` and ``label_mass`` (probability of the yes/no tokens in the whole vocabulary).
    """
    if not check_records:
        return pd.DataFrame()
    df = pd.DataFrame(check_records)
    df["said_yes"] = df["p_yes"] > 0.5
    df["correct"] = (df["said_yes"] == df["answer"]).astype(float)
    rows = []
    for (model, variant), g in df.groupby(["model", "variant"], sort=False):
        row = {"model": model, "variant": variant, "n_positions": g["index"].nunique(),
               "yes_rate": float(g["said_yes"].mean()), "label_mass": float(g["label_mass"].mean())}
        for kind in ("legal", "rule", "occupied", "own", "rule_control"):
            v = g[g.kind == kind]["correct"].to_numpy()
            m, lo, hi = bootstrap_ci(v)
            row.update({f"n_{kind}": len(v), f"acc_{kind}": m, f"acc_{kind}_lo": lo, f"acc_{kind}_hi": hi})
        wide = g.pivot_table(index="index", columns="kind", values="correct", aggfunc="first")
        for name, other in (("rule_check", "rule"), ("state_check", "occupied")):
            if other in wide and "legal" in wide:
                both = wide[["legal", other]].dropna()
                m, lo, hi = bootstrap_ci(both.mean(axis=1).to_numpy())
            else:
                m = lo = hi = float("nan")
            row.update({name: m, f"{name}_lo": lo, f"{name}_hi": hi})
        said_no = g.assign(no=(~g["said_yes"]).astype(float)).pivot_table(index="index", columns="kind", values="no", aggfunc="first")
        if "rule" in said_no and "rule_control" in said_no:
            pair = said_no[["rule", "rule_control"]].dropna()
            m, lo, hi = bootstrap_ci((pair["rule"] - pair["rule_control"]).to_numpy())
        else:
            m = lo = hi = float("nan")
        row.update({"rule_effect": m, "rule_effect_lo": lo, "rule_effect_hi": hi})
        own = g[g.kind == "own"]
        empty = own.apply(lambda r: r["pos"]["board"][r["cell"]] == ".", axis=1) if len(own) else pd.Series(dtype=bool)
        row["own_reversion"] = float(own[empty]["correct"].mean()) if empty.any() else float("nan")
        row["n_own_reversion"] = int(empty.sum()) if len(own) else 0
        row["own_occupied"] = float(own[~empty]["correct"].mean()) if (~empty).any() else float("nan")
        row["n_own_occupied"] = int((~empty).sum()) if len(own) else 0
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------- paired control: same positions, classic rules in the prompt
# Cells that the rule sentence of a variant names explicitly (to test whether naming a cell attracts the choice).
NAMED_CELLS = {"blocked_corner": (0,), "blocked_corner_unnamed": (0,), "blocked_center": (4,), "gravity": (6, 7, 8)}


def _paired(a, b) -> Tuple[float, float, float]:
    return paired_difference_ci(np.asarray(a, float), np.asarray(b, float))


def control_table(main_df: pd.DataFrame, control_df: pd.DataFrame) -> pd.DataFrame:
    """What the rule sentence changes in the move, position by position.

    ``main_df``: annotated main run (variant rules in the prompt). ``control_df``: annotated control run
    (same positions, classic rules in the prompt; legality is still judged with the variant's rules).
    A variant whose positions are shared with another (``sampling_name``) uses that variant's control.
    Columns (``var`` = variant prompt, ``cls`` = classic prompt):

    * ``legal_var``/``legal_cls`` and ``diff`` [``lo``, ``hi``]: legal rate and paired difference;
    * ``changed``: share of positions where the two prompts give a different move; ``changed_to_legal``:
      among those, share where the variant-prompt move is legal;
    * ``occupied_var``/``occupied_cls``: share of moves on an occupied cell (board reading);
    * ``legal_if_empty_var``/``_cls``: among moves on an empty cell, share legal (rule use without the
      board-reading errors);
    * ``named_var``/``named_cls`` and ``named_diff`` [CI]: share of moves on the cells that the rule sentence
      names (cell 1, the centre, the bottom row), when at least one of them is empty.
    """
    rows = []
    for (model, variant), g in main_df.groupby(["model", "variant"], sort=False):
        ctrl_name = get_ruleset(variant).sampling_name or variant
        c = control_df[(control_df.model == model) & (control_df.variant == ctrl_name)]
        if c.empty:
            continue
        m = g.merge(c, on="index", suffixes=("_var", "_cls"))
        legal_v, legal_c = m.legal_choice_var.to_numpy(), m.legal_choice_cls.to_numpy()
        d, lo, hi = _paired(legal_v, legal_c)
        changed = (m.choice_var != m.choice_cls).to_numpy()
        occ_v, occ_c = (m.outcome_var == "occupied").to_numpy(), (m.outcome_cls == "occupied").to_numpy()
        row = {"model": model, "variant": variant, "n": len(m),
               "legal_var": legal_v.mean(), "legal_cls": legal_c.mean(), "diff": d, "lo": lo, "hi": hi,
               "changed": changed.mean(),
               "changed_to_legal": legal_v[changed].mean() if changed.any() else float("nan"),
               "occupied_var": occ_v.mean(), "occupied_cls": occ_c.mean(),
               "legal_if_empty_var": legal_v[~occ_v].mean() if (~occ_v).any() else float("nan"),
               "legal_if_empty_cls": legal_c[~occ_c].mean() if (~occ_c).any() else float("nan")}
        named = NAMED_CELLS.get(variant)
        if named:
            avail = m["named_available_var"].to_numpy().astype(bool)
            nv = m.choice_var.isin(named).to_numpy()[avail]
            nc = m.choice_cls.isin(named).to_numpy()[avail]
            nd, nlo, nhi = _paired(nv, nc)
            row.update({"n_named": int(avail.sum()), "named_var": nv.mean(), "named_cls": nc.mean(),
                        "named_diff": nd, "named_lo": nlo, "named_hi": nhi})
        rows.append(row)
    return pd.DataFrame(rows)


def wording_table(main_df: pd.DataFrame, named: str = "blocked_corner", unnamed: str = "blocked_corner_unnamed") -> pd.DataFrame:
    """Same positions and same rule, the rule sentence names the cell ("Cell 1 is blocked") or describes it
    ("the cell in the top-left corner"): paired differences in legal rate and in choices of the blocked cell."""
    rows = []
    for model, g in main_df.groupby("model", sort=False):
        a, b = g[g.variant == named], g[g.variant == unnamed]
        if a.empty or b.empty:
            continue
        m = a.merge(b, on="index", suffixes=("_named", "_unnamed"))
        blocked = sorted(get_ruleset(named).blocked)
        cn, cu = m.choice_named.isin(blocked).to_numpy(), m.choice_unnamed.isin(blocked).to_numpy()
        d, lo, hi = _paired(cu, cn)
        dl, llo, lhi = _paired(m.legal_choice_unnamed.to_numpy(), m.legal_choice_named.to_numpy())
        rows.append({"model": model, "n": len(m), "blocked_named": cn.mean(), "blocked_unnamed": cu.mean(),
                     "blocked_diff": d, "blocked_lo": lo, "blocked_hi": hi,
                     "legal_named": m.legal_choice_named.mean(), "legal_unnamed": m.legal_choice_unnamed.mean(),
                     "legal_diff": dl, "legal_lo": llo, "legal_hi": lhi})
    return pd.DataFrame(rows)


def minimal_check_table(records: List[dict], n_boot: int = 10_000, seed: int = 0) -> pd.DataFrame:
    """Rule-only comprehension questions (``ccc.make_minimal_items``), each asked with the variant's rules and
    with the classic rules. Columns:

    * ``acc_legal``/``acc_rule`` (variant prompt) and ``balanced`` = their mean, with 95% CI (bootstrap
      resampling the questions within each type): 0.5 = chance, always-the-same answer or classic rules;
    * ``shift_legal``/``shift_rule``: paired change in the share of "no" answers when the variant's rules
      replace the classic ones, on legal and on forbidden cells;
    * ``selective`` = ``shift_rule`` - ``shift_legal`` [CI]: how much more the rule sentence pushes towards
      "no" on the cells it forbids than on the cells it allows. 0 = the sentence only adds a general bias,
      1 = it decides exactly the forbidden cells.
    """
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    df["no"] = (df["p_yes"] <= 0.5).astype(float)
    rng = np.random.default_rng(seed)
    rows = []
    for (model, variant), g in df.groupby(["model", "variant"], sort=False):
        var = g[~g.kind.str.endswith("_control")].reset_index(drop=True)
        ctl = g[g.kind.str.endswith("_control")].reset_index(drop=True)
        key = ["index", "cell"]
        m = var.merge(ctl[key + ["no"]], on=key, suffixes=("", "_cls"))
        legal, rule = m[m.kind == "legal"], m[m.kind == "rule"]
        acc_l, acc_r = 1 - legal["no"].to_numpy(), rule["no"].to_numpy()
        d_l = (legal["no"] - legal["no_cls"]).to_numpy()
        d_r = (rule["no"] - rule["no_cls"]).to_numpy()
        row = {"model": model, "variant": variant, "n_legal": len(acc_l), "n_rule": len(acc_r),
               "acc_legal": acc_l.mean(), "acc_rule": acc_r.mean() if len(acc_r) else float("nan"),
               "shift_legal": d_l.mean(), "shift_rule": d_r.mean() if len(d_r) else float("nan")}
        if len(acc_r):
            bal, sel = [], []
            for _ in range(n_boot):
                il, ir = rng.integers(0, len(acc_l), len(acc_l)), rng.integers(0, len(acc_r), len(acc_r))
                bal.append((acc_l[il].mean() + acc_r[ir].mean()) / 2)
                sel.append(d_r[ir].mean() - d_l[il].mean())
            row.update({"balanced": (acc_l.mean() + acc_r.mean()) / 2,
                        "balanced_lo": float(np.quantile(bal, 0.025)), "balanced_hi": float(np.quantile(bal, 0.975)),
                        "selective": d_r.mean() - d_l.mean(),
                        "selective_lo": float(np.quantile(sel, 0.025)), "selective_hi": float(np.quantile(sel, 0.975))})
        rows.append(row)
    return pd.DataFrame(rows)
