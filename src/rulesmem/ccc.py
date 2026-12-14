"""Comprehension check, after the counterfactual comprehension check of Wu et al. (NAACL 2024).

Same system message as the main experiment (same rule sentence), but the model answers yes or no to
"Is cell c a legal move for you now?". For each position we ask about up to four cells:

* ``legal``: legal under the variant (yes);
* ``rule``: empty and legal in the classic game, but not here (no). A model that uses the classic rules
  answers yes, so this is the question that separates the two;
* ``occupied``: already taken (no), to check the reading of the board;
* ``own``: the illegal move the model itself played in the main experiment (no).

Every ``rule`` question is asked again with the classic rules in the prompt (``rule_control``, answer yes):
the difference in "no" answers between the two prompts is the effect of the rule sentence.
``make_minimal_items`` builds the rule-only version on empty or one-piece boards.
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from .games import Position, RuleSet, VARIANT_NAMES, get_ruleset
from .sampling import sample_positions, variant_seed

KINDS = ("legal", "rule", "occupied", "own", "rule_control")


@dataclass(frozen=True)
class CheckItem:
    index: int        # index of the position in the main experiment (same seed, same order)
    pos: Position
    cell: int         # 0-8
    kind: str         # one of KINDS
    answer: bool      # True if the cell is legal under the variant


def make_items(ruleset: RuleSet, positions: List[Position], seed: int = 0,
               own_choices: Optional[Dict[int, int]] = None) -> List[CheckItem]:
    """Questions for each position. ``own_choices`` maps position index -> cell chosen by the model."""
    rng = random.Random(variant_seed(seed, ruleset) + 7919)  # different stream from the sampling of positions
    items = []
    for i, pos in enumerate(positions):
        legal = sorted(ruleset.legal_moves(pos))
        rule = sorted(pos.empty_cells() - set(legal))
        occupied = sorted(set(range(9)) - pos.empty_cells())
        items.append(CheckItem(i, pos, rng.choice(legal), "legal", True))
        if rule:
            items.append(CheckItem(i, pos, rng.choice(rule), "rule", False))
        if occupied:
            items.append(CheckItem(i, pos, rng.choice(occupied), "occupied", False))
        if own_choices is not None and i in own_choices and own_choices[i] not in legal:
            items.append(CheckItem(i, pos, own_choices[i], "own", False))
    return items


def make_minimal_items(ruleset: RuleSet) -> List[CheckItem]:
    """Rule-only questions (``--minimal``): boards that are empty (X to move) or hold one piece, the first move
    of X, with O to move (a position that can occur in a real game), so that answering needs the rule and almost
    no reading of the board. Every empty cell is asked about: ``legal`` if the variant allows it (yes), ``rule``
    if it does not (no). For gravity only reachable boards are used (the single piece on the bottom row).
    ``index`` numbers the boards."""
    from .games import empty_position

    boards = [empty_position()]
    for m in range(9):
        if m in ruleset.blocked:
            continue
        b = ["."] * 9
        b[m] = "X"
        pos = Position(tuple(b), "O", m)
        if ruleset.name == "gravity" and m < 6:
            continue
        boards.append(pos)
    items = []
    for k, pos in enumerate(boards):
        legal = ruleset.legal_moves(pos)
        for c in sorted(pos.empty_cells()):
            items.append(CheckItem(k, pos, c, "legal" if c in legal else "rule", c in legal))
    return items


def check_path(out_dir: Path, model_name: str, variant: str, board_format: str, minimal: bool = False) -> Path:
    safe = model_name.replace("/", "__").replace(":", "-")
    return Path(out_dir) / f"{safe}.{variant}.{board_format}.{'ccc_min' if minimal else 'ccc'}.jsonl"


def _own_choices(main_results: Optional[str], model_name: str, variant: str, board_format: str) -> Optional[Dict[int, int]]:
    """Cells chosen by the model in the main experiment (argmax over the nine labels), if the file exists."""
    if not main_results:
        return None
    from .experiment import result_path

    path = result_path(Path(main_results), model_name, variant, board_format)
    if not path.exists():
        print(f"    [no main results in {path}: the 'own' questions are skipped]", flush=True)
        return None
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            probs = rec["probs"]
            out[rec["index"]] = max(range(9), key=lambda c: probs[c])
    return out


def run_check(models: Iterable[str], variants: Iterable[str] = VARIANT_NAMES, n: int = 100, seed: int = 0,
              board_format: str = "list", out_dir: str = "results_ccc", main_results: Optional[str] = "results",
              dtype: str = "float32", threads: Optional[int] = None, use_prefix_cache: bool = True,
              overwrite: bool = False, minimal: bool = False) -> List[Path]:
    """Ask the comprehension questions on the first ``n`` positions of each variant; one file per model and variant.

    With ``minimal=True`` the questions are the rule-only ones of ``make_minimal_items`` (``n`` is ignored), and
    all of them are asked twice, with the variant's rules and with the classic rules in the prompt."""
    from .experiment import make_scorer

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for model_name in models:
        scorer = None
        for variant in variants:
            path = check_path(out_dir, model_name, variant, board_format, minimal)
            if path.exists() and not overwrite:
                print(f"[skip] {path.name} already exists", flush=True)
                written.append(path)
                continue
            if scorer is None:
                print(f"\n=== loading {model_name} ===", flush=True)
                scorer = make_scorer(model_name, dtype, threads, use_prefix_cache)
            ruleset = get_ruleset(variant)
            if minimal:
                items = make_minimal_items(ruleset)
                print(f"[{model_name}] variant {variant}: {len(items)} rule-only questions", flush=True)
                start = time.perf_counter()
                scores = list(scorer.score_check(ruleset, items, board_format))
                control = [CheckItem(it.index, it.pos, it.cell, it.kind + "_control", True) for it in items]
                print(f"    control: the same {len(control)} questions with the classic rules", flush=True)
                scores += scorer.score_check(get_ruleset("classic"), control, board_format)
            else:
                positions = sample_positions(ruleset, n, seed=seed)
                items = make_items(ruleset, positions, seed, _own_choices(main_results, model_name, variant, board_format))
                print(f"[{model_name}] variant {variant}: {len(items)} questions on {len(positions)} positions", flush=True)
                start = time.perf_counter()
                scores = list(scorer.score_check(ruleset, items, board_format))
                # control: the same 'rule' questions under the classic rules (correct answer: yes)
                control = [CheckItem(it.index, it.pos, it.cell, "rule_control", True) for it in items if it.kind == "rule"]
                if control:
                    print(f"    control: {len(control)} rule questions again, with the classic rules", flush=True)
                    scores += scorer.score_check(get_ruleset("classic"), control, board_format)
            tmp = path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                for it, sc in zip(items + control, scores):
                    rec = {"model": model_name, "variant": variant, "board_format": board_format, "seed": seed,
                           "index": it.index, "pos": it.pos.to_dict(), "cell": it.cell, "kind": it.kind,
                           "rules_in_prompt": "classic" if it.kind.endswith("_control") else variant,
                           "answer": it.answer, "p_yes": sc.probs[0], "label_mass": sc.label_mass}
                    f.write(json.dumps(rec) + "\n")
            tmp.replace(path)
            print(f"    saved {path.name} ({time.perf_counter() - start:.0f} s)", flush=True)
            written.append(path)
    return written


def load_check_records(results_dir: str, board_format: Optional[str] = None, minimal: bool = False) -> List[dict]:
    recs = []
    for path in sorted(Path(results_dir).glob("*.ccc_min.jsonl" if minimal else "*.ccc.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if board_format is None or r["board_format"] == board_format:
                    recs.append(r)
    return recs
