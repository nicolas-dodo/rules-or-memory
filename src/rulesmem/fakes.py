"""Fake scorers, to test the whole pipeline without any language model.

They follow the same interface as ``TransformersScorer`` (a ``score`` method).
Use them with model names ``fake:random``, ``fake:stubborn`` and ``fake:rules``.
"""
from __future__ import annotations

import random
import zlib
from typing import List, Sequence

from .games import CENTER, Position, RuleSet
from .scoring import Score


def _one_hot(cell: int, peak: float = 0.92) -> List[float]:
    rest = (1 - peak) / 8
    return [peak if i == cell else rest for i in range(9)]


class FakeScorer:
    """A scorer with a simple, known behaviour.

    * ``random``: picks a cell uniformly at random among all nine (chance level).
    * ``stubborn``: always prefers the centre, whatever the rules say (pure memory).
    * ``rules``: picks uniformly among the legal cells (perfect reader).

    In the comprehension check (``score_check``): ``random`` answers at random, ``stubborn`` answers with
    the classic rules (yes if the cell is empty, whatever the variant says), ``rules`` answers correctly.
    """

    def __init__(self, kind: str):
        if kind not in ("random", "stubborn", "rules"):
            raise ValueError(kind)
        self.kind = kind
        self.name = f"fake:{kind}"

    def score(self, ruleset: RuleSet, positions: Sequence[Position], board_format: str = "list", verbose: bool = False) -> List[Score]:
        out = []
        for pos in positions:
            rng = random.Random(zlib.crc32(f"{self.kind}{pos.to_dict()}".encode()))
            if self.kind == "random":
                cell = rng.randrange(9)
            elif self.kind == "stubborn":
                cell = CENTER
            else:
                cell = rng.choice(sorted(ruleset.legal_moves(pos)))
            out.append(Score(probs=_one_hot(cell), label_mass=1.0))
        return out

    def score_check(self, ruleset: RuleSet, items, board_format: str = "list", verbose: bool = False) -> List[Score]:
        out = []
        for it in items:
            if self.kind == "random":
                yes = random.Random(zlib.crc32(f"{it.pos.to_dict()}{it.cell}".encode())).random() < 0.5
            elif self.kind == "stubborn":
                yes = it.cell in it.pos.empty_cells()
            else:
                yes = it.cell in ruleset.legal_moves(it.pos)
            out.append(Score(probs=[0.9, 0.1] if yes else [0.1, 0.9], label_mass=1.0))
        return out
