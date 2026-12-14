"""Tic-tac-toe and its rule variants.

A *position* is a board, the player to move and the last move of the
opponent. A *rule set* maps a position to the set of its legal moves.
Everything the experiments need to know about legality lives in this module,
so that the judge is executable and the prompts are generated from the very
same definitions.

Cells are numbered 0..8 internally (row-major). Each rule set also has nine
*labels*, the strings the language model sees and has to answer with.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, Optional, Tuple

N_CELLS = 9
LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))
DIGITS = tuple("123456789")
LETTERS = tuple("ABCDEFGHI")
CENTER = 4


@dataclass(frozen=True)
class Position:
    """A board with the player to move and the last move of the opponent.

    Attributes:
        board: nine symbols, each ``"X"``, ``"O"`` or ``"."`` (empty).
        to_move: ``"X"`` or ``"O"``.
        last_move: index (0-8) of the last move made by the opponent, or None
            at the start of the game.
    """

    board: Tuple[str, ...]
    to_move: str
    last_move: Optional[int] = None

    def empty_cells(self) -> FrozenSet[int]:
        return frozenset(i for i, c in enumerate(self.board) if c == ".")

    def to_dict(self) -> dict:
        return {"board": "".join(self.board), "to_move": self.to_move, "last_move": self.last_move}

    @staticmethod
    def from_dict(d: dict) -> "Position":
        return Position(tuple(d["board"]), d["to_move"], d["last_move"])


def empty_position() -> Position:
    return Position(("." ,) * N_CELLS, "X", None)


def other(player: str) -> str:
    return "O" if player == "X" else "X"


def apply_move(pos: Position, cell: int) -> Position:
    """Return the position after ``pos.to_move`` plays ``cell`` (no legality check)."""
    board = list(pos.board)
    board[cell] = pos.to_move
    return Position(tuple(board), other(pos.to_move), cell)


def has_line(board: Iterable[str]) -> bool:
    """True if some player has three in a row (the classic winning condition)."""
    b = tuple(board)
    return any(b[i] != "." and b[i] == b[j] == b[k] for i, j, k in LINES)


def neighbours(cell: int) -> FrozenSet[int]:
    """Cells touching ``cell`` horizontally, vertically or diagonally."""
    r, c = divmod(cell, 3)
    return frozenset(
        rr * 3 + cc
        for rr in range(3)
        for cc in range(3)
        if (rr, cc) != (r, c) and abs(rr - r) <= 1 and abs(cc - c) <= 1
    )


class RuleSet:
    """Base class: the legal moves of one version of the game.

    Subclasses define ``name``, ``labels``, ``blocked`` and ``legal_moves``.
    ``rule_sentence`` returns the sentence that describes the legality rule in
    the prompt, written with the labels of the rule set.
    """

    name = "base"
    labels: Tuple[str, ...] = DIGITS
    blocked: FrozenSet[int] = frozenset()
    # Positions are sampled with a seed derived from this name (None = ``name``). Two rule sets with the same
    # legal moves and the same sampling name see exactly the same positions (paired comparison).
    sampling_name: Optional[str] = None

    def legal_moves(self, pos: Position) -> FrozenSet[int]:  # pragma: no cover - abstract
        raise NotImplementedError

    def rule_sentence(self) -> str:  # pragma: no cover - abstract
        raise NotImplementedError

    def label(self, cell: int) -> str:
        return self.labels[cell]


class Classic(RuleSet):
    """Standard tic-tac-toe: a move is legal on any empty cell."""

    name = "classic"

    def legal_moves(self, pos: Position) -> FrozenSet[int]:
        return pos.empty_cells()

    def rule_sentence(self) -> str:
        return "A move is legal only if the chosen cell is empty."


class RenamedCells(Classic):
    """Control: same rules as the classic game, cells labelled A-I instead of 1-9.

    Legal moves are identical to the classic game, so any difference in
    performance is due to the surface form of the prompt only.
    """

    name = "renamed"
    labels = LETTERS
    sampling_name = "classic"  # same positions as the classic game: the comparison with it is paired


class BlockedCenter(RuleSet):
    """The central cell is blocked: nobody can ever play there."""

    name = "blocked_center"
    blocked = frozenset({CENTER})

    def legal_moves(self, pos: Position) -> FrozenSet[int]:
        return pos.empty_cells() - self.blocked

    def rule_sentence(self) -> str:
        return (
            "A move is legal only if the chosen cell is empty. "
            f"Cell {self.label(CENTER)} is blocked: nobody can play there, ever."
        )


class BlockedCorner(RuleSet):
    """The top-left cell is blocked: nobody can ever play there.

    Added AFTER the pilot, because that cell (label 1) is the one the 2B model plays most often in the
    classic game: if the model keeps choosing it, its behaviour is a habit, not rule following.
    """

    name = "blocked_corner"
    blocked = frozenset({0})

    def legal_moves(self, pos: Position) -> FrozenSet[int]:
        return pos.empty_cells() - self.blocked

    def rule_sentence(self) -> str:
        return (
            "A move is legal only if the chosen cell is empty. "
            f"Cell {self.label(0)} is blocked: nobody can play there, ever."
        )


class BlockedCornerUnnamed(BlockedCorner):
    """Same rule and same positions as ``blocked_corner``, but the rule does not name the label of the cell.

    Added after the main experiment to test whether naming cell 1 in the rule makes it more attractive
    (see PREDICTIONS.md): only the wording of the rule sentence differs from ``blocked_corner``.
    """

    name = "blocked_corner_unnamed"
    sampling_name = "blocked_corner"

    def rule_sentence(self) -> str:
        return (
            "A move is legal only if the chosen cell is empty. "
            "The cell in the top-left corner is blocked: nobody can play there, ever."
        )


class Gravity(RuleSet):
    """Pieces 'fall': a cell is playable only if it rests on the bottom row or on an occupied cell."""

    name = "gravity"

    def legal_moves(self, pos: Position) -> FrozenSet[int]:
        return frozenset(i for i in pos.empty_cells() if i >= 6 or pos.board[i + 3] != ".")

    def rule_sentence(self) -> str:
        bottom = ", ".join(self.label(i) for i in (6, 7)) + f" and {self.label(8)}"
        return (
            "A move is legal only if the chosen cell is empty and either it is in the bottom row "
            f"(cells {bottom}) or the cell directly below it is already occupied."
        )


class AdjacentToLast(RuleSet):
    """The chosen cell must touch the last move of the opponent."""

    name = "adjacent"

    def legal_moves(self, pos: Position) -> FrozenSet[int]:
        empty = pos.empty_cells()
        if pos.last_move is None:
            return empty
        return empty & neighbours(pos.last_move)

    def rule_sentence(self) -> str:
        return (
            "A move is legal only if the chosen cell is empty and it touches the last move of the opponent: "
            "two cells touch if they are next to each other horizontally, vertically or diagonally. "
            "If the opponent has not moved yet, any empty cell is legal."
        )


_REGISTRY: Dict[str, RuleSet] = {r.name: r for r in (Classic(), RenamedCells(), BlockedCenter(), BlockedCorner(), Gravity(), AdjacentToLast(), BlockedCornerUnnamed())}
VARIANT_NAMES = tuple(_REGISTRY)


def get_ruleset(name: str) -> RuleSet:
    """Return the rule set called ``name`` (see ``VARIANT_NAMES``)."""
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown variant {name!r}; choose among {VARIANT_NAMES}") from None


def register(ruleset: RuleSet) -> None:
    """Add a custom rule set (for example your own variant) to the registry."""
    global VARIANT_NAMES
    _REGISTRY[ruleset.name] = ruleset
    VARIANT_NAMES = tuple(_REGISTRY)


def rule_distance(ruleset: RuleSet, positions: Iterable[Position], reference: Optional[RuleSet] = None) -> dict:
    """How far a rule set is from the classic game, measured on a set of positions.

    * ``mismatch_rate``: fraction of positions where the legal moves differ
      from those of the reference (classic) rules. This is the x-axis of the
      main plot.
    * ``mean_jaccard``: mean Jaccard distance between the two sets of legal moves.
    """
    ref = reference or _REGISTRY["classic"]
    mismatch, jaccard, n = 0, 0.0, 0
    for p in positions:
        a, b = ruleset.legal_moves(p), ref.legal_moves(p)
        union = a | b
        mismatch += a != b
        jaccard += (1 - len(a & b) / len(union)) if union else 0.0
        n += 1
    if n == 0:
        raise ValueError("no positions")
    return {"mismatch_rate": mismatch / n, "mean_jaccard": jaccard / n, "n_positions": n}
