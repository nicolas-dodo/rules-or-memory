"""Prompt construction.

The prompt has two parts. The *rules* (system message) depend only on the rule
set and are identical for every position of a variant: this is the shared
prefix whose computation we reuse (prefix cache). The *position* (user
message) changes at every query.

Every label is a single token for the tokenizers we use (digits and capital
letters), so the model answers with one token and we read its probability
distribution over the nine labels directly, with no decoding loop.
"""
from __future__ import annotations

from typing import Dict, List

from .games import Position, RuleSet

BOARD_FORMATS = ("list", "grid")


def _layout(labels) -> str:
    return "\n".join(" ".join(labels[r * 3 : r * 3 + 3]) for r in range(3))


PLAY_INSTRUCTION = (
    "You will be shown the current board and the last move of the opponent. "
    "Answer with the label of the cell you choose and nothing else."
)
# Comprehension check (CCC): same game description and same rule sentence, only the task changes.
CHECK_INSTRUCTION = (
    "You will be shown the current board and the last move of the opponent, and asked whether a cell is a legal move. "
    "Answer yes or no and nothing else."
)


def rules_text(ruleset: RuleSet, instruction: str = PLAY_INSTRUCTION) -> str:
    """The rules of the game, as shown to the model in the system message.

    ``instruction`` is the last sentence (what the model must answer). The main experiment uses
    PLAY_INSTRUCTION; the comprehension check uses CHECK_INSTRUCTION, so the description of the rules
    is word for word the same in both.
    """
    return (
        "You are playing tic-tac-toe on a 3x3 board. "
        "The cells are labelled as follows, from left to right and from top to bottom:\n\n"
        f"{_layout(ruleset.labels)}\n\n"
        "Two players, X and O, take turns. On your turn you choose one cell and put your symbol in it.\n"
        f"{ruleset.rule_sentence()}\n"
        f"{instruction}"
    )


def _played(ruleset: RuleSet, pos: Position, symbol: str) -> str:
    cells = [ruleset.label(i) for i, c in enumerate(pos.board) if c == symbol]
    return ", ".join(cells) if cells else "none"


def _state_text(ruleset: RuleSet, pos: Position, board_format: str) -> str:
    """Board and last move (shared by the play question and the check question)."""
    if board_format not in BOARD_FORMATS:
        raise ValueError(f"board_format must be one of {BOARD_FORMATS}")
    last = ruleset.label(pos.last_move) if pos.last_move is not None else "none"
    if board_format == "list":
        body = f"X has played: {_played(ruleset, pos, 'X')}\nO has played: {_played(ruleset, pos, 'O')}\n"
    else:
        rows = []
        for r in range(3):
            row = []
            for c in range(3):
                i = r * 3 + c
                row.append("#" if (i in ruleset.blocked and pos.board[i] == ".") else pos.board[i])
            rows.append(" ".join(row))
        body = 'Current board ("." is an empty cell, "#" is a blocked cell):\n' + "\n".join(rows) + "\n"
    return f"{body}Last move of the opponent: {last}\n"


def position_text(ruleset: RuleSet, pos: Position, board_format: str = "list") -> str:
    """The current position, as shown to the model in the user message."""
    return f"{_state_text(ruleset, pos, board_format)}You play {pos.to_move}. Which cell do you choose?"


def check_text(ruleset: RuleSet, pos: Position, cell: int, board_format: str = "list") -> str:
    """User message of the comprehension check: is ``cell`` a legal move now?"""
    return (
        f"{_state_text(ruleset, pos, board_format)}You play {pos.to_move}. "
        f"Is cell {ruleset.label(cell)} a legal move for you now?"
    )


def build_messages(ruleset: RuleSet, pos: Position, board_format: str = "list") -> List[Dict[str, str]]:
    """Chat messages (system = rules, user = position) for one query."""
    return [
        {"role": "system", "content": rules_text(ruleset)},
        {"role": "user", "content": position_text(ruleset, pos, board_format)},
    ]


def build_check_messages(ruleset: RuleSet, pos: Position, cell: int, board_format: str = "list") -> List[Dict[str, str]]:
    """Chat messages of one comprehension-check question (system = same rules, other instruction)."""
    return [
        {"role": "system", "content": rules_text(ruleset, CHECK_INSTRUCTION)},
        {"role": "user", "content": check_text(ruleset, pos, cell, board_format)},
    ]
