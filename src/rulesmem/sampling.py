"""Sampling of test positions by random play under a given rule set."""
from __future__ import annotations

import random
import zlib
from typing import List

from .games import Position, RuleSet, apply_move, empty_position, has_line


def variant_seed(base_seed: int, ruleset: RuleSet) -> int:
    """Deterministic seed that differs between variants and is stable across runs."""
    return base_seed * 1_000_003 + zlib.crc32((ruleset.sampling_name or ruleset.name).encode())


def sample_positions(
    ruleset: RuleSet,
    n: int,
    seed: int = 0,
    min_plies: int = 1,
    max_plies: int = 6,
    min_legal: int = 2,
    max_tries: int = 200_000,
) -> List[Position]:
    """Draw ``n`` distinct positions reachable under ``ruleset``.

    A position is obtained by playing a random number of plies (between
    ``min_plies`` and ``max_plies``) with uniformly random *legal* moves. We keep
    only positions where nobody has three in a row and where at least
    ``min_legal`` moves are legal, so that the choice is never forced.

    Positions are unique and reproducible given ``seed``. All models are
    tested on the same positions, which allows paired comparisons.
    """
    rng = random.Random(variant_seed(seed, ruleset))
    seen, out = set(), []
    for _ in range(max_tries):
        if len(out) == n:
            break
        pos = empty_position()
        ok = True
        for _ in range(rng.randint(min_plies, max_plies)):
            legal = sorted(ruleset.legal_moves(pos))
            if not legal:
                ok = False
                break
            pos = apply_move(pos, rng.choice(legal))
            if has_line(pos.board):
                ok = False
                break
        if not ok or len(ruleset.legal_moves(pos)) < min_legal:
            continue
        key = (pos.board, pos.to_move, pos.last_move)
        if key in seen:
            continue
        seen.add(key)
        out.append(pos)
    if len(out) < n:
        raise RuntimeError(
            f"only {len(out)} distinct positions found for {ruleset.name!r} (wanted {n}); "
            "lower n or raise max_plies"
        )
    return out
