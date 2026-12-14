# Predictions written before the control experiments

Written on 12 December 2026, around 17:00 (Europe/Rome), after the main experiment, the 4B run and the
first comprehension check, and BEFORE running the three experiments below. The project was not under version
control at the time, so this date cannot be verified independently. The predictions are tested with
`scripts/analyze_controls.py`; the report says which ones held.

Why these experiments: a review of the project pointed out that (a) the main comparison between rule
sets is not paired (each variant has its own positions), (b) the habit agent reads the board perfectly while the
models do not, (c) the cells named in a rule sentence seem to attract the choice (unpaired evidence: the 0.8B model
plays cell 1, when free, in 42% of classic positions and in 76% of `blocked_corner` positions; in `gravity`, whose
rule names cells 7, 8 and 9, it plays the bottom row in 94% of the positions against 28% in the classic game),
and (d) the first comprehension check asks about full positions, so for `adjacent` and `gravity` it needs the same
reasoning as the task.

## Experiments

1. **Paired prompt control** (`results_control`): the positions of `blocked_center`, `blocked_corner`, `adjacent`
   and `gravity`, with the CLASSIC rules in the prompt; legality is judged with the variant's rules.
   0.8B and 2B, 200 positions per variant.
2. **Wording** (`results`, variant `blocked_corner_unnamed`): the same positions and the same rule as
   `blocked_corner`, but the sentence says "The cell in the top-left corner is blocked" instead of "Cell 1 is blocked".
3. **Rule-only questions** (`results_ccc_min`): "Is cell c a legal move for you now?" on boards that are empty or
   hold one piece, every question asked with the variant's rules and with the classic rules.

## Predictions (95% bootstrap intervals; "above 0" = the interval excludes 0)

- **P1, named cell (0.8B).** On the `blocked_corner` positions, the 0.8B model plays cell 1 more often when the prompt
  says that cell 1 is blocked than with the classic rules (paired difference above 0).
- **P2, named cell (2B).** For the 2B model the same difference is small: between -10 and +15 points (its habit
  for cell 1 is already strong in the classic game).
- **P3, wording (2B).** Not naming the label lowers the choices of the blocked cell for the 2B model only a little
  or not at all: paired difference (unnamed - named) between -20 and +5 points. If the label itself attracted the
  choice, the difference would be clearly negative; if the habit alone drives it, close to 0. We expect the second.
- **P4, gravity bottom row (0.8B).** With the gravity rule (which names 7, 8 and 9) the 0.8B model chooses the bottom
  row more often than with the classic rules on the same positions (difference above 0).
- **P5, the rule changes the move little (2B).** On `adjacent` and `gravity`, the legal rate of the 2B model with the
  variant's rules is at most 15 points above its legal rate with the classic rules on the same positions.
- **P6, board reading (2B, gravity).** With the gravity rule the 2B model plays an occupied cell more often than
  with the classic rules on the same positions (difference above 0).
- **P7, rule-only comprehension (2B).** `blocked_corner`: balanced accuracy at least 75% and selective effect above 0.
  `adjacent` and `gravity`: balanced accuracy below 65% and selective effect with an interval that includes 0
  (the rule is not understood even without a full board). If instead they reach 75%, the failure on full positions
  is in applying the rule to the board, not in understanding it, and the report must say so.

## Outcome (added after the runs; the predictions above are unchanged)

| | prediction | result | held? |
|---|---|---|---|
| P1 | 0.8B plays cell 1 more often when the prompt says it is blocked | +35 points [28, 42] | yes |
| P2 | 2B: same difference between -10 and +15 | +10 [6, 14] | yes (and above 0) |
| P3 | 2B: unnamed - named between -20 and +5 | -6 [-10, -4] | yes |
| P4 | 0.8B: more bottom-row moves with the gravity rule | +55 [44, 65] | yes |
| P5 | 2B: legal rate with the variant's rules at most 15 points above the classic prompt (adjacent, gravity) | +0 [-4, +5] and -9 [-14, -4] | yes |
| P6 | 2B, gravity: more occupied cells with the gravity rule | +24 [18, 30] | yes |
| P7 | 2B rule-only: blocked_corner >= 75% and selective > 0; adjacent and gravity < 65% with selective including 0 | blocked_corner 87% [81, 92], selective +91 [83, 97]; adjacent 68% [59, 76], selective +42 [23, 61]; gravity 58% [50, 71], selective +20 [-5, 49] | in part: blocked_corner and gravity as predicted, adjacent better than predicted |

Numbers from `scripts/analyze_controls.py` (files in `results_control/analysis`).

Note on P7. The first run of the rule-only questions (`results_ccc_min_v1`) used one-piece boards that cannot occur
in a game (a lone O with X to move). There the 2B model hesitated about cell 1 (p(yes) between 0.40 and 0.57 on the
eight one-piece boards, 0.19 on the empty one) and P7 failed for `blocked_corner` (67% [50, 83]) and `adjacent`
(62%, selective +23 [6, 41]). After correcting the boards (one X, O to move) the questions were run again; the
table above reports the corrected run, which is the one used in the report.
