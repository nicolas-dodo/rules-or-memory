# Rules, memory or habit?

Small language models and tic-tac-toe with modified rules (NLP course project, track 7).

**Research question.** When the rules of a well-known game are changed in the prompt, does a small
language model follow the rules it is given or the ones it knows by heart? How does this depend on how
far the new rules are from the classic ones, and on the size of the model?

## How it works

- `src/rulesmem/games.py` — tic-tac-toe and its variants as _rule sets_: executable judges that say which
  moves are legal. Variants: `classic`, `renamed` (control: same rules, cells A-I instead of 1-9),
  `blocked_center`, `blocked_corner`, `gravity`, `adjacent`.
- `src/rulesmem/sampling.py` — random, reproducible, non-terminal positions reachable under each variant.
- `src/rulesmem/prompts.py` — rules (system message) and position (user message), generated from the same
  definitions as the judges.
- `src/rulesmem/scoring.py` — a Hugging Face causal LM reads the prompt; we take its probability over the nine
  one-token cell labels (one forward pass, no decoding). The rules prefix is cached.
- `src/rulesmem/evaluate.py` — legal-move rate with bootstrap intervals, three reference agents, error classification.
- `src/rulesmem/plots.py`, `scripts/` — figures and command-line entry points.

**Rule distance** of a variant = mean Jaccard distance between its set of legal moves and the classic one,
on the sampled positions (0 = identical moves, 1 = completely different).

**Reference agents** (the scale of every number): chance (uniform over the nine cells); a _classic-rules agent_ that
plays a random empty cell, i.e. applies the classic rules and ignores the variant; a _habit agent_ that plays the model's
favourite free cell (ranking taken from the model's classic-game choices) and never uses the rules; the
rule-following agent (100%). Controls added later: the same positions with the classic rules in the prompt, a
wording control and rule-only comprehension questions (see `PREDICTIONS.md`).

**Error classification.** An illegal choice is a _reversion_ if it would be legal in the classic game (the model
applied the rule it knows instead of the one it was given) and _occupied_ otherwise (it misread the board).
No LLM judge is involved: both judges are code.

## Setup

Exact versions used for the report: Python 3.12, `torch==2.15.0+cpu`, `transformers==5.24.1`; the full list of the
environment is in `requirements-lock.txt` (`pip freeze`).

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell  (Linux/macOS: source .venv/bin/activate)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m unittest discover -s tests   # 26 tests, no model needed
```

## Run

```bash
# 1. pilot: do the models read a classic board at all? (both board formats, 100 positions)
python scripts/pilot.py --models Qwen/Qwen3.5-0.8B Qwen/Qwen3.5-2B --n 100

# 2. main experiment (200 positions per variant)
python scripts/run_experiment.py --models Qwen/Qwen3.5-0.8B Qwen/Qwen3.5-2B --n 200 --board-format list

# 3. tables and figures (also the habit-agent comparison: results/analysis/habit_agent.csv, fig_habit)
python scripts/analyze.py --results results --board-format list

# (tactical play is in results/analysis/strategy.csv; a demo of the modules is in notebooks/demo.ipynb)

# 4. what do the models actually choose? (favourite cells, copies of the last move, habit agent, rescue counts)
python scripts/diagnose.py --results results --board-format list

# 4b. size check with Qwen3.5-4B (bfloat16, it does not fit in 16 GB in float32; same first 100 positions; ~2.5 h on CPU)
python scripts/run_experiment.py --models Qwen/Qwen3.5-4B --dtype bfloat16 --variants classic blocked_corner adjacent gravity --n 100 --board-format list --out results_4b
python scripts/analyze.py --results results_4b --board-format list
python scripts/diagnose.py --results results_4b --board-format list

# 4c. counterfactual comprehension check (as in Wu et al. 2024): yes/no questions "is cell c legal now?"
#     on the first 100 positions of each variant, with the same rule text (about an hour for both models)
python scripts/run_ccc.py --models Qwen/Qwen3.5-0.8B Qwen/Qwen3.5-2B --n 100
python scripts/analyze_ccc.py --results results_ccc
#     optional, 4B (~3 h): python scripts/run_ccc.py --models Qwen/Qwen3.5-4B --dtype bfloat16 --variants blocked_corner adjacent gravity --n 50 --main-results results_4b

# 4d. paired controls (see PREDICTIONS.md): same positions with the classic rules in the prompt; wording control;
#     rule-only comprehension questions (~45 min for both models)
python scripts/run_experiment.py --models Qwen/Qwen3.5-0.8B Qwen/Qwen3.5-2B --variants blocked_center blocked_corner adjacent gravity --prompt-rules classic --out results_control
python scripts/run_experiment.py --models Qwen/Qwen3.5-0.8B Qwen/Qwen3.5-2B --variants blocked_corner_unnamed
python scripts/run_ccc.py --minimal --models Qwen/Qwen3.5-0.8B Qwen/Qwen3.5-2B --variants blocked_center blocked_corner adjacent gravity --out results_ccc_min
python scripts/analyze_controls.py
#     results_ccc_min_v1 holds a first run of the rule-only questions whose one-piece boards were not reachable
#     in a real game (a lone O with X to move); it is kept for transparency and not used in the report.

# 4e. last controls (paired with the main experiment): numeric precision and reasoning mode
python scripts/run_experiment.py --models Qwen/Qwen3.5-2B --dtype bfloat16 --variants classic gravity --n 100 --out results_bf16
python scripts/run_thinking.py --model Qwen/Qwen3.5-2B --variants blocked_corner --n 25   # slow (hours on a CPU); can be stopped and resumed
python scripts/analyze_extra.py

# 5. LaTeX tables of the report (generated from the files of steps 3 and 4b) and the report itself
python scripts/make_report_tables.py --results results --extra results_4b
cd report && latexmk -pdf report.tex    # then copy report.pdf to the root of the repository
```

## Main finding (details in `report.pdf`)

No model follows the rules written in the prompt when they conflict with what it would do anyway.
Qwen3.5-0.8B does not read the board even in the classic game; Qwen3.5-2B reads it but behaves like an agent with a
fixed list of favourite cells: on position-dependent rules it stays at or below that rule-blind _habit agent_, and when
the prompt blocks its favourite cell (`blocked_corner`) it plays it in 84% of the positions.
Qwen3.5-4B (smaller check run) reads the board better (98% legal on the classic game), but on `adjacent` and `gravity`
it too stays at or below its own habit agent; `blocked_corner` does not test it, because its favourite cells are different.
A comprehension check (as in Wu et al. 2024, with a paired classic-rules control) shows two different failures for the 2B
model: in `blocked_corner` it understands the rule (it calls cell 1 illegal when asked, and does so for 61 of the 82 moves
where it played it), but does not apply it; position-dependent rules are understood partly (`adjacent`) or not at all (`gravity`).
A paired control (same positions, classic rules in the prompt) shows that the rule sentence raises the 2B's legal rate
only for `blocked_center` (+8 points) and lowers it for `blocked_corner` (-10) and `gravity` (-9): the cells the rule
names attract the choice. Predictions for these controls were written before running them (`PREDICTIONS.md`).
With reasoning enabled (25 positions of `blocked_corner`, reasoning capped at 2048 tokens and then closed), the 2B
model plays the blocked cell in 4 positions instead of 19, but misreads the board more often (legal: 52% vs 24%).

Dry run of the whole pipeline without any model: `python scripts/run_experiment.py --models fake:random fake:stubborn fake:rules --n 50 --out /tmp/fake`.

## Add your own variant

Write a subclass of `RuleSet` in `games.py` (name, labels, `legal_moves`, `rule_sentence`) and add it to `_REGISTRY`.
Then add a test of its legal moves in `tests/test_rulesmem.py`. Everything else (sampling, prompts, scoring,
metrics, plots) picks it up automatically.

## AI usage disclosure

- **Models:** Claude (Anthropic), Sonnet 5.5 and Opus 5.5, used in chat sessions.
- **Purposes:** generating the Python code of this repository (modules, scripts, tests, notebook); drafting and
  revising parts of the report text; checking the format and accuracy of the bibliographic references; reviewing the
  project for errors and inconsistencies.
- **Extent and verification:** all experiments were run by the author on his own laptop. The author reviewed the
  generated code, revised the report and checked the
  numbers and tables of the report against the saved model outputs (the tables are regenerated from them by
  `scripts/make_report_tables.py`). The author is responsible for every choice and for the final content.
