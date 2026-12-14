"""Running an experiment: models x variants x positions -> JSON-lines files."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable, List, Optional

from .games import VARIANT_NAMES, get_ruleset
from .sampling import sample_positions


def make_scorer(model_name: str, dtype: str = "float32", threads: Optional[int] = None, use_prefix_cache: bool = True):
    """Build a scorer: ``fake:<kind>`` for tests, otherwise a Hugging Face model id."""
    if model_name.startswith("fake:"):
        from .fakes import FakeScorer

        return FakeScorer(model_name.split(":", 1)[1])
    from .scoring import TransformersScorer

    return TransformersScorer(model_name, dtype=dtype, threads=threads, use_prefix_cache=use_prefix_cache)


def result_path(out_dir: Path, model_name: str, variant: str, board_format: str) -> Path:
    safe = model_name.replace("/", "__").replace(":", "-")
    return Path(out_dir) / f"{safe}.{variant}.{board_format}.jsonl"


def run_experiment(
    models: Iterable[str],
    variants: Iterable[str] = VARIANT_NAMES,
    n: int = 200,
    seed: int = 0,
    board_format: str = "list",
    out_dir: str = "results",
    dtype: str = "float32",
    threads: Optional[int] = None,
    use_prefix_cache: bool = True,
    overwrite: bool = False,
    prompt_rules: Optional[str] = None,
) -> List[Path]:
    """Score ``n`` positions of each variant with each model and save one file per pair.

    ``prompt_rules`` (control run): if given, e.g. ``"classic"``, the positions are those of each variant but
    the prompt states the rules of ``prompt_rules``. Comparing with the main run gives, position by position,
    what the rule sentence changes in the move.

    Existing result files are kept (so an interrupted run can be resumed)
    unless ``overwrite`` is True. Each line of a file is one position with the
    probabilities the model gave to the nine labels; the legal moves are NOT
    stored, they are recomputed from the rule definitions at analysis time.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for model_name in models:
        scorer = None
        for variant in variants:
            path = result_path(out_dir, model_name, variant, board_format)
            if path.exists() and not overwrite:
                print(f"[skip] {path.name} already exists", flush=True)
                written.append(path)
                continue
            if scorer is None:
                print(f"\n=== loading {model_name} ===", flush=True)
                scorer = make_scorer(model_name, dtype, threads, use_prefix_cache)
            ruleset = get_ruleset(variant)
            positions = sample_positions(ruleset, n, seed=seed)
            shown = get_ruleset(prompt_rules) if prompt_rules else ruleset
            extra = f" (prompt with the {shown.name} rules)" if prompt_rules else ""
            print(f"[{model_name}] variant {variant}: {len(positions)} positions{extra}", flush=True)
            start = time.perf_counter()
            scores = scorer.score(shown, positions, board_format)
            tmp = path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                for i, (pos, sc) in enumerate(zip(positions, scores)):
                    rec = {
                        "model": model_name,
                        "variant": variant,
                        "board_format": board_format,
                        "seed": seed,
                        "index": i,
                        "pos": pos.to_dict(),
                        "probs": sc.probs,
                        "label_mass": sc.label_mass,
                        "prompt_rules": shown.name,
                    }
                    f.write(json.dumps(rec) + "\n")
            tmp.replace(path)
            print(f"    saved {path.name} ({time.perf_counter() - start:.0f} s)", flush=True)
            written.append(path)
    return written
