"""Run the main experiment: models x rule variants x positions.

Examples:
    python scripts/run_experiment.py --models Qwen/Qwen3.5-0.8B Qwen/Qwen3.5-2B --n 200
    python scripts/run_experiment.py --models fake:random fake:stubborn --n 50   # test, no model needed
    # control: positions of each variant, prompt with the classic rules
    python scripts/run_experiment.py --models Qwen/Qwen3.5-2B --variants blocked_corner adjacent gravity --prompt-rules classic --out results_control
"""
import argparse

import _bootstrap  # noqa: F401
from rulesmem.experiment import run_experiment
from rulesmem.games import VARIANT_NAMES
from rulesmem.prompts import BOARD_FORMATS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--variants", nargs="+", default=list(VARIANT_NAMES), choices=list(VARIANT_NAMES))
    ap.add_argument("--n", type=int, default=200, help="positions per variant")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--board-format", choices=BOARD_FORMATS, default="list")
    ap.add_argument("--out", default="results")
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--prompt-rules", default=None, choices=list(VARIANT_NAMES),
                    help="control run: state these rules in the prompt instead of the variant's (e.g. classic)")
    a = ap.parse_args()
    run_experiment(
        a.models, a.variants, a.n, a.seed, a.board_format, a.out,
        dtype=a.dtype, threads=a.threads, use_prefix_cache=not a.no_prefix_cache, overwrite=a.overwrite,
        prompt_rules=a.prompt_rules,
    )


if __name__ == "__main__":
    main()
