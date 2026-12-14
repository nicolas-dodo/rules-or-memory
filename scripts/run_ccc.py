"""Run the counterfactual comprehension check (yes/no questions on the rules), see src/rulesmem/ccc.py.

Uses the first --n positions of each variant (the same positions as the main experiment) and, for the
'own' questions, the moves saved by the main experiment in --main-results.

Examples:
    python scripts/run_ccc.py --models Qwen/Qwen3.5-0.8B Qwen/Qwen3.5-2B --n 100
    python scripts/run_ccc.py --models Qwen/Qwen3.5-4B --dtype bfloat16 --variants blocked_corner adjacent gravity --n 50 --main-results results_4b
    python scripts/run_ccc.py --models fake:rules fake:stubborn --n 30 --out /tmp/ccc   # test, no model needed
    # rule-only questions (boards empty or with one piece), each asked with the variant's and the classic rules
    python scripts/run_ccc.py --minimal --models Qwen/Qwen3.5-0.8B Qwen/Qwen3.5-2B --variants blocked_center blocked_corner adjacent gravity --out results_ccc_min
"""
import argparse

import _bootstrap  # noqa: F401
from rulesmem.ccc import run_check
from rulesmem.games import VARIANT_NAMES
from rulesmem.prompts import BOARD_FORMATS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--variants", nargs="+", default=list(VARIANT_NAMES), choices=list(VARIANT_NAMES))
    ap.add_argument("--n", type=int, default=100, help="positions per variant (the first n of the main experiment)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--board-format", choices=BOARD_FORMATS, default="list")
    ap.add_argument("--out", default="results_ccc")
    ap.add_argument("--main-results", default="results", help="folder of the main experiment (for the 'own' questions)")
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--minimal", action="store_true", help="rule-only questions on empty / one-piece boards")
    a = ap.parse_args()
    run_check(a.models, a.variants, a.n, a.seed, a.board_format, a.out, a.main_results,
              dtype=a.dtype, threads=a.threads, use_prefix_cache=not a.no_prefix_cache, overwrite=a.overwrite,
              minimal=a.minimal)


if __name__ == "__main__":
    main()
