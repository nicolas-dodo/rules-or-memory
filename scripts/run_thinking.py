"""Reasoning mode: same positions and prompts as the main experiment, with thinking enabled (see
src/rulesmem/thinking.py). Slow on a CPU: each answer is generated token by token. The run can be stopped
(Ctrl+C) and started again with the same command: positions already saved are skipped. If the model has not
closed its reasoning within --max-new-tokens, the program closes it and reads the answer token (budget forcing).

Example:
    python scripts/run_thinking.py --model Qwen/Qwen3.5-2B --variants blocked_corner --n 25
"""
import argparse

import _bootstrap  # noqa: F401
from rulesmem.games import VARIANT_NAMES
from rulesmem.thinking import run_thinking


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--variants", nargs="+", default=["classic", "blocked_corner"], choices=list(VARIANT_NAMES))
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--board-format", default="list")
    ap.add_argument("--out", default="results_thinking")
    ap.add_argument("--max-new-tokens", type=int, default=2048, help="reasoning budget; beyond it the reasoning is closed for the model")
    ap.add_argument("--greedy", action="store_true", help="greedy decoding (discouraged for thinking mode: it loops)")
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    run_thinking(a.model, a.variants, a.n, a.seed, a.board_format, a.out, a.max_new_tokens, a.dtype, a.threads, greedy=a.greedy)


if __name__ == "__main__":
    main()
