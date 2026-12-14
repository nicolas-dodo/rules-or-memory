"""Pilot: do the models read a tic-tac-toe board at all?

Runs the classic game only, with both board formats, and compares the share of
legal moves with chance. In the classic game a model that reads the board
should be close to 100%; chance (uniform over the 9 cells) is about 55-60%.

If a model is not clearly above chance here, the variants will not tell us
anything about it, and we change the setup before running the real experiment.

Example:
    python scripts/pilot.py --models Qwen/Qwen3.5-0.8B Qwen/Qwen3.5-2B --n 100
"""
import argparse

import _bootstrap  # noqa: F401
from rulesmem.evaluate import load_annotated, summarise
from rulesmem.experiment import run_experiment
from rulesmem.prompts import BOARD_FORMATS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default="results_pilot")
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()

    for fmt in BOARD_FORMATS:
        run_experiment(a.models, ["classic"], a.n, 0, fmt, a.out, dtype=a.dtype, threads=a.threads)

    df, positions = load_annotated(a.out)
    s = summarise(df, positions)
    print("\n" + "=" * 72 + "\nPILOT RESULT (classic tic-tac-toe)\n" + "=" * 72)
    for _, r in s.iterrows():
        above = r["legal_lo"] > r["base_uniform"]
        print(
            f"{r['model']:<22} board={r['board_format']:<5} legal {r['legal_rate']:.2f} "
            f"[{r['legal_lo']:.2f}, {r['legal_hi']:.2f}]  chance {r['base_uniform']:.2f}  "
            f"mass on labels {r['label_mass']:.2f}  -> {'ABOVE chance' if above else 'NOT above chance'}"
        )
    print("\nIllegal choices in the classic game are always 'occupied cell' errors.")


if __name__ == "__main__":
    main()
