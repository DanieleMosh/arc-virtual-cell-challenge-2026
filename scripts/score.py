"""Score a prediction on a holdout bundle with cell-eval2, on the leaderboard's scale.

Usage: uv run scripts/score.py PRED.h5ad --data data/holdout-<ctx> [-o PRED.scores]

Prints the scored table: one row per metric, `from_replicate` is the leaderboard's scale
(0 = the context's mean-response baseline, 1 = a replicate). See `vcc26.scoring`.
"""

import argparse
from pathlib import Path

import pandas as pd

from vcc26.scoring import score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pred", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("-o", "--output", type=Path, default=None)
    args = parser.parse_args()
    table = score(args.pred, args.data, args.output or args.pred.with_suffix(".scores"))
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
