"""Build a prediction .h5ad for one baseline.

Usage: uv run scripts/predict.py <baseline> [--data DIR] [-o OUT.h5ad] [--seed N]
"""

import argparse
from pathlib import Path

from vcc26.baselines import BASELINES
from vcc26.bundle import Bundle
from vcc26.predict import build_prediction


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", choices=BASELINES)
    parser.add_argument("--data", type=Path, default=Path("data/validation"))
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    output = args.output or Path("predictions") / f"{args.baseline}.h5ad"

    bundle = Bundle.load(args.data)
    pred = build_prediction(bundle, BASELINES[args.baseline], seed=args.seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    pred.write_h5ad(output)
    print(f"{output}: {pred.n_obs} cells x {pred.n_vars} genes, nnz={pred.X.nnz:,}")


if __name__ == "__main__":
    main()
