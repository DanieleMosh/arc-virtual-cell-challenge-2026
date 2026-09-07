"""Build a prediction .h5ad for one baseline.

Usage: uv run scripts/predict.py <baseline> [--data DIR] [-o OUT.h5ad] [--seed N]
"""

import argparse
from pathlib import Path

from vcc26.baselines import BASELINES
from vcc26.bundle import Bundle
from vcc26.predict import blocks, write_prediction


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", choices=BASELINES)
    parser.add_argument("--data", type=Path, default=Path("data/validation"))
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    output = args.output or Path("predictions") / f"{args.baseline}.h5ad"

    bundle = Bundle.load(args.data)
    stream = blocks(bundle, BASELINES[args.baseline], seed=args.seed)
    n_cells, nnz = write_prediction(output, bundle.genes, stream)
    print(f"{output}: {n_cells} cells x {len(bundle.genes)} genes, nnz={nnz:,}")


if __name__ == "__main__":
    main()
