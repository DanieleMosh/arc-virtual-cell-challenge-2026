"""Fit the expression-calibration curve of a pseudobulk table (`vcc26.calibrate`).

Usage: uv run scripts/fit_calibration.py --table models/pseudobulk/all.npz \
           [--exclude CONTEXT ...] [--bins 10] -o models/calibration/all.npz

Every context left in the table is a destination; `--exclude` drops the one being scored so the
curve never saw it (`not-<ctx>.npz`). Prints each destination's curve and the mean.
"""

import argparse
from pathlib import Path

import numpy as np

from vcc26.calibrate import N_BINS, Calibration, expression_curve
from vcc26.pseudobulk import PseudobulkTable


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--exclude", nargs="*", default=[], help="contexts left out entirely")
    parser.add_argument("--bins", type=int, default=N_BINS)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()

    table = PseudobulkTable.load(args.table).exclude(set(args.exclude))
    destinations = [c for i, c in enumerate(table.contexts) if (table.context == i).any()]
    fmt = lambda v: " ".join(f"{x:5.2f}" for x in v)  # noqa: E731
    for name in destinations:
        print(f"{name:30s} {fmt(expression_curve(table, [name], args.bins))}", flush=True)
    curve = expression_curve(table, destinations, args.bins)
    print(f"{'mean of ' + str(len(destinations)):30s} {fmt(curve)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Calibration(curve, destinations).save(args.output)
    print(f"{args.output}: {len(curve)} bins, mean {np.mean(curve):.3f}, fit on {destinations}")


if __name__ == "__main__":
    main()
