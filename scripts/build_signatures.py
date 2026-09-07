"""Build perturbation signatures from support-set files.

Usage: uv run scripts/build_signatures.py FILE.h5 [FILE.h5 ...] -o models/signatures/NAME.npz

Each file is one cell line (Arc's competition_train.h5, k562_gwps.h5, ...). Leave out the
context you want to score against locally, e.g. everything but hepg2.h5 for
`make score ROUND=holdout-hepg2`; `--drop-targets pert_counts.csv` also forgets that
holdout's targets, so the score reflects a panel the signatures never saw (the round's
situation: 17 of 300 validation targets occur in the support set). Streams the files in
row chunks; RAM stays at one chunk plus one [targets x genes] accumulator per file.
"""

import argparse
from pathlib import Path

import pandas as pd

from vcc26.signatures import combine, file_means


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--chunk", type=int, default=5000, help="cells per read")
    parser.add_argument("--drop-targets", type=Path, default=None, help="a pert_counts.csv")
    args = parser.parse_args()
    drop = set(pd.read_csv(args.drop_targets)["target_gene"]) if args.drop_targets else set()

    means = []
    for path in args.files:
        f = file_means(path, chunk=args.chunk).without(drop)
        means.append(f)
        print(f"{path}: {len(f.targets)} targets, {int(f.n_cells.sum())} perturbed cells")
    sig = combine(means)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sig.save(args.output)
    multi = int((sig.n_contexts > 1).sum())
    print(
        f"{args.output}: {len(sig.targets)} targets x {len(sig.genes)} genes, "
        f"{multi} targets seen in more than one context"
    )


if __name__ == "__main__":
    main()
