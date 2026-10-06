"""Build a scorable bundle from a held-out support-set context.

Usage: uv run scripts/make_holdout.py SUPPORT_SET/hepg2.h5 -o data/holdout-hepg2
           [--n-targets 300] [--n-cells 400] [--n-controls 18400] [--seed 0] [--umi-per-cell 0]

Writes `context_<name>.h5ad` (controls), `gene_names.csv`, `pert_counts.csv` — a bundle
`make predict ROUND=holdout-<name>` consumes unchanged — plus `real.h5ad`, the reference
`make score` compares against.
"""

import argparse
from pathlib import Path

from vcc26.holdout import HoldoutSpec, build


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="support-set file, e.g. hepg2.h5")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--name", default=None, help="context name (default: file stem)")
    parser.add_argument("--n-targets", type=int, default=HoldoutSpec.n_targets)
    parser.add_argument("--n-cells", type=int, default=HoldoutSpec.n_cells)
    parser.add_argument("--min-cells", type=int, default=HoldoutSpec.min_cells)
    parser.add_argument("--n-controls", type=int, default=HoldoutSpec.n_controls)
    parser.add_argument("--seed", type=int, default=HoldoutSpec.seed)
    parser.add_argument(
        "--umi-per-cell",
        type=int,
        default=HoldoutSpec.umi_per_cell,
        help="thin to this median library size (the round's cells are ~20100; 0 = keep)",
    )
    args = parser.parse_args()

    spec = HoldoutSpec(
        args.n_targets, args.n_cells, args.min_cells, args.n_controls, args.seed, args.umi_per_cell
    )
    summary = build(args.source, args.output, args.name or args.source.stem, spec)
    print(f"{args.output}: " + ", ".join(f"{k}={v}" for k, v in summary.items()))


if __name__ == "__main__":
    main()
