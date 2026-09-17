"""Build the pseudobulk response table from support-set files.

Usage: uv run scripts/build_pseudobulk.py FILE.h5 [FILE.h5 ...] -o models/pseudobulk/NAME.npz

Each file is one context (Arc's competition_train.h5, k562_gwps.h5, ...); a row is one
(context, target) pseudobulk. Streams the files in row chunks, like build_signatures.py.
Holding a context or a panel of targets out is done at training time, not here.
"""

import argparse
from pathlib import Path

from vcc26.pseudobulk import PseudobulkTable, from_h5


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--chunk", type=int, default=5000, help="cells per read")
    args = parser.parse_args()

    parts = []
    for path in args.files:
        part = from_h5(path, chunk=args.chunk)
        parts.append(part)
        print(f"{path}: {len(part.targets)} targets, {int(part.n_cells.sum())} perturbed cells")
    table = PseudobulkTable.concat(parts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.save(args.output)
    print(
        f"{args.output}: {len(table)} rows, {len(set(table.target))} distinct targets, "
        f"{len(table.contexts)} contexts x {len(table.genes)} genes"
    )


if __name__ == "__main__":
    main()
