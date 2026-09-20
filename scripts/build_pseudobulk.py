"""Build the pseudobulk response table from support-set files and published pseudobulks.

Usage: uv run scripts/build_pseudobulk.py FILE.h5 [FILE.h5 ...] -o models/pseudobulk/NAME.npz
           [--replogle BULK.h5ad ...] [--targets pert_counts.csv]

Each support-set file is one context (Arc's competition_train.h5, k562_gwps.h5, ...); a row
is one (context, target) pseudobulk, streamed in row chunks like build_signatures.py. The
gene axis is the support set's. `--replogle` adds Replogle et al. 2022's `*_raw_bulk_01.h5ad`
files — the genome-scale K562 screen alone perturbs ~9.9k genes — and drops the support-set
contexts cut from the same experiments (after printing how well the two agree). A
`*_normalized_bulk_01.h5ad` next to a raw file supplies per-gene evidence (`min_evidence`).
`--targets` prints how many of a round's targets the table has measured somewhere.
Holding a context or a panel of targets out is done at training time, not here.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from vcc26.pseudobulk import (
    PseudobulkTable,
    agreement,
    from_h5,
    from_replogle_bulk,
    normalized_twin,
)

# published file -> the support-set context that is a subset of the same experiment
SAME_EXPERIMENT = {
    "K562_gwps_raw_bulk_01": "k562_gwps",
    "K562_essential_raw_bulk_01": "k562",
    "rpe1_raw_bulk_01": "rpe1",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--replogle", type=Path, nargs="*", default=[])
    parser.add_argument("--targets", type=Path, default=None, help="a pert_counts.csv")
    parser.add_argument("--chunk", type=int, default=5000, help="cells per read")
    args = parser.parse_args()

    parts = {}
    for path in args.files:
        part = from_h5(path, chunk=args.chunk)
        parts[part.context] = part
        print(f"{path}: {len(part.targets)} targets, {int(part.n_cells.sum())} perturbed cells")
    genes = next(iter(parts.values())).genes
    for path in args.replogle:
        twin = normalized_twin(path)
        bulk = from_replogle_bulk(path, genes, normalized=twin)
        print(
            f"{path}: {len(bulk.targets)} targets, {int(bulk.measured.sum())}/{len(genes)} genes "
            f"measured, {int(bulk.n_cells.sum())} perturbed cells"
            + (f"; evidence from {twin.name}" if twin else "; no normalized twin, no evidence")
        )
        twin = parts.pop(SAME_EXPERIMENT.get(bulk.context, ""), None)
        if twin is not None:
            shared, r = agreement(bulk, twin)
            print(f"  replaces {twin.context}: fold changes agree at r={r:.2f} on {shared} targets")
        parts[bulk.context] = bulk

    table = PseudobulkTable.concat(list(parts.values()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.save(args.output)
    with_evidence = 0 if table.evidence is None else int((~np.isnan(table.evidence)).any(1).sum())
    print(
        f"{args.output}: {len(table)} rows, {len(set(table.target))} distinct targets, "
        f"{len(table.contexts)} contexts x {len(table.genes)} genes, "
        f"{with_evidence} rows with evidence"
    )
    if args.targets:
        wanted = pd.read_csv(args.targets)["target_gene"]
        print(
            f"{args.targets}: {wanted.isin(set(table.target)).sum()}/{len(wanted)} targets measured"
        )


if __name__ == "__main__":
    main()
