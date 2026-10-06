"""Build the pseudobulk response table from support-set files and published pseudobulks.

Usage: uv run scripts/build_pseudobulk.py FILE.h5 [FILE.h5 ...] -o models/pseudobulk/NAME.npz
           [--replogle BULK.h5ad ...] [--singlecell SCREEN.h5ad ...] [--targets pert_counts.csv]

Each support-set file is one context (Arc's competition_train.h5, k562_gwps.h5, ...); a row
is one (context, target) pseudobulk, streamed in row chunks like build_signatures.py. The
gene axis is the support set's. `--replogle` adds Replogle et al. 2022's `*_raw_bulk_01.h5ad`
files — the genome-scale K562 screen alone perturbs ~9.9k genes — and drops the support-set
contexts cut from the same experiments (after printing how well the two agree).
`--singlecell` does the same for published raw single-cell screens (`*_raw_singlecell_01.h5ad`;
Nadig et al. 2025 knock down 2,393 essential genes in HepG2 and in Jurkat, of which the support
set carries 69 each) — a target measured in more cell lines transfers better to a new one.
`--targets` prints how many of a round's targets the table has measured somewhere;
`--drop-targets` removes a panel so a rehearsal exercises the unmeasured path.
Holding a context or a panel of targets out is done at training time, not here.
"""

import argparse
from pathlib import Path

import pandas as pd

from vcc26.pseudobulk import (
    PseudobulkTable,
    agreement,
    from_h5,
    from_replogle_bulk,
    from_singlecell,
)

# published file -> the support-set context that is a subset of the same experiment
SAME_EXPERIMENT = {
    "K562_gwps_raw_bulk_01": "k562_gwps",
    "K562_essential_raw_bulk_01": "k562",
    "rpe1_raw_bulk_01": "rpe1",
    "hepg2_raw_singlecell_01": "hepg2",
    "jurkat_raw_singlecell_01": "jurkat",
}


def read_screen(path: Path, genes: list[str]):
    """A raw single-cell screen; a GEO file name carries its series accession in front."""
    stem = path.stem
    context = stem.split("_", 1)[1] if stem.startswith("GSE") else stem
    return from_singlecell(path, genes, context)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--replogle", type=Path, nargs="*", default=[])
    parser.add_argument("--singlecell", type=Path, nargs="*", default=[])
    parser.add_argument("--targets", type=Path, default=None, help="a pert_counts.csv")
    parser.add_argument(
        "--drop-targets",
        type=Path,
        default=None,
        help="a pert_counts.csv whose targets the table must NOT contain, so a holdout's "
        "panel falls to the predictor's fallback -- the final round's unmeasured case",
    )
    parser.add_argument("--chunk", type=int, default=5000, help="cells per read")
    args = parser.parse_args()

    parts = {}
    for path in args.files:
        part = from_h5(path, chunk=args.chunk)
        parts[part.context] = part
        print(f"{path}: {len(part.targets)} targets, {int(part.n_cells.sum())} perturbed cells")
    genes = next(iter(parts.values())).genes
    published = [(p, from_replogle_bulk) for p in args.replogle]
    published += [(p, read_screen) for p in args.singlecell]
    for path, read in published:
        bulk = read(path, genes)
        print(
            f"{path}: {len(bulk.targets)} targets, {int(bulk.measured.sum())}/{len(genes)} genes "
            f"measured, {int(bulk.n_cells.sum())} perturbed cells"
        )
        twin = parts.pop(SAME_EXPERIMENT.get(bulk.context, ""), None)
        if twin is not None:
            shared, r = agreement(bulk, twin)
            print(f"  replaces {twin.context}: fold changes agree at r={r:.2f} on {shared} targets")
        parts[bulk.context] = bulk

    table = PseudobulkTable.concat(list(parts.values()))
    if args.drop_targets:
        drop = set(pd.read_csv(args.drop_targets)["target_gene"])
        before = len(table)
        table = table.without(drop)
        print(f"dropped {before - len(table)} rows of {len(drop)} held-out targets")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.save(args.output)
    print(
        f"{args.output}: {len(table)} rows, {len(set(table.target))} distinct targets, "
        f"{len(table.contexts)} contexts x {len(table.genes)} genes"
    )
    if args.targets:
        wanted = pd.read_csv(args.targets)["target_gene"]
        print(
            f"{args.targets}: {wanted.isin(set(table.target)).sum()}/{len(wanted)} targets measured"
        )


if __name__ == "__main__":
    main()
