"""Pseudobulk the VIPerturb-seq genome-wide K562 CRISPRi screen into a Replogle-bulk-style file.

Bradu, Blair, ... Satija, "Genome-wide single-cell perturbation screens with VIPerturb-seq"
(bioRxiv 2026.02.12.705613; Zenodo 10.5281/zenodo.18460279, CC BY 4.0). The genome-wide
experiment ships as three Seurat v5 objects (`genome_wide_bin{A,B,C}.RDS`), each holding every
non-targeting cell plus a disjoint third of the 18,886 perturbations: 10x Flex probe counts for
19,068 genes, one guide per cell, the target symbol in `meta.data$gene` (`NO-TARGET` for
controls). The objects are read without R through `rds2py`, which is not a project dependency:
run this with an environment that has `rds2py`, `scipy`, `anndata` and `pandas`.

Output rows are targets named `<i>_<SYMBOL>_P1P2_NA` (controls: `non-targeting`) holding the
mean UMI count per cell with `num_cells_filtered` behind each, var is the gene symbol with a
`gene_name` column — what `vcc26.pseudobulk.from_replogle_bulk` reads.

Usage: build_viperturb_bulk.py BIN.RDS [BIN.RDS ...] -o K562_viperturb_bulk_01.h5ad
"""

import argparse
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from rds2py import parse_rds

CONTROL = "NO-TARGET"


def log(*parts) -> None:
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def named(node: dict) -> dict:
    """An R named list / vector as a dict."""
    names = node["attributes"]["names"]["data"]
    return {str(n): node["data"][i] for i, n in enumerate(names)}


def read_bin(path: Path) -> tuple[sp.csc_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Counts [genes, cells] as CSC, the gene symbols, each cell's target symbol and its name."""
    t0 = time.time()
    obj = parse_rds(str(path))
    attrs = obj["attributes"]
    meta = named(attrs["meta.data"])
    target = np.asarray(meta["gene"]["data"]).astype(str)
    cell_names = np.asarray(attrs["meta.data"]["attributes"]["row.names"]["data"]).astype(str)
    rna = named(attrs["assays"])["RNA"]
    counts = named(rna["attributes"]["layers"])["counts"]["attributes"]
    genes = np.asarray(rna["attributes"]["features"]["attributes"]["dimnames"]["data"][0]["data"])
    shape = tuple(int(v) for v in counts["Dim"]["data"])
    x = np.asarray(counts["x"]["data"], dtype=np.float32)
    i = np.asarray(counts["i"]["data"])
    p = np.asarray(counts["p"]["data"])
    matrix = sp.csc_matrix((x, i, p), shape=shape)
    if shape != (len(genes), len(target)):
        raise RuntimeError(
            f"{path.name}: counts {shape} vs {len(genes)} genes x {len(target)} cells"
        )
    log(
        f"{path.name}: {shape[1]} cells x {shape[0]} genes, {matrix.nnz} non-zeros, "
        f"read in {time.time() - t0:.0f}s"
    )
    return matrix, genes.astype(str), target, cell_names


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("bins", nargs="+", type=Path)
    ap.add_argument("-o", "--output", type=Path, required=True)
    args = ap.parse_args()

    sums: dict[str, np.ndarray] = {}
    cells: dict[str, int] = {}
    genes_ref = None
    control_seen: set[str] = set()
    for path in args.bins:
        matrix, genes, target, names = read_bin(path)
        if genes_ref is None:
            genes_ref = genes
        elif not np.array_equal(genes, genes_ref):
            raise RuntimeError(f"{path.name}: gene order differs from {args.bins[0].name}")
        # Every bin carries the same control cells: count each one once.
        is_control = target == CONTROL
        fresh = ~is_control | ~np.isin(names, list(control_seen))
        control_seen.update(names[is_control])
        duplicates = int((~fresh).sum())
        keep = np.flatnonzero(fresh)
        symbols, codes = np.unique(target[keep], return_inverse=True)
        onehot = sp.csr_matrix(
            (np.ones(len(keep), dtype=np.float32), (keep, codes)),
            shape=(matrix.shape[1], len(symbols)),
        )
        part = np.asarray((matrix @ onehot).todense(), dtype=np.float64)  # [genes, targets]
        n_cells = np.bincount(codes, minlength=len(symbols))
        for j, s in enumerate(symbols):
            sums[s] = sums.get(s, 0) + part[:, j]
            cells[s] = cells.get(s, 0) + int(n_cells[j])
        log(
            f"{path.name}: {len(symbols)} targets, {int(is_control.sum())} control cells "
            f"({duplicates} already counted), median {int(np.median(n_cells))} cells/target"
        )
        del matrix, part

    targets = sorted(sums, key=lambda s: (s != CONTROL, s))
    counts = np.array([cells[t] for t in targets], dtype=np.float64)
    mean = np.stack([sums[t] / max(cells[t], 1) for t in targets]).astype(np.float32)
    symbol = ["non-targeting" if t == CONTROL else t for t in targets]
    obs = pd.DataFrame(
        {"num_cells_filtered": counts}, index=[f"{i}_{s}_P1P2_NA" for i, s in enumerate(symbol)]
    )
    var = pd.DataFrame({"gene_name": genes_ref}, index=genes_ref)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ad.AnnData(X=mean, obs=obs, var=var).write_h5ad(args.output)
    log(
        f"{args.output}: {len(targets) - 1} targets x {len(genes_ref)} genes, "
        f"{int(counts.sum())} cells ({cells[CONTROL]} control), median "
        f"{int(np.median(counts[1:]))} cells/target, median {np.median(mean.sum(1)):.0f} UMI/cell"
    )


if __name__ == "__main__":
    main()
