"""Keep one X-Atlas/Orion line's single cells of a panel of targets, as a raw screen to hold out.

Usage: uv run --extra state scripts/build_orion_cells.py HEK293T
           --panel data/validation/pert_counts.csv --genes data/validation/gene_names.csv
           -o data/orion/HEK293T_orion_cells.h5ad [--n-controls 18400] [--cache DIR] [--keep]

A holdout that looks like the round is an unseen cell line, screened genome-wide, on the round's
own (mostly non-essential) targets; Orion's HEK293T and HCT116 screens are the only such lines
besides K562. The line's shards stream through as in `build_orion_bulk.py`. Each keeps its cells
of the panel's targets that pass the guide filter, plus Non-Targeting cells: the line's
`n_controls` lowest by a hash of the barcode, a uniform sample that no shard order changes.
Each shard's cells land in `<output>.parts/` until the output is written, so an interrupted run
resumes. The output holds counts on the model's genes that Orion measures and a `target_gene`
column (controls `non-targeting`): `make_holdout.py` splits it into a bundle and its reference.
"""

import argparse
import shutil
from collections.abc import Iterable
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.sparse as sp
from build_orion_bulk import CONTROL, prefetched, shard_names, token_columns

LABEL = "non-targeting"  # the round's control label


def shard_cells(path: Path, columns: np.ndarray, n_genes: int, panel: set[str]) -> dict:
    """A shard's panel and control cells that pass the guide filter: counts on the model's genes
    (tokens of one gene summed), target, barcode, and the barcode's sampling key."""
    table = pq.read_table(
        path,
        columns=[
            "gene_token_id",
            "gene_expression",
            "gene_target",
            "pass_guide_filter",
            "cell_barcode",
        ],
    )
    labels = table["gene_target"].to_numpy(zero_copy_only=False).astype(str)
    keep = (table["pass_guide_filter"].to_numpy() == 1) & (
        (labels == CONTROL) | np.isin(labels, list(panel))
    )
    tokens, counts = (
        table["gene_token_id"].combine_chunks(),
        table["gene_expression"].combine_chunks(),
    )
    on_axis = np.flatnonzero(columns >= 0)
    x = sp.csr_matrix(
        (counts.values.to_numpy(), tokens.values.to_numpy(), tokens.offsets.to_numpy()),
        shape=(len(table), len(columns)),
    )[keep][:, on_axis]
    x = sp.csr_matrix(
        (x.data.astype(np.float32), columns[on_axis][x.indices].astype(np.int32), x.indptr),
        shape=(x.shape[0], n_genes),
    )
    x.sum_duplicates()
    barcodes = table["cell_barcode"].to_numpy(zero_copy_only=False).astype(str)[keep]
    return {
        "x": x,
        "target": np.where(labels[keep] == CONTROL, LABEL, labels[keep]),
        "barcode": barcodes,
        "key": pd.util.hash_array(barcodes.astype(object)),
    }


def lowest_keys(parts: Path, n: int) -> np.ndarray:
    """The n lowest control keys over the shards already kept."""
    keys = [np.zeros(0, np.uint64)]
    for p in sorted(parts.glob("*.npz")):
        z = np.load(p)
        keys.append(z["key"][z["target"] == LABEL])
    return np.sort(np.concatenate(keys))[:n]


def collect(
    shards: Iterable[tuple[str, Path]],
    parts: Path,
    columns: np.ndarray,
    n_genes: int,
    panel: set[str],
    n_controls: int,
    keep_shards: bool = False,
) -> None:
    """Write each shard's cells to `parts/<shard>.npz`: all panel cells, and the controls that
    are still among the `n_controls` lowest keys — a superset of the line's final sample."""
    parts.mkdir(parents=True, exist_ok=True)
    lowest = lowest_keys(parts, n_controls)
    for rel, path in shards:
        cells = shard_cells(path, columns, n_genes, panel)
        control = cells["target"] == LABEL
        lowest = np.sort(np.concatenate([lowest, cells["key"][control]]))[:n_controls]
        cut = lowest[-1] if len(lowest) == n_controls else np.iinfo(np.uint64).max
        rows = ~control | (cells["key"] <= cut)
        x = cells["x"][rows]
        out = parts / f"{Path(rel).stem}.npz"
        tmp = out.with_suffix(".tmp")
        with open(tmp, "wb") as f:  # a file handle: savez would append .npz to the path
            np.savez_compressed(
                f,
                data=x.data,
                indices=x.indices,
                indptr=x.indptr,
                shape=np.array(x.shape),
                **{k: cells[k][rows] for k in ("target", "barcode", "key")},
            )
        tmp.rename(out)
        if not keep_shards:
            path.unlink()
        print(
            f"{rel}: {int((~control).sum())} panel cells, {int(rows[control].sum())} controls kept",
            flush=True,
        )


def assemble(parts: Path, genes: list[str], n_controls: int) -> ad.AnnData:
    """The kept panel cells and the line's `n_controls` lowest-key controls, in shard order."""
    cut = lowest_keys(parts, n_controls)[-1]
    xs, obs = [], []
    for p in sorted(parts.glob("*.npz")):
        z = np.load(p)
        x = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
        rows = (z["target"] != LABEL) | (z["key"] <= cut)
        xs.append(x[rows])
        obs.append(pd.DataFrame({"target_gene": z["target"][rows]}, index=z["barcode"][rows]))
    return ad.AnnData(
        X=sp.vstack(xs, format="csr"),
        obs=pd.concat(obs),
        var=pd.DataFrame(index=pd.Index(genes, name="gene")),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("line", choices=["HCT116", "HEK293T"])
    parser.add_argument("--panel", type=Path, required=True, help="pert_counts.csv of the targets")
    parser.add_argument("--genes", type=Path, required=True, help="the model's gene_names.csv")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--n-controls", type=int, default=18_400)
    parser.add_argument(
        "--cache", type=Path, default=None, help="where shards land (default: by -o)"
    )
    parser.add_argument("--keep", action="store_true", help="keep the shards after reading them")
    parser.add_argument("--downloads", type=int, default=4, help="shards fetched at a time")
    args = parser.parse_args()
    cache = args.cache or args.output.parent / "shards"
    cache.mkdir(parents=True, exist_ok=True)
    parts = args.output.with_suffix(".parts")

    genes = pd.read_csv(args.genes, header=None)[0].astype(str).to_numpy()
    columns = token_columns(list(genes), cache)
    measured = np.zeros(len(genes), dtype=bool)
    measured[columns[columns >= 0]] = True
    columns = np.where(columns >= 0, (np.cumsum(measured) - 1)[columns], -1)  # measured genes
    panel = set(pd.read_csv(args.panel)["target_gene"].astype(str))

    shards = shard_names(args.line)
    done = {p.stem for p in parts.glob("*.npz")}
    pending = [rel for rel in shards if Path(rel).stem not in done]
    print(f"{args.line}: {len(shards)} shards, {len(pending)} to go; panel of {len(panel)}")
    collect(
        prefetched(pending, cache, args.downloads),
        parts,
        columns,
        int(measured.sum()),
        panel,
        args.n_controls,
        args.keep,
    )

    cells = assemble(parts, genes[measured].tolist(), args.n_controls)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cells.write_h5ad(args.output)
    shutil.rmtree(parts)
    per_target = cells.obs["target_gene"].value_counts().drop(LABEL)
    print(
        f"{args.output}: {len(per_target)}/{len(panel)} panel targets "
        f"(cells min {per_target.min()}, median {int(per_target.median())}), "
        f"{int((cells.obs['target_gene'] == LABEL).sum())} controls, {cells.n_vars} genes"
    )


if __name__ == "__main__":
    main()
