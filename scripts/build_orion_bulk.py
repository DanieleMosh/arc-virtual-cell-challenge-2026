"""Pseudobulk one cell line of X-Atlas/Orion (Huang et al. 2025) from its Hugging Face shards.

Usage: uv run --with pyarrow scripts/build_orion_bulk.py HCT116|HEK293T --genes gene_names.csv
           -o data/orion/HCT116_orion_bulk_01.h5ad [--cache DIR] [--keep]

X-Atlas/Orion knocks down all 18,903 protein-coding genes in HCT116 and in HEK293T — the only
public genome-wide CRISPRi Perturb-seq besides Replogle's K562 screen, so the only other
measurements of most of a round's targets. The release is 126 GB of per-batch parquet shards
(`Xaira-Therapeutics/X-Atlas-Orion`, CC BY-NC-SA 4.0; cells as sparse token/count lists, a batch
holding a few cells of every target). Shards are fetched one at a time, their cells' counts
summed per target on the model's genes, and deleted; progress is checkpointed next to the
output, so an interrupted run resumes. The result has the layout of Replogle's published
`*_raw_bulk_01.h5ad` — mean UMI per cell per target, `num_cells_filtered`, `gene_name` — and
`build_pseudobulk.py --replogle` reads it like one.
"""

import argparse
import json
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.sparse as sp

REPO = "https://huggingface.co/datasets/Xaira-Therapeutics/X-Atlas-Orion"
CONTROL = "Non-Targeting"


def shard_names(line: str) -> list[str]:
    with urllib.request.urlopen(
        f"{REPO.replace('/datasets/', '/api/datasets/')}/tree/main/data"
    ) as r:
        names = [item["path"] for item in json.load(r)]
    return sorted(n for n in names if Path(n).name.startswith(f"{line}_"))


def fetch(rel: str, cache: Path) -> Path:
    out = cache / Path(rel).name
    if not out.exists():
        part = out.with_suffix(".part")
        urllib.request.urlretrieve(f"{REPO}/resolve/main/{rel}", part)
        part.rename(out)
    return out


def prefetched(pending: list[str], cache: Path, downloads: int) -> Iterator[tuple[str, Path]]:
    """(shard, local path) in order, up to 2 x `downloads` shards fetched ahead."""
    pool = ThreadPoolExecutor(max_workers=downloads)  # the download is the slow part
    ahead = {rel: pool.submit(fetch, rel, cache) for rel in pending[: 2 * downloads]}
    for n, rel in enumerate(pending):
        path = ahead.pop(rel).result()
        if n + 2 * downloads < len(pending):
            nxt = pending[n + 2 * downloads]
            ahead[nxt] = pool.submit(fetch, nxt, cache)
        yield rel, path


def token_columns(genes: list[str], cache: Path) -> np.ndarray:
    """Each Orion gene token's column on the model's gene axis (-1: not on it)."""
    meta = pq.read_table(fetch("metadata/gene_metadata.parquet", cache)).to_pandas()
    index = {g: i for i, g in enumerate(genes)}
    columns = np.full(int(meta["gene_token_id"].max()) + 1, -1)
    columns[meta["gene_token_id"]] = [index.get(g, -1) for g in meta["gene_name"].astype(str)]
    return columns


def shard_sums(
    path: Path, columns: np.ndarray, n_genes: int
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """(targets, summed counts [targets x genes], cells per target) of one shard's kept cells."""
    table = pq.read_table(
        path, columns=["gene_token_id", "gene_expression", "gene_target", "pass_guide_filter"]
    )
    keep = table["pass_guide_filter"].to_numpy() == 1
    tokens, counts = (
        table["gene_token_id"].combine_chunks(),
        table["gene_expression"].combine_chunks(),
    )
    x = sp.csr_matrix(
        (counts.values.to_numpy(), tokens.values.to_numpy(), tokens.offsets.to_numpy()),
        shape=(len(table), len(columns)),
    )[keep]
    labels = table["gene_target"].to_numpy(zero_copy_only=False).astype(str)[keep]
    names, codes = np.unique(labels, return_inverse=True)
    onehot = sp.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))))
    per_token = (onehot @ x).tocsc()[:, columns >= 0]
    sums = np.zeros((len(names), n_genes))
    np.add.at(sums.T, columns[columns >= 0], per_token.T.toarray())
    return list(names), sums, np.bincount(codes).astype(np.int64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("line", choices=["HCT116", "HEK293T"])
    parser.add_argument("--genes", type=Path, required=True, help="the model's gene_names.csv")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument(
        "--cache", type=Path, default=None, help="where shards land (default: by -o)"
    )
    parser.add_argument("--keep", action="store_true", help="keep the shards after summing them")
    parser.add_argument("--downloads", type=int, default=4, help="shards fetched at a time")
    args = parser.parse_args()
    cache = args.cache or args.output.parent / "shards"
    cache.mkdir(parents=True, exist_ok=True)

    genes = pd.read_csv(args.genes, header=None)[0].astype(str).tolist()
    columns = token_columns(genes, cache)
    measured = np.zeros(len(genes), dtype=bool)
    measured[columns[columns >= 0]] = True

    state = args.output.with_suffix(".partial.npz")
    done, rows, sums, cells = [], {}, np.zeros((0, len(genes))), np.zeros(0, dtype=np.int64)
    if state.exists():
        saved = np.load(state, allow_pickle=False)
        done, sums, cells = list(saved["done"]), saved["sums"], saved["cells"]
        rows = {t: i for i, t in enumerate(saved["targets"])}
    shards = shard_names(args.line)
    pending = [rel for rel in shards if rel not in done]
    for n, (rel, path) in enumerate(prefetched(pending, cache, args.downloads)):
        names, part, count = shard_sums(path, columns, len(genes))
        new = [t for t in names if t not in rows]
        rows.update({t: len(rows) + i for i, t in enumerate(new)})
        sums = np.vstack([sums, np.zeros((len(new), len(genes)))])
        cells = np.concatenate([cells, np.zeros(len(new), dtype=np.int64)])
        at = np.array([rows[t] for t in names])
        sums[at] += part
        cells[at] += count
        done.append(rel)
        if not args.keep:
            path.unlink()
        if (n + 1) % 10 == 0 or n + 1 == len(pending):
            np.savez(
                state, done=np.array(done), sums=sums, cells=cells, targets=np.array(list(rows))
            )
        print(
            f"{rel}: {int(count.sum())} cells; {len(done)}/{len(shards)} shards, "
            f"{len(rows)} targets, {int(cells.sum())} cells",
            flush=True,
        )

    targets = list(rows)
    symbol = ["non-targeting" if t == CONTROL else t for t in targets]
    obs = pd.DataFrame(
        {"num_cells_filtered": cells.astype(np.float64)},
        index=[f"{i}_{s}_P1P2_NA" for i, s in enumerate(symbol)],
    )
    var = pd.DataFrame({"gene_name": np.array(genes)[measured]}, index=np.array(genes)[measured])
    mean = (sums / np.maximum(cells, 1)[:, None])[:, measured].astype(np.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ad.AnnData(X=mean, obs=obs, var=var).write_h5ad(args.output)
    state.unlink(missing_ok=True)
    n_genes, n_cells = int(measured.sum()), int(cells.sum())
    print(f"{args.output}: {len(targets)} targets x {n_genes} genes, {n_cells} cells")


if __name__ == "__main__":
    main()
