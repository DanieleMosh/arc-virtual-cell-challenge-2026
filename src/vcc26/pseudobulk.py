"""Pseudobulk response table: one row per (context, target) — what the models learn from.

A row is the target's pseudobulk profile in one context (= one cell line): its cells'
summed counts, as counts per 10k. The response is the log ratio to the context's control
pseudobulk, `log((mean + eps) / (control + eps))` — a fold change, so it can be applied to
any context's cells as a rate (`vcc26.counts`), and it is the same quantity a published
pseudobulk file yields. (A difference of mean log1p values depends on depth and sparsity and
cannot be turned back into a rate.) `measured` marks the genes a source covers, since
sources other than the support set measure fewer genes than the model axis.
"""

from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import scipy.sparse as sp

from vcc26.holdout import to_counts
from vcc26.signatures import CONTROL, grouped_sums

TARGET_SUM = 1e4
EPS = 1.0  # pseudocount, in counts per 10k


def cp10k(sums: np.ndarray) -> np.ndarray:
    """Summed counts [rows x genes] -> counts per 10k of each row."""
    return sums * (TARGET_SUM / np.maximum(sums.sum(-1, keepdims=True), 1.0))


@dataclass(frozen=True)
class Pseudobulk:
    """One context: a pseudobulk profile per target, and the controls'."""

    context: str
    genes: list[str]
    targets: list[str]
    mean: np.ndarray  # [targets, genes] counts per 10k
    n_cells: np.ndarray  # [targets]
    control: np.ndarray  # [genes] counts per 10k
    measured: np.ndarray  # [genes] bool


def from_h5(path: Path | str, chunk: int = 5000) -> Pseudobulk:
    """Pseudobulks of a support-set file (log1p of raw counts, or counts), streamed."""
    path = Path(path)
    genes, names, sums, counts = grouped_sums(path, to_counts, chunk)
    keep = [i for i, g in enumerate(names) if g != CONTROL]
    return Pseudobulk(
        path.stem,
        genes,
        [names[i] for i in keep],
        cp10k(sums[keep]).astype(np.float32),
        counts[keep].astype(np.int64),
        cp10k(sums[names.index(CONTROL)]).astype(np.float32),
        np.ones(len(genes), dtype=bool),
    )


def from_replogle_bulk(path: Path | str, genes: list[str], min_cells: int = 20) -> Pseudobulk:
    """A published pseudobulk file of Replogle et al. 2022 (`*_raw_bulk_01.h5ad`), on `genes`.

    Rows are guide pairs named `<id>_<SYMBOL>_<promoter>_<ENSG>` (controls: `non-targeting`)
    holding the mean UMI count per cell, with `num_cells_filtered` cells behind each; var is
    Ensembl ids with a `gene_name` column. Rows of one target are merged by cell count, as
    are the controls; genes are matched to `genes` by symbol (repeated symbols summed), and
    the ones the file does not measure are flagged in `measured`. Counts per 10k are taken
    over the measured genes, which leaves fold changes as they are.
    """
    path = Path(path)
    adata = ad.read_h5ad(path)
    symbol = np.array([name.split("_")[1] for name in adata.obs_names])
    cells = np.nan_to_num(adata.obs["num_cells_filtered"].to_numpy(dtype=np.float64))
    index = {g: i for i, g in enumerate(genes)}
    cols = np.array([index.get(g, -1) for g in adata.var["gene_name"].astype(str)])
    sums = np.zeros((adata.n_obs, len(genes)))
    x = np.nan_to_num(np.asarray(adata.X, dtype=np.float64)) * cells[:, None]
    np.add.at(sums.T, cols[cols >= 0], x.T[cols >= 0])
    measured = np.zeros(len(genes), dtype=bool)
    measured[cols[cols >= 0]] = True

    targets = sorted(set(symbol[(symbol != CONTROL) & (cells >= 1)]))
    row_of = {t: i for i, t in enumerate(targets)}
    merged, n_cells = np.zeros((len(targets), len(genes))), np.zeros(len(targets))
    for i, t in enumerate(symbol):
        if t in row_of:
            merged[row_of[t]] += sums[i]
            n_cells[row_of[t]] += cells[i]
    keep = n_cells >= min_cells
    return Pseudobulk(
        path.stem,
        genes,
        [t for t, k in zip(targets, keep, strict=True) if k],
        cp10k(merged[keep]).astype(np.float32),
        n_cells[keep].astype(np.int64),
        cp10k(sums[symbol == CONTROL].sum(0)).astype(np.float32),
        measured,
    )


def from_de_stats(
    path: Path | str,
    genes: list[str],
    condition: str,
    min_cells: int = 20,
    require_ontarget: bool = True,
) -> Pseudobulk:
    """A published per-target differential-expression table as a `Pseudobulk`.

    Written for `GWCD4i.DE_stats.h5ad` (Zhu et al. 2026, genome-scale CRISPRi in primary
    human CD4+ T cells), which ships fold changes rather than counts: `layers/log_fc` is
    [target x condition, genes] natural-log fold change against that condition's controls.

    The rest of the pipeline reads counts and derives fold changes with
    `lfc() = log((mean + EPS) / (control + EPS))`, so the published values are inverted
    through that relation against a flat pseudo-control of `EPS`: `mean = 2 * EPS * exp(lfc)
    - EPS` reproduces `lfc` exactly. A mean cannot go negative, which puts a floor of
    `log(0.5) = -0.693` on a representable decrease; stronger decreases (about 3% of values)
    are clipped there. The count model clips at +-3 regardless.

    `condition` picks one of the file's culture conditions (`Rest`, `Stim8hr`, `Stim48hr`).
    With `require_ontarget`, rows whose knockdown was not significant, whose target is not
    expressed, or which are flagged for distal off-target activity are dropped: the file
    scores those itself and they are not measurements of the intended perturbation.
    """
    path = Path(path)
    with h5py.File(path, "r") as f:
        obs = f["obs"]
        cond = _categorical(obs["culture_condition"])
        target = _categorical(obs["target_contrast_gene_name"])
        keep = cond == condition
        if require_ontarget:
            keep &= obs["ontarget_significant"][:].astype(bool)
            keep &= ~obs["low_target_gex"][:].astype(bool)
            keep &= ~obs["distal_offtarget_flag"][:].astype(bool)
        keep &= np.nan_to_num(obs["n_cells_target"][:]) >= min_cells
        keep &= target != CONTROL
        rows = np.flatnonzero(keep)
        if not len(rows):
            raise ValueError(f"{path}: no rows for condition {condition!r}")
        cells = np.nan_to_num(obs["n_cells_target"][:][rows])
        symbol = target[rows]
        names = np.asarray(f["var"]["gene_name"].asstr()[:])
        log_fc = f["layers/log_fc"][rows]

    index = {g: i for i, g in enumerate(genes)}
    cols = np.array([index.get(g, -1) for g in names])
    measured = np.zeros(len(genes), dtype=bool)
    measured[cols[cols >= 0]] = True

    # one row per target: the cell-weighted mean of its rows' fold changes. `cols` maps a
    # source column to the model axis, so both sides are indexed by it in the same order.
    src = np.flatnonzero(cols >= 0)
    dst = cols[src]
    targets = sorted(set(symbol.tolist()))
    row_of = {t: i for i, t in enumerate(targets)}
    total = np.zeros((len(targets), len(genes)))
    weight = np.zeros(len(targets))
    values = np.nan_to_num(np.asarray(log_fc, dtype=np.float64)[:, src])
    for i, t in enumerate(symbol):
        total[row_of[t], dst] += values[i] * cells[i]
        weight[row_of[t]] += cells[i]
    lfc = total / np.maximum(weight, 1e-12)[:, None]

    floor = np.log(EPS / (EPS + EPS))  # a mean of 0 against a pseudo-control of EPS
    mean = 2 * EPS * np.exp(np.maximum(lfc, floor)) - EPS
    return Pseudobulk(
        f"{path.stem}_{condition}",
        genes,
        targets,
        np.maximum(mean, 0.0).astype(np.float32),
        weight.astype(np.int64),
        np.full(len(genes), EPS, dtype=np.float32),
        measured,
    )


def _categorical(group) -> np.ndarray:
    """An AnnData obs column as strings, stored as a categorical or as a plain array."""
    if isinstance(group, h5py.Group):  # {categories, codes}
        return np.asarray(group["categories"].asstr()[:])[group["codes"][:]]
    return np.asarray(group.asstr()[:])


def from_singlecell(
    path: Path | str,
    genes: list[str],
    context: str,
    pert_col: str = "gene",
    min_cells: int = 20,
    chunk: int = 5000,
) -> Pseudobulk:
    """A published raw single-cell screen (`*_raw_singlecell_01.h5ad` of Replogle et al. 2022 or
    Nadig et al. 2025), on `genes`, streamed in row chunks.

    obs[`pert_col`] names each cell's target symbol (controls: `non-targeting`); var is Ensembl
    ids with a `gene_name` column. Counts are summed per target, genes matched to `genes` by
    symbol as in `from_replogle_bulk`; targets with fewer than `min_cells` cells are dropped.
    """
    adata = ad.read_h5ad(path, backed="r")
    labels = adata.obs[pert_col].astype(str).to_numpy()
    names = sorted(set(labels))
    if CONTROL not in names:
        raise ValueError(f"{path}: no '{CONTROL}' cells in obs['{pert_col}']")
    code = {g: i for i, g in enumerate(names)}
    codes = np.array([code[g] for g in labels])
    symbols = adata.var["gene_name"] if "gene_name" in adata.var else adata.var_names
    index = {g: i for i, g in enumerate(genes)}
    cols = np.array([index.get(g, -1) for g in symbols.astype(str)])
    raw = np.zeros((len(names), adata.n_vars))
    for start in range(0, adata.n_obs, chunk):
        stop = min(start + chunk, adata.n_obs)
        onehot = sp.csr_matrix(
            (np.ones(stop - start), (codes[start:stop], np.arange(stop - start))),
            shape=(len(names), stop - start),
        )
        raw += onehot @ sp.csr_matrix(adata[start:stop].to_memory().X)
    adata.file.close()
    sums = np.zeros((len(names), len(genes)))
    np.add.at(sums.T, cols[cols >= 0], raw.T[cols >= 0])
    measured = np.zeros(len(genes), dtype=bool)
    measured[cols[cols >= 0]] = True
    n_cells = np.bincount(codes, minlength=len(names))
    keep = [i for i, g in enumerate(names) if g != CONTROL and n_cells[i] >= min_cells]
    return Pseudobulk(
        context,
        genes,
        [names[i] for i in keep],
        cp10k(sums[keep]).astype(np.float32),
        n_cells[keep].astype(np.int64),
        cp10k(sums[code[CONTROL]]).astype(np.float32),
        measured,
    )


def agreement(a: Pseudobulk, b: Pseudobulk, min_cells: int = 50) -> tuple[int, float]:
    """(shared targets, median Pearson of their fold changes) over the genes both measure."""
    ta, tb = PseudobulkTable.concat([a]), PseudobulkTable.concat([b])
    genes = a.measured & b.measured
    shared = [
        t
        for t in sorted(set(a.targets) & set(b.targets))
        if min(a.n_cells[a.targets.index(t)], b.n_cells[b.targets.index(t)]) >= min_cells
    ]
    la, lb = ta.lfc()[:, genes], tb.lfc()[:, genes]
    scores = [np.corrcoef(la[a.targets.index(t)], lb[b.targets.index(t)])[0, 1] for t in shared]
    return len(shared), float(np.median(scores)) if scores else float("nan")


@dataclass(frozen=True)
class PseudobulkTable:
    """Rows of several contexts on one gene axis."""

    genes: list[str]
    contexts: list[str]
    context: np.ndarray  # [rows] index into `contexts`
    target: np.ndarray  # [rows] gene symbol
    mean: np.ndarray  # [rows, genes]
    n_cells: np.ndarray  # [rows]
    control: np.ndarray  # [contexts, genes]
    measured: np.ndarray  # [contexts, genes] bool

    @classmethod
    def concat(cls, parts: list[Pseudobulk]) -> "PseudobulkTable":
        genes = parts[0].genes
        if any(p.genes != genes for p in parts):
            raise ValueError("pseudobulks must share one gene axis")
        return cls(
            genes,
            [p.context for p in parts],
            np.concatenate([np.full(len(p.targets), i) for i, p in enumerate(parts)]),
            np.concatenate([np.array(p.targets, dtype=str) for p in parts]),
            np.vstack([p.mean for p in parts]),
            np.concatenate([p.n_cells for p in parts]),
            np.vstack([p.control for p in parts]),
            np.vstack([p.measured for p in parts]),
        )

    def __len__(self) -> int:
        return len(self.target)

    def lfc(self, eps: float = EPS) -> np.ndarray:
        """Natural-log fold change of every row against its context's controls."""
        return np.log((self.mean + eps) / (self.control[self.context] + eps))

    def mask(self) -> np.ndarray:
        """[rows, genes] — whether the row's context measures the gene."""
        return self.measured[self.context]

    def rows(self, keep: np.ndarray) -> "PseudobulkTable":
        """The same table with only the rows selected by a boolean mask."""
        return PseudobulkTable(
            self.genes,
            self.contexts,
            self.context[keep],
            self.target[keep],
            self.mean[keep],
            self.n_cells[keep],
            self.control,
            self.measured,
        )

    def without(self, targets: set[str]) -> "PseudobulkTable":
        return self.rows(~np.isin(self.target, list(targets)))

    def exclude(self, contexts: set[str]) -> "PseudobulkTable":
        drop = [i for i, c in enumerate(self.contexts) if c in contexts]
        return self.rows(~np.isin(self.context, drop))

    def save(self, path: Path | str) -> None:
        np.savez_compressed(
            path,
            genes=np.array(self.genes),
            contexts=np.array(self.contexts),
            context=self.context,
            target=self.target,
            mean=self.mean,
            n_cells=self.n_cells,
            control=self.control,
            measured=self.measured,
        )

    @classmethod
    def load(cls, path: Path | str) -> "PseudobulkTable":
        z = np.load(path, allow_pickle=False)
        return cls(
            [str(g) for g in z["genes"]],
            [str(c) for c in z["contexts"]],
            z["context"],
            z["target"].astype(str),
            z["mean"],
            z["n_cells"],
            z["control"],
            z["measured"],
        )
