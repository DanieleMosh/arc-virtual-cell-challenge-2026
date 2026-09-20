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
import numpy as np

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
    evidence: np.ndarray | None = None  # [targets, genes] z-mean * sqrt(cells); None = unknown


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


def normalized_twin(path: Path | str) -> Path | None:
    """The `*_normalized_bulk_01.h5ad` next to a `*_raw_bulk_01.h5ad`, if present."""
    twin = Path(str(path).replace("_raw_bulk_", "_normalized_bulk_"))
    return twin if twin != Path(path) and twin.exists() else None


def from_replogle_bulk(
    path: Path | str, genes: list[str], min_cells: int = 20, normalized: Path | str | None = None
) -> Pseudobulk:
    """A published pseudobulk file of Replogle et al. 2022 (`*_raw_bulk_01.h5ad`), on `genes`.

    Rows are guide pairs named `<id>_<SYMBOL>_<promoter>_<ENSG>` (controls: `non-targeting`)
    holding the mean UMI count per cell, with `num_cells_filtered` cells behind each; var is
    Ensembl ids with a `gene_name` column. Rows of one target are merged by cell count, as
    are the controls; genes are matched to `genes` by symbol (repeated symbols summed), and
    the ones the file does not measure are flagged in `measured`. Counts per 10k are taken
    over the measured genes, which leaves fold changes as they are.

    `normalized` is the matching `*_normalized_bulk_01.h5ad`: gem-group Z-normalized
    pseudobulks (mean per-cell z-score against controls). From it, `evidence` =
    `z-mean * sqrt(cells)` per gene — a calibrated statistic of how sure the screen is about
    the gene's response (non-targeting rows behave like a null).
    """
    path = Path(path)
    adata = ad.read_h5ad(path)
    symbol = np.array([name.split("_")[1] for name in adata.obs_names])
    cells = np.nan_to_num(adata.obs["num_cells_filtered"].to_numpy(dtype=np.float64))
    index = {g: i for i, g in enumerate(genes)}
    cols = np.array([index.get(g, -1) for g in adata.var["gene_name"].astype(str)])
    present = cols >= 0
    measured = np.zeros(len(genes), dtype=bool)
    measured[cols[present]] = True

    def on_axis(values: np.ndarray) -> np.ndarray:
        """[rows, file genes] -> [rows, genes], summing repeated symbols."""
        out = np.zeros((values.shape[0], len(genes)))
        np.add.at(out.T, cols[present], values.T[present])
        return out

    sums = on_axis(np.nan_to_num(np.asarray(adata.X, dtype=np.float64)) * cells[:, None])
    zsums = None
    if normalized is not None:
        z = ad.read_h5ad(normalized)
        if list(z.obs_names) != list(adata.obs_names) or list(z.var_names) != list(adata.var_names):
            raise ValueError(f"{normalized} does not match {path}")
        zsums = on_axis(np.nan_to_num(np.asarray(z.X, dtype=np.float64)) * cells[:, None])
        multiplicity = on_axis(np.ones((1, adata.n_vars)))[0]

    targets = sorted(set(symbol[(symbol != CONTROL) & (cells >= 1)]))
    row_of = {t: i for i, t in enumerate(targets)}
    rows = np.array([row_of.get(t, -1) for t in symbol])
    merged = np.zeros((len(targets), len(genes)))
    np.add.at(merged, rows[rows >= 0], sums[rows >= 0])
    n_cells = np.bincount(rows[rows >= 0], weights=cells[rows >= 0], minlength=len(targets))
    keep = n_cells >= min_cells
    evidence = None
    if zsums is not None:
        zmerged = np.zeros((len(targets), len(genes)))
        np.add.at(zmerged, rows[rows >= 0], zsums[rows >= 0])
        with np.errstate(invalid="ignore", divide="ignore"):
            zmean = (
                zmerged[keep] / np.maximum(n_cells[keep], 1)[:, None] / np.maximum(multiplicity, 1)
            )
        evidence = (zmean * np.sqrt(n_cells[keep])[:, None]).astype(np.float16)
        evidence[:, ~measured] = np.nan
    return Pseudobulk(
        path.stem,
        genes,
        [t for t, k in zip(targets, keep, strict=True) if k],
        cp10k(merged[keep]).astype(np.float32),
        n_cells[keep].astype(np.int64),
        cp10k(sums[symbol == CONTROL].sum(0)).astype(np.float32),
        measured,
        evidence,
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
    evidence: np.ndarray | None = None  # [rows, genes] float16, NaN where unknown

    @classmethod
    def concat(cls, parts: list[Pseudobulk]) -> "PseudobulkTable":
        genes = parts[0].genes
        if any(p.genes != genes for p in parts):
            raise ValueError("pseudobulks must share one gene axis")
        evidence = None
        if any(p.evidence is not None for p in parts):
            evidence = np.vstack(
                [
                    p.evidence
                    if p.evidence is not None
                    else np.full((len(p.targets), len(genes)), np.nan, dtype=np.float16)
                    for p in parts
                ]
            )
        return cls(
            genes,
            [p.context for p in parts],
            np.concatenate([np.full(len(p.targets), i) for i, p in enumerate(parts)]),
            np.concatenate([np.array(p.targets, dtype=str) for p in parts]),
            np.vstack([p.mean for p in parts]),
            np.concatenate([p.n_cells for p in parts]),
            np.vstack([p.control for p in parts]),
            np.vstack([p.measured for p in parts]),
            evidence,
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
            None if self.evidence is None else self.evidence[keep],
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
            **({} if self.evidence is None else {"evidence": self.evidence}),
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
            z["evidence"] if "evidence" in z else None,
        )
