"""Perturbation signatures: what each knockdown did, on average, in the contexts that had it.

Built from Arc's support set (H1 2025 challenge data + Replogle K562/RPE1/Jurkat/HepG2):
for every file (= one cell line) and every target, the mean log1p(CP10k) profile of its
cells minus that of the file's control cells. Across files the deltas are averaged with
weights capped at `CAP_CELLS`, so the genome-wide K562 screen does not drown the others.
A `generic` signature — the equal-weight mean over all targets and files — stands in for
targets no training context perturbed: the response every CRISPRi knockdown shares.
"""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import anndata as ad
import numpy as np
import scipy.sparse as sp

CONTROL = "non-targeting"
PERT_COL = "target_gene"
TARGET_SUM = 1e4  # counts per cell before log1p, on both sides of the delta
CAP_CELLS = 500  # a context's weight in a target's mean delta saturates here


def log_cp10k(x: sp.spmatrix | np.ndarray, target_sum: float = TARGET_SUM) -> sp.csr_matrix:
    """Counts (or log1p counts) per cell -> log1p of counts-per-`target_sum`, sparse."""
    x = sp.csr_matrix(x, dtype=np.float64)
    if x.nnz and not np.array_equal(x.data, np.rint(x.data)):
        x.data = np.expm1(x.data)  # the support set is log1p of raw counts
    library = np.maximum(np.asarray(x.sum(1)).ravel(), 1.0)
    x = sp.csr_matrix(x.multiply(target_sum / library[:, None]))
    x.data = np.log1p(x.data)
    return x


@dataclass(frozen=True)
class FileMeans:
    """Per-target mean log1p(CP10k) profiles of one file, plus its control mean."""

    genes: list[str]
    targets: list[str]  # excludes the control
    mean: np.ndarray  # [targets, genes]
    n_cells: np.ndarray  # [targets]
    control_mean: np.ndarray  # [genes]

    @property
    def delta(self) -> np.ndarray:
        return self.mean - self.control_mean[None, :]

    def without(self, targets: set[str]) -> "FileMeans":
        keep = [i for i, t in enumerate(self.targets) if t not in targets]
        return FileMeans(
            self.genes,
            [self.targets[i] for i in keep],
            self.mean[keep],
            self.n_cells[keep],
            self.control_mean,
        )


def grouped_sums(
    path: Path | str, transform, chunk: int = 5000
) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    """Per-label sums of `transform(X)` over a support-set file, streamed in row chunks.

    Returns (genes, labels, sums [labels x genes], cells per label); never holds more than
    `chunk` cells. The control label must be present.
    """
    adata = ad.read_h5ad(path, backed="r")
    genes = [str(g) for g in adata.var_names]
    labels = adata.obs[PERT_COL].astype(str).to_numpy()
    names = sorted(set(labels))
    if CONTROL not in names:
        raise ValueError(f"{path}: no '{CONTROL}' cells")
    code = {g: i for i, g in enumerate(names)}
    codes = np.array([code[g] for g in labels])
    sums = np.zeros((len(names), len(genes)))
    counts = np.bincount(codes, minlength=len(names)).astype(np.float64)
    for start in range(0, adata.n_obs, chunk):
        stop = min(start + chunk, adata.n_obs)
        x = transform(adata[start:stop].to_memory().X)
        onehot = sp.csr_matrix(
            (np.ones(stop - start), (codes[start:stop], np.arange(stop - start))),
            shape=(len(names), stop - start),
        )
        sums += (onehot @ x).toarray()
    adata.file.close()
    return genes, names, sums, counts


def file_means(path: Path | str, chunk: int = 5000) -> FileMeans:
    """Mean log1p(CP10k) profile per target of one support-set file, and of its controls."""
    genes, names, sums, counts = grouped_sums(path, log_cp10k, chunk)
    mean = sums / np.maximum(counts, 1)[:, None]
    keep = [i for i, g in enumerate(names) if g != CONTROL]
    control = mean[names.index(CONTROL)]
    return FileMeans(genes, [names[i] for i in keep], mean[keep], counts[keep], control)


@dataclass(frozen=True)
class Signatures:
    genes: list[str]
    targets: list[str]
    delta: np.ndarray  # [targets, genes], float32
    n_contexts: np.ndarray  # [targets] files the target was perturbed in
    n_cells: np.ndarray  # [targets] total cells behind the mean
    generic: np.ndarray  # [genes]

    def save(self, path: Path | str) -> None:
        np.savez_compressed(
            path,
            genes=np.array(self.genes),
            targets=np.array(self.targets),
            delta=self.delta.astype(np.float32),
            n_contexts=self.n_contexts,
            n_cells=self.n_cells,
            generic=self.generic.astype(np.float32),
        )

    @classmethod
    def load(cls, path: Path | str) -> "Signatures":
        z = np.load(path, allow_pickle=False)
        return cls(
            [str(g) for g in z["genes"]],
            [str(t) for t in z["targets"]],
            z["delta"],
            z["n_contexts"],
            z["n_cells"],
            z["generic"],
        )

    def delta_for(self, target: str | None) -> np.ndarray:
        """The target's mean delta, or the generic response when no context perturbed it."""
        if target is not None and target in self._index:
            return self.delta[self._index[target]]
        return self.generic

    @cached_property
    def _index(self) -> dict[str, int]:
        return {t: i for i, t in enumerate(self.targets)}


def combine(files: list[FileMeans], cap: float = CAP_CELLS) -> Signatures:
    """Cell-count-weighted (capped) mean delta per target across files, plus the generic."""
    genes = files[0].genes
    for f in files:
        if f.genes != genes:
            raise ValueError("support-set files must share one gene axis")
    targets = sorted({t for f in files for t in f.targets})
    index = {t: i for i, t in enumerate(targets)}
    total = np.zeros((len(targets), len(genes)))
    weight = np.zeros(len(targets))
    n_contexts = np.zeros(len(targets), dtype=np.int64)
    n_cells = np.zeros(len(targets), dtype=np.int64)
    generic = np.zeros(len(genes))
    n_generic = 0
    for f in files:
        delta = f.delta
        w = np.minimum(f.n_cells, cap)
        rows = [index[t] for t in f.targets]
        total[rows] += delta * w[:, None]
        weight[rows] += w
        n_contexts[rows] += 1
        n_cells[rows] += f.n_cells.astype(np.int64)
        generic += delta.sum(0)
        n_generic += len(f.targets)
    return Signatures(
        genes,
        targets,
        (total / weight[:, None]).astype(np.float32),
        n_contexts,
        n_cells,
        (generic / max(n_generic, 1)).astype(np.float32),
    )
