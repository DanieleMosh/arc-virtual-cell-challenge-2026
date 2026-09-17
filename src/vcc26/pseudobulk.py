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
