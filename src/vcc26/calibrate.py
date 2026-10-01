"""Expression-calibrated transfer: weight a transferred fold change by the gene's expression
in the destination's own controls.

How well a knockdown's measured fold change carries from the screens that measured it to a new
cell context depends steeply on how expressed each gene is *there*: the transfer slope (true
residual fold change in the destination against the transferred one) is near zero for the
least-expressed decile of genes and several times higher for the most expressed, with the same
monotone shape in every context we have labels for. A lowly expressed gene's transferred fold
change is mostly count noise, and it cannot move much in the destination either. The shape is
biology rather than lineage, so a curve fit on other contexts carries to a new one.

Only the curve is stored (one number per expression decile, mean 1). Deciles are recomputed per
destination from its own controls at prediction time, so the same curve serves any context.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vcc26.evaluate import context_generic
from vcc26.pseudobulk import PseudobulkTable

N_BINS = 10


def expression_bins(control: np.ndarray, measured: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """[genes] expression decile of each gene: quantiles of `log1p(control)` over the measured
    genes with any expression; a gene with none lands in bin 0. The one binning convention,
    shared by fitting and applying."""
    control = np.asarray(control, dtype=np.float64)
    expr = np.log1p(np.maximum(control, 0.0))
    on = np.asarray(measured, dtype=bool) & (control > 0)
    if on.sum() < n_bins:
        raise ValueError(f"{int(on.sum())} expressed genes cannot fill {n_bins} bins")
    edges = np.quantile(expr[on], np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.clip(np.searchsorted(edges, expr, side="right"), 0, n_bins - 1)


def expression_curve(
    table: PseudobulkTable, destinations: list[str], n_bins: int = N_BINS
) -> np.ndarray:
    """[n_bins] transfer slope per expression decile, mean 1, averaged over `destinations`.

    For each destination context, every row is paired with the mask-weighted mean residual of
    the same target in the *other* contexts; per decile of the destination's control expression,
    the pooled slope `sum(x*y) / sum(x*x)` over all its genes and targets. Each destination's
    curve is normalised to mean 1 before averaging, so the curve carries shape only and the
    response scale stays with `scale`.
    """
    mask = table.mask()
    resid = ((table.lfc() - context_generic(table)[table.context]) * mask).astype(np.float32)
    row_of: dict[tuple[str, int], int] = {}
    for i, (t, c) in enumerate(zip(table.target, table.context, strict=True)):
        row_of.setdefault((t, int(c)), i)
    n_ctx = len(table.contexts)
    curves = []
    for name in destinations:
        d = table.contexts.index(name)
        rows = np.flatnonzero(table.context == d)
        if not len(rows):
            raise ValueError(f"destination {name!r} has no rows")
        bins = expression_bins(table.control[d], table.measured[d], n_bins)
        num, den = np.zeros(n_bins), np.zeros(n_bins)
        for r in rows:
            t = table.target[r]
            others = [row_of[(t, c)] for c in range(n_ctx) if c != d and (t, c) in row_of]
            if not others:
                continue
            w = mask[others].astype(np.float32)
            x = (resid[others] * w).sum(0) / np.maximum(w.sum(0), 1.0)
            valid = (w.sum(0) > 0) & mask[r]
            np.add.at(num, bins[valid], x[valid] * resid[r][valid])
            np.add.at(den, bins[valid], x[valid] ** 2)
        if (den <= 0).any():
            raise ValueError(f"destination {name!r}: an expression decile has no paired genes")
        slope = num / den
        if slope.mean() <= 0:
            raise ValueError(f"destination {name!r}: no positive transfer slope")
        curves.append(slope / slope.mean())
    return np.mean(curves, axis=0)


def gene_weights(curve: np.ndarray, control: np.ndarray, measured: np.ndarray) -> np.ndarray:
    """[genes] the curve's value at each gene's expression decile in these controls."""
    return np.asarray(curve, dtype=np.float64)[expression_bins(control, measured, len(curve))]


@dataclass(frozen=True)
class Calibration:
    """A fitted expression curve and the contexts it was fit on."""

    curve: np.ndarray  # [n_bins], mean 1
    destinations: list[str]

    def weights(self, control: np.ndarray, measured: np.ndarray) -> np.ndarray:
        return gene_weights(self.curve, control, measured)

    def save(self, path: Path | str) -> None:
        np.savez_compressed(
            path, curve=self.curve.astype(np.float64), destinations=np.array(self.destinations)
        )

    @classmethod
    def load(cls, path: Path | str) -> "Calibration":
        z = np.load(path, allow_pickle=False)
        return cls(z["curve"], [str(d) for d in z["destinations"]])
