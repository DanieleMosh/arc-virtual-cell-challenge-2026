"""Noise-preserving count model: move real control cells by per-gene rate factors.

A predicted response is a fold change per gene. Rescaling a smooth profile to the library
size and rounding it destroys the count noise a rank test relies on — a *perfect* mean
prediction, rounded, calls thousands of false DE genes against real controls — and adding a
delta in log1p space before rounding turns small fold changes on sparse genes into huge ones.
Here the control cells keep their own counts and only the difference is sampled: decreases
thin the observed counts, increases add Poisson counts in proportion to each cell's depth.
The expected total of every gene is exactly `rate` times its control total.
"""

import numpy as np
import scipy.sparse as sp

MAX_ABS_LFC = 3.0  # |natural-log fold change| a prediction may ask for (x20)
UNCHANGED = 1e-9  # |rate - 1| below this leaves a gene's counts untouched


def rates(lfc: np.ndarray, scale: float = 1.0, max_abs: float = MAX_ABS_LFC) -> np.ndarray:
    """Natural-log fold changes per gene -> multiplicative rate factors."""
    return np.exp(np.clip(scale * np.asarray(lfc, dtype=np.float64), -max_abs, max_abs))


def dispersion(x: np.ndarray) -> np.ndarray:
    """Per-gene overdispersion of counts [cells x genes]: `var = mean + phi * mean^2`, phi >= 0."""
    mean, var = x.mean(0), x.var(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = np.where(mean > 0, (var - mean) / np.maximum(mean, 1e-12) ** 2, 0.0)
    return np.clip(phi, 0.0, None)


def resample(
    x: sp.csr_matrix,
    rate: np.ndarray,
    rng: np.random.Generator,
    keep_library: bool = True,
    overdispersed: bool = True,
    target: np.ndarray | None = None,
) -> sp.csr_matrix:
    """Cells `x` [cells x genes, integer counts] with gene g's expected total scaled by rate[g].

    `keep_library` rescales the factors by the block's own composition so the expected
    library size is unchanged, which is what a fold change between CP10k profiles means.
    A rate of all ones returns the cells as they are. Added counts are gamma-Poisson with each
    gene's own overdispersion (from the cells given), so an increased gene keeps a realistic
    spread; `overdispersed=False` adds plain Poisson counts, which are tighter than real cells
    and get a small shift called significant more easily than a real one would be.

    `target` (a per-gene count profile, e.g. the summed control cells of the whole context)
    steers the block's own composition onto it before the rates apply: gene g's expected total
    becomes `rate[g] * target-share[g]` of the block's library rather than `rate[g]` times
    whatever this particular draw of cells happened to hold. A block of 400 cells drawn at
    random deviates from its population about as much as a knockdown moves it, so without this
    a small predicted shift is buried in the draw. Each cell keeps its own counts and spread —
    the correction is a near-1 thinning or a small addition — so per-cell variance, and with it
    the rank test's behaviour on unmoved genes, is untouched. Genes the block never saw get
    their expected share added as Poisson counts.
    """
    x = sp.csr_matrix(x, dtype=np.float32)
    rate = np.asarray(rate, dtype=np.float64)
    if target is None and np.all(np.abs(rate - 1) < UNCHANGED):
        return x
    depth = np.asarray(x.sum(1)).ravel()
    composition = np.asarray(x.sum(0)).ravel() / max(depth.sum(), 1.0)
    missing = None
    if target is not None:
        share = np.asarray(target, dtype=np.float64)
        goal = rate * share / max(share.sum(), 1e-300)  # expected share of the block's library
        if keep_library:
            goal = goal / max(goal.sum(), 1e-300)
        seen = composition > 0
        missing = np.flatnonzero(~seen & (goal > 0))
        rate = np.where(seen, goal / np.where(seen, composition, 1.0), 1.0)
    elif keep_library:
        rate = rate / float(rate @ composition)

    out = x.copy()
    per_entry = rate[out.indices]
    down = per_entry < 1 - UNCHANGED
    out.data[down] = rng.binomial(out.data[down].astype(np.int64), per_entry[down])

    up = np.flatnonzero(rate > 1 + UNCHANGED)
    if up.size:
        expected = depth[:, None] * (composition[up] * (rate[up] - 1))[None, :]
        if overdispersed:
            phi = dispersion(x[:, up].toarray())
            noisy = phi > 1e-6
            shape = np.where(noisy, 1.0 / np.where(noisy, phi, 1.0), 1.0)
            expected = np.where(
                noisy[None, :],
                rng.gamma(shape[None, :], expected * np.where(noisy, phi, 1.0)[None, :]),
                expected,
            )
        added = sp.csr_matrix(rng.poisson(expected).astype(np.float32))
        out = out + sp.csr_matrix((added.data, up[added.indices], added.indptr), shape=out.shape)
    if missing is not None and missing.size:
        fresh = sp.csr_matrix(
            rng.poisson(depth[:, None] * goal[missing][None, :]).astype(np.float32)
        )
        out = out + sp.csr_matrix(
            (fresh.data, missing[fresh.indices], fresh.indptr), shape=out.shape
        )
    out = sp.csr_matrix(out)
    out.eliminate_zeros()
    out.sort_indices()
    return out
