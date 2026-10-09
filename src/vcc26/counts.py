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
    rank_rate: np.ndarray | None = None,
    absorb: float = 0.1,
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

    `rank_rate` decouples the two things a single rate sets. The scorer's rank test sees each
    cell, while every other metric sees only the block's mean. So every cell moves by
    `rank_rate`, then each gene's top `absorb` fraction of cells (by that gene's count) takes
    whatever counts bring the block's total back to `rate`'s goal. Those cells already outrank
    the rest, so the test still calls genes at the larger shift while the mean lands at the
    smaller one. A gene whose top cells hold less than its overshoot keeps part of it.
    Requires `target`.
    """
    if rank_rate is not None:
        return _decoupled(x, rate, rng, keep_library, overdispersed, target, rank_rate, absorb)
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


def _decoupled(x, rate, rng, keep_library, overdispersed, target, rank_rate, absorb):
    """`resample` with the rank test's shift (`rank_rate`) apart from the mean's (`rate`)."""
    if target is None:
        raise ValueError("rank_rate needs target: decoupling assumes a matched block")
    if not 0 < absorb < 1:
        raise ValueError(f"absorb must be in (0, 1), got {absorb}")
    out = resample(x, rank_rate, rng, keep_library, overdispersed, target)
    share = np.asarray(target, dtype=np.float64)
    goal = np.asarray(rate, dtype=np.float64) * share / max(share.sum(), 1e-300)
    if keep_library:
        goal = goal / max(goal.sum(), 1e-300)
    rest = goal * float(out.sum()) - np.asarray(out.sum(0)).ravel()
    genes = np.flatnonzero(np.abs(rest) >= 1.0)
    if not genes.size:
        return out
    # Each gene's own highest cells take the difference: they already outrank the rest, so
    # adding to them or thinning them moves the mean while leaving the ranks nearly intact.
    dense = out[:, genes].toarray()
    k = max(1, int(round(absorb * dense.shape[0])))
    top = np.argpartition(-dense, k - 1, axis=0)[:k]
    cols = np.arange(genes.size)[None, :]
    held = dense[top, cols]
    total = held.sum(0)
    weight = (held + 1.0) / (total + k)[None, :]
    more = rest[genes] > 0
    added = rng.poisson(np.where(more, rest[genes], 0.0)[None, :] * weight)
    keep = np.where(more, 1.0, np.clip(1 + rest[genes] / np.maximum(total, 1e-12), 0.0, 1.0))
    held = np.where(more[None, :], held + added, rng.binomial(held.astype(np.int64), keep))
    dense[top, cols] = held
    out = sp.csr_matrix(out, copy=True).tolil()
    out[:, genes] = dense
    out = sp.csr_matrix(out, dtype=np.float32)
    out.eliminate_zeros()
    out.sort_indices()
    return out
