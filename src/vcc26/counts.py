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


def sharpen(lfc: np.ndarray, power: float) -> np.ndarray:
    """Reshape fold-change magnitudes by `power`, keeping each gene's sign, the ranking and
    the mean magnitude.

    `scale` multiplies every gene by the same factor, so it trades the rank metrics against
    `nmae`: raising it sharpens the top of the profile but inflates every magnitude. This
    raises |lfc| to a power and renormalises to the original mean |lfc|, which concentrates
    the response in the genes that already moved most without changing their order or the
    overall size of the response. `power=1` is the identity.
    """
    lfc = np.asarray(lfc, dtype=np.float64)
    if power == 1.0:
        return lfc
    size = np.abs(lfc)
    out = size**power
    mean = out.mean()
    return np.sign(lfc) * out * (size.mean() / mean if mean > 0 else 1.0)


def rates(
    lfc: np.ndarray, scale: float = 1.0, max_abs: float = MAX_ABS_LFC, power: float = 1.0
) -> np.ndarray:
    """Natural-log fold changes per gene -> multiplicative rate factors (see `sharpen`)."""
    lfc = sharpen(np.asarray(lfc, dtype=np.float64), power)
    return np.exp(np.clip(scale * lfc, -max_abs, max_abs))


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
) -> sp.csr_matrix:
    """Cells `x` [cells x genes, integer counts] with gene g's expected total scaled by rate[g].

    `keep_library` rescales the factors by the block's own composition so the expected
    library size is unchanged, which is what a fold change between CP10k profiles means.
    A rate of all ones returns the cells as they are. Added counts are gamma-Poisson with each
    gene's own overdispersion (from the cells given), so an increased gene keeps a realistic
    spread; `overdispersed=False` adds plain Poisson counts, which are tighter than real cells
    and get a small shift called significant more easily than a real one would be.
    """
    x = sp.csr_matrix(x, dtype=np.float32)
    rate = np.asarray(rate, dtype=np.float64)
    if np.all(np.abs(rate - 1) < UNCHANGED):
        return x
    depth = np.asarray(x.sum(1)).ravel()
    composition = np.asarray(x.sum(0)).ravel() / max(depth.sum(), 1.0)
    if keep_library:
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
    out = sp.csr_matrix(out)
    out.eliminate_zeros()
    out.sort_indices()
    return out
