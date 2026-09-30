"""Perturbation functions: each maps sampled control counts to predicted counts."""

import numpy as np
import scipy.sparse as sp

from vcc26.counts import rates, resample
from vcc26.signatures import Signatures
from vcc26.state import gene_columns

# What fraction of the target gene's transcript survives its own knockdown.
#
# 0.2 came from the challenge's ">80% on-target knockdown" selection criterion, but that is a
# threshold a target had to clear, not what the screens achieved. Measured per cell on the H1
# reference -- the target gene's mean cp10k in its perturbed cells over the control cells, which
# is what the scorer reads -- the median residual is 0.05, and 97% of targets sit below 0.2.
KNOCKDOWN_RESIDUAL = 0.05


def control(x: sp.csr_matrix, gene_idx: int | None) -> sp.csr_matrix:
    """Unperturbed controls — calls no DE genes, so it scores well below the baseline."""
    return x


def knockdown(x: sp.csr_matrix, gene_idx: int | None, seed: int = 0) -> sp.csr_matrix:
    """Controls with the target gene's counts thinned to the CRISPRi residual.

    Thinned binomially rather than rounded: at a residual of 0.05, `rint` sends a gene
    expressed at 2 counts per cell to exactly zero (a 100% loss instead of 95%) and one at 8
    counts to 54% below target. The bias is negligible at 0.2 and severe at the measured
    value, so the baseline uses the same unbiased thinning the count model does.
    """
    if gene_idx is None:
        return x
    rates = np.ones(x.shape[1])
    rates[gene_idx] = KNOCKDOWN_RESIDUAL
    return resample(x, rates, np.random.default_rng(seed), keep_library=False)


def transfer(signatures: Signatures, genes: list[str], scale: float = 1.0, seed: int = 0):
    """Cross-context signature transfer: the target's mean log-fold response, on each cell.

    The target's signature — the mean response of that knockdown across the training
    contexts, or the generic CRISPRi response for targets none of them perturbed — is read
    as a per-gene rate factor `exp(scale * delta)` and applied to the sampled control
    cells with the count model (`vcc26.counts`), which keeps their noise and library size.
    A delta of mean log1p values never exceeds the log fold change behind it, so this errs
    on the small side. Genes the signatures do not cover keep their control counts.
    """
    cols = gene_columns(signatures.genes, genes)
    present = cols >= 0
    rng = np.random.default_rng(seed)

    def perturb(x: sp.csr_matrix, gene_idx: int | None) -> sp.csr_matrix:
        target = genes[gene_idx] if gene_idx is not None else None
        delta = np.zeros(len(genes))
        delta[cols[present]] = signatures.delta_for(target)[present]
        return resample(x, rates(delta, scale), rng)

    return perturb


BASELINES = {"control": control, "knockdown": knockdown}
