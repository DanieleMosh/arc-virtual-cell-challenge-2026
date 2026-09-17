"""Perturbation functions: each maps sampled control counts to predicted counts."""

import numpy as np
import scipy.sparse as sp

from vcc26.counts import rates, resample
from vcc26.signatures import Signatures
from vcc26.state import gene_columns

# Target genes were selected for >80% on-target knockdown, so ~20% of the transcript remains.
KNOCKDOWN_RESIDUAL = 0.2


def control(x: sp.csr_matrix, gene_idx: int | None) -> sp.csr_matrix:
    """Unperturbed controls — calls no DE genes, so it scores well below the baseline."""
    return x


def knockdown(x: sp.csr_matrix, gene_idx: int | None) -> sp.csr_matrix:
    """Controls with the target gene's counts scaled down to the CRISPRi residual."""
    if gene_idx is None:
        return x
    x = x.tocsc(copy=True)
    x.data[x.indptr[gene_idx] : x.indptr[gene_idx + 1]] = np.rint(
        x.data[x.indptr[gene_idx] : x.indptr[gene_idx + 1]] * KNOCKDOWN_RESIDUAL
    )
    return x.tocsr()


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
