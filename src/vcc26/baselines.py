"""Perturbation functions: each maps sampled control counts to predicted counts."""

import numpy as np
import scipy.sparse as sp

# Target genes were selected for >80% on-target knockdown, so ~20% of the transcript remains.
KNOCKDOWN_RESIDUAL = 0.2


def control(x: sp.csr_matrix, gene_idx: int | None) -> sp.csr_matrix:
    """Unperturbed controls — the scoring floor by construction."""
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


BASELINES = {"control": control, "knockdown": knockdown}
