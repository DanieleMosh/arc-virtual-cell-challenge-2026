"""Perturbation functions: each maps sampled control counts to predicted counts."""

import numpy as np
import scipy.sparse as sp

from vcc26.signatures import TARGET_SUM, Signatures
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


def transfer(signatures: Signatures, genes: list[str], scale: float = 1.0):
    """Cross-context signature transfer: the target's mean log-fold response, on each cell.

    Every sampled control cell is moved by the target's signature in log1p(CP10k) space —
    the mean response of that knockdown across the training contexts (the generic CRISPRi
    response for targets none of them perturbed) — then returned to its own library size
    as integer counts. Genes the signatures do not cover keep their control counts.
    """
    cols = gene_columns(signatures.genes, genes)
    present = cols >= 0

    def perturb(x: sp.csr_matrix, gene_idx: int | None) -> sp.csr_matrix:
        target = genes[gene_idx] if gene_idx is not None else None
        delta = np.zeros(len(genes), dtype=np.float32)
        delta[cols[present]] = signatures.delta_for(target)[present]
        library = np.maximum(np.asarray(x.sum(1)).ravel(), 1.0)[:, None]
        z = np.log1p(x.toarray() * (TARGET_SUM / library)) + scale * delta
        y = np.expm1(z.clip(0)) * (library / TARGET_SUM)
        return sp.csr_matrix(np.rint(y).astype(np.float32))

    return perturb


BASELINES = {"control": control, "knockdown": knockdown}
