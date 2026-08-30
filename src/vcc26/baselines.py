"""Perturbation functions: each maps sampled control counts to predicted counts."""

import scipy.sparse as sp


def control(x: sp.csr_matrix, gene_idx: int | None) -> sp.csr_matrix:
    """Unperturbed controls — the scoring floor by construction."""
    return x


BASELINES = {"control": control}
