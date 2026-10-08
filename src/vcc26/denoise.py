"""Denoise transferred responses by the low-rank structure across targets.

A measured response is weak-but-coherent signal under large-but-incoherent pseudobulk noise.
Five per-gene reweightings of the source mean have failed on the scorer, because a per-gene
weight *redistributes* a target's own noise rather than averaging it away. This borrows
strength across *targets* instead: the true [targets, genes] response matrix is low-rank — a
dominant shared component plus a handful of programs — while the measurement noise is not, so
projecting onto the leading directions keeps what many targets agree on and drops what only
one target's measurement claims.

The basis must never see the target it reconstructs: a rank-k basis fit on N targets reproduces
each target's own noise through that target's own loading. Measured on two independent screens
of the same cell line (2,003 shared knockdowns), self-fitting reports +0.058 agreement at k=128
where the honest held-out form gives +0.054, and at k=8 it reports +0.003 against -0.004. Use
`leave_one_out`; `project` with an externally fitted basis is for a panel whose targets are
absent from the fitting matrix.

`rank=0` is off and returns the input unchanged.
"""

import numpy as np
import torch


def fit(x: np.ndarray, k: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """([genes, k] orthonormal basis, [genes] centre) of a [targets, genes] matrix.

    Not `vcc26.features.response_basis`: that divides the components by a scalar std, so its
    `v @ v.T` is not a projector. Same deterministic `fork_rng` idiom, without the rescale.
    """
    centre = x.mean(0)
    t = torch.as_tensor(np.asarray(x, dtype=np.float32) - centre)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        _, _, v = torch.pca_lowrank(t, q=min(k, *t.shape), center=False, niter=4)
    return v.numpy().astype(np.float32), centre.astype(np.float32)


def project(x: np.ndarray, basis: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """[targets, genes] reconstruction of `x` in the span of `basis`, about `centre`."""
    return centre + (x - centre) @ basis @ basis.T


def leave_one_out(x: np.ndarray, k: int, folds: int = 20, seed: int = 0) -> np.ndarray:
    """[targets, genes] where every row is reconstructed on a basis fit without it.

    Rows are split into `folds` groups; each group is projected onto a basis fit from the
    other groups. 20 folds is enough — on the same-line fixture it reproduces the true
    leave-one-out gain — and costs 20 PCAs rather than one per target.
    """
    if k <= 0:
        return x
    x = np.asarray(x, dtype=np.float32)
    out = np.empty_like(x)
    index = np.arange(len(x))
    for hold in np.array_split(index, min(folds, len(x))):
        keep = np.ones(len(x), dtype=bool)
        keep[hold] = False
        if keep.sum() <= k:  # not enough rows left to fit this rank
            out[hold] = x[hold]
            continue
        out[hold] = project(x[hold], *fit(x[keep], k, seed))
    return out


def stack(responses, targets: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """([targets, genes] responses minus the generic, [targets] whether any source measured it).

    The generic is subtracted so a gene no source measured contributes exactly zero to the fit
    and reconstructs to exactly the generic; `vcc26.evaluate.Measured.get` substitutes the
    generic there, so the difference is 0 by construction.
    """
    rows = np.stack([responses.get(t) - responses.generic for t in targets])
    seen = np.array([bool(np.any(r)) for r in rows])
    return rows, seen
