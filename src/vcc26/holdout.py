"""Turn a held-out support-set context into a scorable bundle.

A support-set file (Arc's `hepg2.h5`, `jurkat.h5`, ...) holds perturbed and control cells of
one cell line, log1p of raw counts. This splits it the way the challenge does: the control
cells become a controls bundle (`context_<name>.h5ad` + `gene_names.csv` + `pert_counts.csv`)
that every predictor in this repo can consume unchanged, and the perturbed cells become the
reference (`real.h5ad`) that cell-eval2 scores a prediction against. The reference keeps the
same control cells, as the scorer's control group — exactly the challenge setup, where the
controls we are given are the scorer's control group too.
"""

from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

CONTROL = "non-targeting"
PERT_COL = "target_gene"


@dataclass(frozen=True)
class HoldoutSpec:
    n_targets: int = 300
    n_cells: int = 400  # reference cells per target (at most), and as many cells to predict
    # Perturbed cells a target needs to be scorable; the support-set contexts are small
    # (68 targets each, 40-100 cells apiece).
    min_cells: int = 30
    n_controls: int = 18_400
    seed: int = 0
    # Median UMI per cell to thin the bundle to, or 0 to keep the source's own depth. The
    # round's cells are far shallower than the support set's (about 20.1k against 54.6k), and
    # a Wilcoxon DE test's power depends on depth, so a holdout left at the source's depth
    # tunes the response scale for cells we are not scored on.
    umi_per_cell: int = 0


def thin_to_depth(x: sp.csr_matrix, target: float, rng: np.random.Generator) -> sp.csr_matrix:
    """Binomially thin counts so the median library size is about `target`.

    Each count survives with probability `target / median depth`, which is how a shallower
    sequencing run of the same cells would have looked; deeper targets are a no-op.
    """
    depth = np.asarray(x.sum(1)).ravel()
    median = float(np.median(depth)) if len(depth) else 0.0
    if target <= 0 or median <= target:
        return x
    out = sp.csr_matrix(x, copy=True)
    out.data = rng.binomial(out.data.astype(np.int64), target / median).astype(x.dtype)
    out.eliminate_zeros()
    return out


def to_counts(x: sp.spmatrix | np.ndarray) -> sp.csr_matrix:
    """log1p(raw counts) -> integer counts; a no-op on data that is already integral."""
    x = sp.csr_matrix(x, dtype=np.float32)
    if x.nnz and not np.array_equal(x.data, np.rint(x.data)):
        x.data = np.rint(np.expm1(x.data)).astype(np.float32)
    x.eliminate_zeros()
    return x


def choose(adata: ad.AnnData, spec: HoldoutSpec) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Rows to keep: {target: perturbed rows} for the sampled targets, and the control rows."""
    rng = np.random.default_rng(spec.seed)
    labels = adata.obs[PERT_COL].astype(str).to_numpy()
    counts = pd.Series(labels).value_counts()
    eligible = sorted(g for g, n in counts.items() if g != CONTROL and n >= spec.min_cells)
    if not eligible:
        raise ValueError(f"no target has >= {spec.min_cells} cells")
    targets = sorted(rng.choice(eligible, min(spec.n_targets, len(eligible)), replace=False))
    perturbed = {
        g: np.sort(rng.choice(np.flatnonzero(labels == g), spec.n_cells, replace=False))
        if counts[g] > spec.n_cells
        else np.flatnonzero(labels == g)
        for g in targets
    }
    control_rows = np.flatnonzero(labels == CONTROL)
    if len(control_rows) > spec.n_controls:
        control_rows = np.sort(rng.choice(control_rows, spec.n_controls, replace=False))
    return perturbed, control_rows


def build(source: Path, out: Path, name: str, spec: HoldoutSpec | None = None) -> dict:
    """Write the bundle and the reference; returns a small summary."""
    spec = spec or HoldoutSpec()
    adata = ad.read_h5ad(source, backed="r")
    perturbed, control_rows = choose(adata, spec)
    genes = [str(g) for g in adata.var_names]

    rows = np.sort(np.concatenate([control_rows, *perturbed.values()]))
    cells = adata[rows].to_memory()
    counts = to_counts(cells.X)
    if spec.umi_per_cell:
        counts = thin_to_depth(counts, spec.umi_per_cell, np.random.default_rng(spec.seed))
    cells = ad.AnnData(
        X=counts,
        obs=pd.DataFrame(
            {PERT_COL: cells.obs[PERT_COL].astype(str).to_numpy()}, index=cells.obs_names
        ),
        var=pd.DataFrame(index=pd.Index(genes, name="gene")),
    )
    cells.obs["context"] = name

    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"gene": genes}).to_csv(out / "gene_names.csv", index=False)
    # Predict as many cells as the reference has: a rank test on 400 predicted cells against
    # 60 real ones would call DE genes the reference has no power to confirm.
    pd.DataFrame(
        {PERT_COL: list(perturbed), "n_cells": [len(rows) for rows in perturbed.values()]}
    ).to_csv(out / "pert_counts.csv", index=False)
    is_control = (cells.obs[PERT_COL] == CONTROL).to_numpy()
    cells[is_control].copy().write_h5ad(out / f"context_{name}.h5ad")
    cells.write_h5ad(out / "real.h5ad")
    return {
        "targets": len(perturbed),
        "reference_cells": int((~is_control).sum()),
        "controls": int(is_control.sum()),
        "genes": len(genes),
    }
