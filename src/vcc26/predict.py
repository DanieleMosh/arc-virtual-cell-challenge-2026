"""Assemble a submission-shaped prediction from control cells and a perturbation function."""

from collections.abc import Callable

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from vcc26.bundle import Bundle

# (control counts [cells x genes], index of the target gene or None if absent) -> perturbed counts
Perturb = Callable[[sp.csr_matrix, int | None], sp.csr_matrix]


def build_prediction(bundle: Bundle, perturb: Perturb, seed: int = 0) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    gene_index = {g: i for i, g in enumerate(bundle.genes)}
    var = pd.DataFrame(index=pd.Index(bundle.genes, name="gene"))

    per_context = []
    for context in bundle.contexts:
        controls = sp.csr_matrix(bundle.load_controls(context).X)
        blocks, labels = [], []
        for target, n_cells in bundle.perts.items():
            rows = rng.integers(controls.shape[0], size=n_cells)
            blocks.append(perturb(controls[rows], gene_index.get(target)))
            labels.extend([target] * n_cells)
        x = sp.vstack(blocks, format="csr")
        x.eliminate_zeros()
        obs = pd.DataFrame({"target_gene": labels, "context": context})
        obs.index = [f"{context}_{i:06d}" for i in range(len(obs))]
        per_context.append(ad.AnnData(X=x, obs=obs, var=var))

    return ad.concat(per_context)
