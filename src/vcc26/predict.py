"""Assemble a submission-shaped prediction from control cells and a perturbation function."""

from collections.abc import Callable

import anndata as ad
import pandas as pd
import scipy.sparse as sp

from vcc26.bundle import Bundle
from vcc26.sampling import SampledSets

# (control counts [cells x genes], index of the target gene or None if absent) -> perturbed counts
Perturb = Callable[[sp.csr_matrix, int | None], sp.csr_matrix]


def build_prediction(bundle: Bundle, perturb: Perturb, seed: int = 0) -> ad.AnnData:
    sets = SampledSets(bundle, seed=seed)
    gene_index = {g: i for i, g in enumerate(bundle.genes)}
    var = pd.DataFrame(index=pd.Index(bundle.genes, name="gene"))

    per_context = []
    for context in bundle.contexts:
        controls = sets.controls[context]
        blocks, labels = [], []
        for task, rows in sets.items(context):
            blocks.append(perturb(controls[rows], gene_index.get(task.target_gene)))
            labels.extend([task.target_gene] * task.n_cells)
        x = sp.vstack(blocks, format="csr")
        x.eliminate_zeros()
        obs = pd.DataFrame({"target_gene": labels, "context": context})
        obs.index = [f"{context}_{i:06d}" for i in range(len(obs))]
        per_context.append(ad.AnnData(X=x, obs=obs, var=var))

    return ad.concat(per_context)
