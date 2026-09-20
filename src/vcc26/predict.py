"""Assemble a submission-shaped prediction from control cells and a perturbation function.

Written straight to disk, one block at a time. A full submission is ~2.1e9 nonzeros
(~15.5 GiB resident), so holding it in memory to `sp.vstack` and `ad.concat` needs far
more RAM than an ordinary machine has — that path was SIGKILLed on an 18 GiB laptop.
Streaming keeps one 400-cell block resident instead.
"""

from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import h5py
import pandas as pd
import scipy.sparse as sp
from anndata.io import sparse_dataset, write_elem

from vcc26.bundle import Bundle
from vcc26.sampling import SampledSets, Task

# (control counts [cells x genes], index of the target gene or None if absent) -> perturbed counts
Perturb = Callable[[sp.csr_matrix, int | None], sp.csr_matrix]
Block = tuple[Task, sp.csr_matrix]


def blocks(bundle: Bundle, perturb: Perturb, seed: int = 0) -> Iterator[Block]:
    """One block of predicted counts per (context, target gene), in submission order."""
    sets = SampledSets(bundle, seed=seed)
    gene_index = {g: i for i, g in enumerate(bundle.genes)}
    for context in bundle.contexts:
        controls = sets.controls[context]
        if hasattr(perturb, "enter"):  # a model that encodes the context once (vcc26.predictor)
            perturb.enter(context, controls)
        for task, rows in sets.items(context):
            yield task, perturb(controls[rows], gene_index.get(task.target_gene))


def tidy(x: sp.csr_matrix) -> sp.csr_matrix:
    """Canonical CSR — no explicit zeros, sorted indices, as the submission format wants."""
    x = sp.csr_matrix(x)
    x.eliminate_zeros()
    x.sort_indices()
    return x


def write_prediction(
    path: Path | str, genes: list[str], stream: Iterable[Block]
) -> tuple[int, int]:
    """Stream blocks into a submission-shaped .h5ad; returns (cells, nonzeros) written.

    obs carries target_gene/context with an index that restarts per context; var is the
    bundle's gene axis in its required order.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    labels: list[str] = []
    contexts: list[str] = []
    nnz = 0

    with h5py.File(path, "w") as f:
        f.attrs.update({"encoding-type": "anndata", "encoding-version": "0.1.0"})
        x = None
        for task, block in stream:
            block = tidy(block)
            if x is None:
                write_elem(f, "X", block)
                x = sparse_dataset(f["X"])
            else:
                x.append(block)
            nnz += block.nnz
            labels += [task.target_gene] * task.n_cells
            contexts += [task.context] * task.n_cells
        if x is None:
            raise ValueError("no blocks to write")

        obs = pd.DataFrame({"target_gene": labels, "context": contexts})
        obs.index = obs["context"] + "_" + obs.groupby("context").cumcount().map("{:06d}".format)
        write_elem(f, "obs", obs)
        write_elem(f, "var", pd.DataFrame(index=pd.Index(genes, name="gene")))

    return len(labels), nnz
