"""Serve cell-load's per-cell expression fetches from RAM.

cell-load reads every cell through several h5py lookups (~2 ms of CPU per cell), which caps
STATE training at ~0.5 steps/s however many workers run. Loading each file's `X` once in the
main process before the dataloader workers fork (copy-on-write) turns the fetch into a memory
read. Arc's support set is ~29 GB in RAM.
"""

import h5py
import numpy as np
import torch
from cell_load.data_modules import PerturbationDataModule
from cell_load.dataset import PerturbationDataset

# dense [cells, genes], or csr (data, indices, indptr)
Matrix = np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]

_loaded: dict[str, Matrix] = {}


def load_x(path: str) -> Matrix:
    with h5py.File(path, "r") as f:
        x = f["X"]
        if isinstance(x, h5py.Group):  # anndata csr encoding
            return x["data"][:].astype(np.float32, copy=False), x["indices"][:], x["indptr"][:]
        return x[:].astype(np.float32, copy=False)


def row(x: Matrix, idx: int, n_genes: int) -> np.ndarray:
    if isinstance(x, tuple):
        data, indices, indptr = x
        out = np.zeros(n_genes, dtype=np.float32)
        out[indices[indptr[idx] : indptr[idx + 1]]] = data[indptr[idx] : indptr[idx + 1]]
        return out
    return np.array(x[idx], dtype=np.float32)


def fetch_gene_expression(self: PerturbationDataset, idx: int) -> torch.Tensor:
    x = _loaded.get(str(self.h5_path))
    if x is None:
        raise RuntimeError(f"{self.h5_path} was not preloaded; call preload() after setup()")
    return self._maybe_downsample_counts(torch.from_numpy(row(x, idx, self.n_genes)))


def preload(module: PerturbationDataModule) -> None:
    """Load `X` of every file the module serves and route fetches through RAM."""
    for subsets in (module.train_datasets, module.val_datasets, module.test_datasets):
        for subset in subsets:
            dataset = getattr(subset, "dataset", subset)
            path = str(dataset.h5_path)
            if path not in _loaded:
                _loaded[path] = load_x(path)
    PerturbationDataset.fetch_gene_expression = fetch_gene_expression


def install() -> None:
    """Preload right after cell-load's `setup("fit")`, i.e. before any worker is forked."""
    setup = PerturbationDataModule.setup

    def setup_and_preload(self, stage=None):
        setup(self, stage)
        preload(self)

    PerturbationDataModule.setup = setup_and_preload
