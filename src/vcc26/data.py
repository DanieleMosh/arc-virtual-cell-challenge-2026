"""Torch/Lightning views: the sampled control cell sets, and the pseudobulk training table."""

from pathlib import Path

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from vcc26.bundle import Bundle
from vcc26.evaluate import context_generic, folds, generic
from vcc26.features import esm_features, table_features
from vcc26.pseudobulk import PseudobulkTable
from vcc26.sampling import SampledSets


class ControlSets(Dataset):
    """Item i: the control cells sampled for SampledSets.tasks[i]."""

    def __init__(self, sets: SampledSets):
        self.sets = sets

    def __len__(self) -> int:
        return len(self.sets.tasks)

    def __getitem__(self, i: int) -> dict:
        task, rows = self.sets.tasks[i], self.sets.rows[i]
        return {
            "x": torch.from_numpy(self.sets.controls[task.context][rows].toarray()),
            "rows": torch.from_numpy(rows),
            "context": task.context,
            "target_gene": task.target_gene,
        }


class ControlsDataModule(L.LightningDataModule):
    # No train/val loaders: the challenge ships no perturbed cells.

    def __init__(self, data_dir: Path | str, seed: int = 0, num_workers: int = 0):
        super().__init__()
        self.data_dir, self.seed, self.num_workers = Path(data_dir), seed, num_workers
        self.sets: ControlSets | None = None

    def setup(self, stage: str | None = None) -> None:
        if self.sets is None:
            self.sets = ControlSets(SampledSets(Bundle.load(self.data_dir), seed=self.seed))

    def predict_dataloader(self) -> DataLoader:
        self.setup()
        return DataLoader(self.sets, batch_size=None, num_workers=self.num_workers)


CAP_CELLS = 500  # a row's weight saturates at this many cells behind its pseudobulk


class Rows(Dataset):
    """Row i of a set of equally long tensors, as a dict."""

    def __init__(self, **tensors: torch.Tensor):
        self.tensors = tensors

    def __len__(self) -> int:
        return len(next(iter(self.tensors.values())))

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {k: v[i] for k, v in self.tensors.items()}


class PseudobulkDataModule(L.LightningDataModule):
    """(context, target) rows of the pseudobulk table: target features -> residual fold change.

    A batch holds `pert_feat` (ESM-2 components), `target_expr` (the target's expression in
    the row's controls), `pert_idx` (the target's position on the gene axis, -1 if absent),
    `ctx`, `y` (fold change minus the training rows' generic response), `mask` (measured
    genes, the target's own gene excluded), `w` (row weight) and `offset` (training generic
    minus the context's true mean response: `y + offset` is what the leaderboard pays for).

    Validation rows are one fold of target symbols (`vcc26.evaluate.folds`), unseen in every
    training context; `fold=None` trains on everything. `exclude` keeps contexts out and
    `drop_targets` a panel of targets, for an honest holdout.
    """

    def __init__(
        self,
        table: Path | str,
        esm: Path | str,
        fold: int | None = 0,
        n_folds: int = 5,
        exclude: tuple[str, ...] = (),
        drop_targets: tuple[str, ...] = (),
        batch_size: int = 256,
    ):
        super().__init__()
        self.table_path, self.esm_path = Path(table), Path(esm)
        self.fold, self.n_folds, self.batch_size = fold, n_folds, batch_size
        self.exclude, self.drop_targets = set(exclude), set(drop_targets)
        self.train: Rows | None = None

    def setup(self, stage: str | None = None) -> None:
        if self.train is not None:
            return
        table = PseudobulkTable.load(self.table_path)
        table = table.exclude(self.exclude).without(self.drop_targets)
        self.esm_names, self.esm = esm_features(self.esm_path)
        features, known = table_features(table, self.esm_names, self.esm)
        table, features = table.rows(known), features[known]
        fit = folds(table, self.n_folds) != self.fold
        self.genes, self.table = table.genes, table
        self.generic = generic(table.rows(fit)).astype(np.float32)
        self.n_features = features.shape[1] - 1

        index = {g: i for i, g in enumerate(table.genes)}
        pert_idx = np.array([index.get(t, -1) for t in table.target])
        mask = table.mask().copy()
        mask[np.flatnonzero(pert_idx >= 0), pert_idx[pert_idx >= 0]] = False
        offset = self.generic[None, :] - context_generic(table)[table.context]
        tensors = {
            "pert_feat": features[:, :-1],
            "target_expr": features[:, -1:],
            "pert_idx": pert_idx,
            "ctx": table.context,
            "y": table.lfc() - self.generic[None, :],
            "mask": mask,
            "w": np.minimum(table.n_cells, CAP_CELLS) / CAP_CELLS,
            "offset": offset,
        }
        tensors = {
            k: torch.as_tensor(v, dtype=torch.float32 if v.dtype.kind == "f" else None)
            for k, v in tensors.items()
        }
        self.train = Rows(**{k: v[fit] for k, v in tensors.items()})
        self.val = Rows(**{k: v[~fit] for k, v in tensors.items()})

    def train_dataloader(self) -> DataLoader:
        return DataLoader(self.train, batch_size=self.batch_size, shuffle=True, drop_last=False)

    def val_dataloader(self) -> DataLoader:
        return DataLoader(self.val, batch_size=self.batch_size)
