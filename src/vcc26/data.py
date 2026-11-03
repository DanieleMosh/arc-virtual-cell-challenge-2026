"""Torch/Lightning views: the sampled control cell sets, and the pseudobulk training table."""

from pathlib import Path

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from vcc26.augment import PrototypeAugmented, response_classes
from vcc26.bundle import Bundle
from vcc26.evaluate import context_generic, folds, generic
from vcc26.features import (
    esm_features,
    perturbation_features,
    response_basis,
    response_features,
    table_features,
    target_signatures,
)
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
    """Row i of a set of equally long tensors, as a dict.

    `per_context` fields are [contexts, ...] tables looked up by the row's `ctx`, for values
    every row of a context shares (stored once rather than once per row).
    """

    def __init__(self, **tensors: torch.Tensor):
        self.tensors = tensors
        self.per_context: dict[str, torch.Tensor] = {}

    def __len__(self) -> int:
        return len(next(iter(self.tensors.values())))

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        row = {k: v[i] for k, v in self.tensors.items()}
        return row | {k: t[row["ctx"]] for k, t in self.per_context.items()}


class PseudobulkDataModule(L.LightningDataModule):
    """(context, target) rows of the pseudobulk table: target features -> residual fold change.

    A batch holds `pert_feat` (ESM-2 components, and with `pert_signature` the target's own
    measured effect in the other contexts, see `vcc26.features.perturbation_features`),
    `target_expr` (the target's expression in
    the row's controls), `pert_idx` (the target's position on the gene axis, -1 if absent),
    `ctx`, `y` (fold change minus the training rows' generic response), `mask` (measured
    genes, the target's own gene excluded), `w` (row weight) and `offset` (training generic
    minus the context's true mean response: `y + offset` is what the leaderboard pays for).

    Validation rows are one fold of target symbols (`vcc26.evaluate.folds`), unseen in every
    training context; `node_response` [contexts + 1, genes, k + 1] holds each gene's knockdown
    signature from the training rows of the *other* contexts (last: of all of them, for a new
    context), so no row's label reaches its own target's node; `fold=None` trains on everything.
    `exclude` keeps contexts out and `drop_targets` a panel of targets, for an honest holdout;
    `val_contexts` narrows validation to named contexts without narrowing training.
    `augment > 0` adds that many synthetic training rows per real one, interpolated within
    response classes of each context (`vcc26.augment`); validation stays real rows only.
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
        context_batches: bool = False,
        response_k: int = 64,
        pert_signature: bool = False,
        val_contexts: tuple[str, ...] = (),
        augment: float = 0.0,
        augment_cluster: int = 25,
        augment_seed: int = 0,
        augment_blank_signature: float = 0.0,
        augment_max_lambda: float = 0.5,
        node_features: bool = True,
    ):
        super().__init__()
        if augment_blank_signature and not pert_signature:
            raise ValueError("augment_blank_signature needs pert_signature")
        self.augment_blank_signature = augment_blank_signature
        self.augment_max_lambda = augment_max_lambda
        self.node_features = node_features  # graph-model node tables; an MLP never reads them
        if augment and context_batches:
            raise ValueError("prototype augmentation makes non-gene targets; MLP only")
        self.augment, self.augment_cluster, self.augment_seed = (
            augment,
            augment_cluster,
            augment_seed,
        )
        self.n_classes = 0
        self.table_path, self.esm_path = Path(table), Path(esm)
        self.fold, self.n_folds, self.batch_size = fold, n_folds, batch_size
        self.context_batches, self.response_k = context_batches, response_k
        self.pert_signature = pert_signature
        self.val_contexts = set(val_contexts)
        self.target_signature: dict[str, np.ndarray] = {}
        self.exclude, self.drop_targets = set(exclude), set(drop_targets)
        self.train: Rows | None = None

    def setup(self, stage: str | None = None) -> None:
        if self.train is not None:
            return
        table = PseudobulkTable.load(self.table_path)
        table = table.exclude(self.exclude).without(self.drop_targets)
        self.esm_names, self.esm = esm_features(self.esm_path)
        features, known = table_features(table, self.esm_names, self.esm)
        if not known.all():
            table, features = table.rows(known), features[known]
        fit = folds(table, self.n_folds) != self.fold
        self.genes, self.table = table.genes, table
        self.generic = generic(table if fit.all() else table.rows(fit)).astype(np.float32)
        # `n_esm` is the width of the gene-side ESM table; `n_features` the width of a row's
        # perturbation features, which the signature widens without touching the graph's nodes.
        self.n_esm = features.shape[1] - 1
        self.n_features = self.n_esm
        # What a graph model reads per node: the gene's ESM-2 components (zeros and a flag when
        # it has none) and each context's control expression, log1p counts per 10k.
        if self.node_features:
            esm_index = {g: i for i, g in enumerate(self.esm_names)}
            rows = np.array([esm_index.get(g, -1) for g in table.genes])
            self.node_esm = np.zeros((len(table.genes), self.n_esm + 1), dtype=np.float32)
            self.node_esm[rows >= 0, :-1] = self.esm[rows[rows >= 0]]
            self.node_esm[:, -1] = rows >= 0
            self.control_expr = np.log1p(table.control).astype(np.float32)
        # ... and what knocking the gene down did *in the other contexts*: one feature table
        # per context from the rows outside it (a row's own label never reaches its target's
        # node), plus one from every row for a context the table does not have.
        # The basis spans the same signatures the perturbation feature is keyed by, so a target
        # measured off the readout axis contributes to the components it is then projected onto.
        basis = response_basis(target_signatures(table, fit)[1], self.response_k)
        if self.node_features:
            self.node_response = np.stack(
                [response_features(table, fit & (table.context != c), basis)
                 for c in range(len(table.contexts))]
                + [response_features(table, fit, basis)]
            )  # fmt: skip

        # The target's own measured effect elsewhere, as a feature of the perturbation rather
        # than of a gene node. A row's sources are the *other contexts'* rows of the same target
        # — never its own row, so no label leaks — which is exactly what prediction has: 294 of
        # the round's 300 targets are measured in two or more contexts. Restricting sources to
        # the training fold as well would be wrong here: a fold holds a target out of every
        # context at once, so the feature would be zero for every validation row and the model
        # would learn to ignore a feature that is present when it matters.
        pert_feat = features[:, :-1]
        if self.pert_signature:
            per_context = np.stack(
                [
                    perturbation_features(table, table.context != c, basis, list(table.target))
                    for c in range(len(table.contexts))
                ]
            )
            signature = per_context[table.context, np.arange(len(table))]
            # What a new context gets: every context's rows, since none of them is its own.
            self.target_signature = dict(
                zip(
                    table.target,
                    perturbation_features(
                        table, np.ones(len(table), bool), basis, list(table.target)
                    ),
                    strict=True,
                )
            )
            pert_feat = np.hstack([pert_feat, signature]).astype(np.float32)
            self.n_features = pert_feat.shape[1]

        index = {g: i for i, g in enumerate(table.genes)}
        pert_idx = np.array([index.get(t, -1) for t in table.target])
        mask = table.mask()  # already a fresh array (fancy indexing)
        mask[np.flatnonzero(pert_idx >= 0), pert_idx[pert_idx >= 0]] = False
        # Shared by every row of a context, so stored per context and looked up per row.
        self.context_offset = torch.as_tensor(
            (self.generic[None, :] - context_generic(table)).astype(np.float32)
        )
        tensors = {
            "pert_feat": pert_feat,
            "target_expr": features[:, -1:],
            "pert_idx": pert_idx,
            "ctx": table.context,
            "y": table.lfc() - self.generic[None, :],
            "mask": mask,
            "w": np.minimum(table.n_cells, CAP_CELLS) / CAP_CELLS,
        }
        tensors = {
            k: torch.as_tensor(v, dtype=torch.float32 if v.dtype.kind == "f" else None)
            for k, v in tensors.items()
        }
        # No copy when every row trains (`fold=None`): a boolean index would duplicate each tensor.
        self.train = Rows(**{k: v if fit.all() else v[fit] for k, v in tensors.items()})
        self.train.per_context = {"offset": self.context_offset}
        if self.augment > 0:
            real = self.train.tensors
            labels, reps = response_classes(
                real["y"].numpy(),
                real["mask"].numpy(),
                real["ctx"].numpy(),
                cluster_size=self.augment_cluster,
                seed=self.augment_seed,
            )
            self.n_classes = len(reps)
            self.train = PrototypeAugmented(
                real,
                labels,
                reps,
                ratio=self.augment,
                seed=self.augment_seed,
                blank_from=self.n_esm if self.pert_signature else None,
                p_blank=self.augment_blank_signature,
                max_lambda=self.augment_max_lambda,
                per_context=self.train.per_context,
            )
        val = ~fit
        if self.val_contexts:
            # Validate where the round lives. Sources differ by orders of magnitude in how
            # strongly their perturbations respond, so a fold spread over all of them measures
            # mostly which sources it happened to draw; naming the contexts keeps the number
            # comparable between runs and to the round. Training still sees every row.
            missing = self.val_contexts - set(table.contexts)
            if missing:
                raise ValueError(f"unknown validation contexts {missing}")
            keep = np.isin(table.context, [table.contexts.index(c) for c in self.val_contexts])
            val = val & keep
        self.val = Rows(**{k: v[val] for k, v in tensors.items()})
        self.val.per_context = {"offset": self.context_offset}

    def train_dataloader(self) -> DataLoader:
        if self.context_batches:
            sampler = ContextBatches(
                self.train.tensors["ctx"].numpy(), self.batch_size, shuffle=True
            )
            return DataLoader(self.train, batch_sampler=sampler)
        return DataLoader(self.train, batch_size=self.batch_size, shuffle=True, drop_last=False)

    def val_dataloader(self) -> DataLoader:
        if self.context_batches:
            sampler = ContextBatches(
                self.val.tensors["ctx"].numpy(), self.batch_size, shuffle=False
            )
            return DataLoader(self.val, batch_sampler=sampler)
        return DataLoader(self.val, batch_size=self.batch_size)


class ContextBatches:
    """Batches of rows that share a context, so a graph model encodes each context once per batch.

    Contexts and the rows within them are shuffled every epoch when `shuffle`.
    """

    def __init__(self, context: np.ndarray, batch_size: int, shuffle: bool, seed: int = 0):
        self.groups = [np.flatnonzero(context == c) for c in np.unique(context)]
        self.batch_size, self.shuffle = batch_size, shuffle
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        batches = []
        for rows in self.groups:
            rows = self.rng.permutation(rows) if self.shuffle else rows
            batches += [
                rows[i : i + self.batch_size].tolist() for i in range(0, len(rows), self.batch_size)
            ]
        order = self.rng.permutation(len(batches)) if self.shuffle else range(len(batches))
        return iter(batches[i] for i in order)

    def __len__(self) -> int:
        return sum(-(-len(rows) // self.batch_size) for rows in self.groups)
