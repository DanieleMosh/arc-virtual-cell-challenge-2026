"""Torch/Lightning view of the sampled control cell sets."""

from pathlib import Path

import lightning as L
import torch
from torch.utils.data import DataLoader, Dataset

from vcc26.bundle import Bundle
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
