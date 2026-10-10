"""Fit a `DeltaModel` and leave a self-contained run directory behind.

`<run>/checkpoints/final.ckpt` and, with a validation fold, `best.ckpt` (by `val_pearson`);
`<run>/version_0/metrics.csv`; and what prediction needs without the training data:
`genes.txt` (the model's gene axis), `generic.npy` (the mean response the residual rides on),
`features.npz` (the reduced ESM-2 table, so any gene symbol can be predicted, and the target
signatures when the run used them) and `run.toml`.
Runs on CUDA when there is one; MLflow tracks the run when `MLFLOW_TRACKING_URI` is set.
"""

import json
import os
from pathlib import Path

import lightning as L
import numpy as np
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from vcc26.data import PseudobulkDataModule
from vcc26.model import DeltaModel

VAL_EVERY_STEPS = 50


def loggers(output_dir: Path, name: str, experiment: str) -> list:
    out = [CSVLogger(save_dir=output_dir, name=name, version=0)]
    if uri := os.environ.get("MLFLOW_TRACKING_URI"):
        from lightning.pytorch.loggers import MLFlowLogger

        out.append(MLFlowLogger(experiment_name=experiment, run_name=name, tracking_uri=uri))
    return out


def save_run(run_dir: Path, data: PseudobulkDataModule, settings: dict) -> None:
    """The inference-side artifacts of a run (see the module docstring)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "genes.txt").write_text("\n".join(data.genes) + "\n")
    np.save(run_dir / "generic.npy", data.generic)
    arrays = {"names": np.array(data.esm_names), "esm": data.esm}
    if data.target_signature:  # what the model was told about a target's effect elsewhere
        arrays["signature_names"] = np.array(list(data.target_signature))
        arrays["signature"] = np.stack(list(data.target_signature.values()))
    np.savez_compressed(run_dir / "features.npz", **arrays)
    lines = [f"{k} = {toml_value(v)}" for k, v in settings.items()]
    (run_dir / "run.toml").write_text("\n".join(lines) + "\n")


def toml_value(v) -> str:
    """A scalar or flat list of scalars as a TOML value (`repr` spells bools as `True`)."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(toml_value(x) for x in v) + "]"
    return json.dumps(v) if isinstance(v, str) else repr(v)


def fit(
    model: DeltaModel,
    data: PseudobulkDataModule,
    output_dir: Path,
    name: str,
    max_steps: int,
    experiment: str = "vcc-2026/mlp",
    settings: dict | None = None,
) -> L.Trainer:
    data.setup()
    run_dir = Path(output_dir) / name
    save_run(run_dir, data, settings or {})
    validate = len(data.val) > 0
    best = ModelCheckpoint(
        dirpath=run_dir / "checkpoints", filename="best", monitor="val_pearson", mode="max"
    )
    steps_per_epoch = max(1, -(-len(data.train) // data.batch_size))
    torch.set_float32_matmul_precision("high")
    trainer = L.Trainer(
        accelerator="auto",
        devices=1,
        max_steps=max_steps,
        check_val_every_n_epoch=max(1, VAL_EVERY_STEPS // steps_per_epoch),
        limit_val_batches=1.0 if validate else 0,
        log_every_n_steps=min(10, steps_per_epoch),
        logger=loggers(Path(output_dir), name, experiment),
        callbacks=[best] if validate else [],
        enable_checkpointing=validate,
        enable_progress_bar=False,
    )
    trainer.fit(model, datamodule=data)
    trainer.save_checkpoint(run_dir / "checkpoints" / "final.ckpt")
    return trainer
