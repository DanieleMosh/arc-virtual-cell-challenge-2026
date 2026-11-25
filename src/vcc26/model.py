"""Models of a knockdown's response: target features -> residual fold change per gene.

`DeltaModel` owns everything a model of this task shares — the masked, cell-weighted loss,
the validation metric the leaderboard cares about, the optimiser — so an architecture is
only a `forward(batch) -> [rows, genes]`. `DeltaMLP` is the simplest one.
"""

import lightning as L
import torch
from torch import nn


def masked_pearson(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-row Pearson correlation of `a` and `b` over the genes where `mask` holds."""
    m = mask.float()
    n = m.sum(1, keepdim=True).clamp_min(1)
    a = (a - (a * m).sum(1, keepdim=True) / n) * m
    b = (b - (b * m).sum(1, keepdim=True) / n) * m
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-8)


class DeltaModel(L.LightningModule):
    """Base: batches from `vcc26.data.PseudobulkDataModule`, residual fold changes out."""

    def __init__(self, n_features: int, n_genes: int, lr: float = 1e-3, weight_decay: float = 1e-2):
        super().__init__()
        self.save_hyperparameters()

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        raise NotImplementedError

    def loss(self, pred: torch.Tensor, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Mean squared error over measured genes, rows weighted by the cells behind them."""
        mask = batch["mask"].float()
        per_row = ((pred - batch["y"]) ** 2 * mask).sum(1) / mask.sum(1).clamp_min(1)
        return (per_row * batch["w"]).sum() / batch["w"].sum()

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        loss = self.loss(self(batch), batch)
        self.log("train_loss", loss, batch_size=len(batch["w"]))
        return loss

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        pred = self(batch)
        # What the leaderboard pays for: the response beyond the context's mean response.
        pearson = masked_pearson(
            pred + batch["offset"], batch["y"] + batch["offset"], batch["mask"]
        ).mean()
        self.log("val_loss", self.loss(pred, batch), batch_size=len(batch["w"]))
        self.log("val_pearson", pearson, batch_size=len(batch["w"]), prog_bar=True)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay
        )


class DeltaMLP(DeltaModel):
    """ESM-2 components + the target's expression -> MLP -> low-rank head over genes.

    The head is `hidden -> rank -> genes`: a few hundred training targets cannot support a
    free map onto 18k genes, and responses are low-dimensional anyway. `layers` is the number
    of hidden blocks (Linear, GELU, Dropout) before the head.
    """

    def __init__(
        self,
        n_features: int,
        n_genes: int,
        hidden: int = 512,
        rank: int = 64,
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        layers: int = 2,
    ):
        super().__init__(n_features, n_genes, lr, weight_decay)
        self.save_hyperparameters()
        if layers < 1:
            raise ValueError("DeltaMLP needs at least one hidden layer")
        blocks = [nn.Linear(n_features + 1, hidden), nn.GELU(), nn.Dropout(dropout)]
        for _ in range(layers - 1):
            blocks += [nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout)]
        # Same module order as the original two-layer net, so its checkpoints still load.
        self.net = nn.Sequential(
            *blocks,
            nn.Linear(hidden, rank, bias=False),
            nn.Linear(rank, n_genes),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.net(torch.cat([batch["pert_feat"], batch["target_expr"]], dim=1))
