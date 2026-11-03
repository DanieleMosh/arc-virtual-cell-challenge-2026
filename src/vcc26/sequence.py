"""Sequence-model bodies for the knockdown-response task: convolution, GRU, small transformer.

A row's input is one vector: the target's ESM-2 components, its signature in the other contexts
(both PCA scores, so ordered by explained variance) and its expression in the row's controls.
These models read that vector as a sequence: the convolution slides along it, and the GRU and
the transformer cut it into `token` consecutive values per step. Each body ends in the same head
as `DeltaMLP` (`hidden -> rank -> genes`), so a comparison isolates the body.
"""

import math

import torch
from torch import nn

from vcc26.model import DeltaModel


def head(hidden: int, rank: int, n_genes: int) -> nn.Sequential:
    """The low-rank readout every `DeltaModel` here shares with `DeltaMLP`."""
    return nn.Sequential(nn.Linear(hidden, rank, bias=False), nn.Linear(rank, n_genes))


def model_input(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """[rows, features + 1]: the perturbation features, then the target's expression."""
    return torch.cat([batch["pert_feat"], batch["target_expr"]], dim=1)


def tokens(x: torch.Tensor, size: int) -> torch.Tensor:
    """[rows, steps, size]: `x` cut into consecutive chunks, the last one zero-padded."""
    steps = math.ceil(x.shape[1] / size)
    x = nn.functional.pad(x, (0, steps * size - x.shape[1]))
    return x.view(x.shape[0], steps, size)


class DeltaConv(DeltaModel):
    """Two strided 1-D convolutions along the input vector, pooled, then a dense layer + head."""

    def __init__(
        self,
        n_features: int,
        n_genes: int,
        channels: int = 32,
        pooled: int = 16,
        hidden: int = 512,
        rank: int = 64,
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
    ):
        super().__init__(n_features, n_genes, lr, weight_decay)
        self.save_hyperparameters()
        self.body = nn.Sequential(
            nn.Conv1d(1, channels, kernel_size=7, stride=2, padding=3),
            nn.GELU(),
            nn.Conv1d(channels, 2 * channels, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(pooled),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(2 * channels * pooled, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = head(hidden, rank, n_genes)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.head(self.body(model_input(batch).unsqueeze(1)))


class DeltaGRU(DeltaModel):
    """A bidirectional GRU over chunks of the input vector; mean and final states feed the head."""

    def __init__(
        self,
        n_features: int,
        n_genes: int,
        token: int = 32,
        embed: int = 128,
        state: int = 256,
        hidden: int = 512,
        rank: int = 64,
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
    ):
        super().__init__(n_features, n_genes, lr, weight_decay)
        self.save_hyperparameters()
        self.embed = nn.Linear(token, embed)
        self.gru = nn.GRU(embed, state, batch_first=True, bidirectional=True)
        self.body = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(4 * state, hidden), nn.GELU(), nn.Dropout(dropout)
        )
        self.head = head(hidden, rank, n_genes)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        seq = self.embed(tokens(model_input(batch), self.hparams.token))
        out, last = self.gru(seq)  # out [rows, steps, 2 * state]; last [2, rows, state]
        summary = torch.cat([out.mean(1), last.transpose(0, 1).flatten(1)], dim=1)
        return self.head(self.body(summary))


class DeltaTransformer(DeltaModel):
    """A small pre-norm transformer encoder over chunks of the input; a [CLS] token reads it out."""

    def __init__(
        self,
        n_features: int,
        n_genes: int,
        token: int = 32,
        width: int = 128,
        depth: int = 2,
        heads: int = 4,
        hidden: int = 512,
        rank: int = 64,
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
    ):
        super().__init__(n_features, n_genes, lr, weight_decay)
        self.save_hyperparameters()
        steps = math.ceil((n_features + 1) / token)
        self.embed = nn.Linear(token, width)
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        self.position = nn.Parameter(torch.randn(1, steps + 1, width) * 0.02)
        layer = nn.TransformerEncoderLayer(
            width, heads, 2 * width, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.body = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Dropout(dropout))
        self.head = head(hidden, rank, n_genes)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        seq = self.embed(tokens(model_input(batch), self.hparams.token))
        seq = torch.cat([self.cls.expand(len(seq), -1, -1), seq], dim=1) + self.position
        return self.head(self.body(self.norm(self.encoder(seq)[:, 0])))


ARCHITECTURES = {"conv": DeltaConv, "gru": DeltaGRU, "transformer": DeltaTransformer}
