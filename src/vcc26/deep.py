"""Context-conditioned models: the same target, predicted differently in a different cell type.

`DeltaMLP` reads only the target — it cannot say what a knockdown does *here* as opposed to
somewhere else, though the round is precisely a cross-context task and the data module already
carries every context's control profile. These three condition on it, smallest first:

* `film` — the MLP with feature-wise modulation: the context scales and shifts each hidden layer.
  The minimal test of whether knowing the context helps at all.
* `cross` — the target attends over a learned set of gene-program queries whose values come from
  the context's expression, so context and perturbation stay separate factors rather than being
  concatenated (the 2025 winner's "disentangled cross-attention decoder", at a size this data
  supports).
* `adaln` — a small pre-norm transformer whose LayerNorms are modulated by context and target
  together, the published way to condition a transformer on continuous covariates.

All predict the residual fold change and share `DeltaModel`'s masked, cell-weighted loss. The
context is compressed before it is used: a raw profile is 18k numbers against a few thousand
training rows, which is how you fit noise.
"""

import numpy as np
import torch
from torch import nn

from vcc26.model import DeltaModel

ARCHITECTURES = ("film", "cross", "adaln")


class ContextEncoder(nn.Module):
    """A context's control profile [genes] -> a small vector, through a fixed basis."""

    def __init__(self, basis: np.ndarray | None, n_genes: int, n_context: int, hidden: int):
        super().__init__()
        k = basis.shape[1] if basis is not None else n_context
        self.register_buffer("basis", torch.zeros(n_genes, k))
        if basis is not None:
            self.basis = torch.as_tensor(basis, dtype=torch.float32)
        self.net = nn.Sequential(nn.Linear(k, hidden), nn.GELU(), nn.Linear(hidden, hidden))

    def forward(self, expr: torch.Tensor) -> torch.Tensor:
        return self.net(expr @ self.basis)


class DeltaContext(DeltaModel):
    """Shared plumbing: the context profiles, the encoders, and a low-rank head over genes."""

    def __init__(
        self,
        n_features: int,
        n_genes: int,
        arch: str = "film",
        control_expr: np.ndarray | None = None,
        context_basis: np.ndarray | None = None,
        hidden: int = 512,
        rank: int = 64,
        heads: int = 4,
        queries: int = 32,
        blocks: int = 2,
        dropout: float = 0.5,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        n_contexts: int | None = None,
        n_context_basis: int | None = None,
    ):
        if arch not in ARCHITECTURES:
            raise ValueError(f"unknown architecture {arch!r}; choose from {ARCHITECTURES}")
        if control_expr is not None:
            n_contexts = len(control_expr)
        if context_basis is not None:
            n_context_basis = context_basis.shape[1]
        super().__init__(n_features, n_genes, lr, weight_decay)
        self.save_hyperparameters(ignore=["control_expr", "context_basis"])
        self.arch = arch

        self.register_buffer("control_expr", torch.zeros(n_contexts or 0, n_genes))
        if control_expr is not None:
            self.control_expr = torch.as_tensor(control_expr, dtype=torch.float32)
        self.context = ContextEncoder(context_basis, n_genes, n_context_basis or 0, hidden)
        self.target = nn.Sequential(
            nn.Linear(n_features + 1, hidden), nn.GELU(), nn.Dropout(dropout)
        )
        self.head = nn.Sequential(nn.Linear(hidden, rank, bias=False), nn.Linear(rank, n_genes))
        self.drop = nn.Dropout(dropout)

        if arch == "film":
            self.film = nn.Linear(hidden, 2 * hidden)
            self.body = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU())
        elif arch == "cross":
            self.queries = nn.Parameter(torch.randn(queries, hidden) * 0.02)
            self.attn = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
            self.norm = nn.LayerNorm(hidden)
        else:
            self.blocks = nn.ModuleList(
                nn.ModuleDict(
                    {
                        "norm": nn.LayerNorm(hidden, elementwise_affine=False),
                        "mod": nn.Linear(hidden, 2 * hidden),
                        "net": nn.Sequential(
                            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout)
                        ),
                    }
                )
                for _ in range(blocks)
            )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        h = self.target(torch.cat([batch["pert_feat"], batch["target_expr"]], dim=1))
        c = self.context(self.control_expr[batch["ctx"]])

        if self.arch == "film":
            scale, shift = self.film(c).chunk(2, dim=1)
            h = self.body(h * (1 + scale) + shift)
        elif self.arch == "cross":
            # the context supplies what there is to say; the target asks which of it applies
            values = self.queries[None] * c[:, None, :]
            h = self.norm(h + self.attn(h[:, None], values, values, need_weights=False)[0][:, 0])
        else:
            for block in self.blocks:
                scale, shift = block["mod"](c).chunk(2, dim=1)
                h = h + block["net"](block["norm"](h) * (1 + scale) + shift)
        return self.head(self.drop(h))
