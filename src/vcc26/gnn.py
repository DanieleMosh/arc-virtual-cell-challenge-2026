"""A relational graph attention network over the gene axis: target node -> response per gene.

Nodes are the model's genes; edges are the typed relations of a `Graph` (`vcc26.graph`). Node
features are what the trial asks for — the gene's ESM-2 components and/or its expression in
the context's controls — encoded and passed through `RGATConv` layers (Busbridge et al. 2019,
PyTorch Geometric). The target's node vector then scores every gene with two bilinear terms,
one of them expression-weighted, plus a per-gene gain and bias. On the gene side of the
readout a learned per-gene vector is added (`gene_vectors`): every gene is an output in every
row, so it is always trained — unlike a learned *target*-side embedding, which an unseen target
would enter untrained. Same batches, loss and validation metric as the MLP (`DeltaModel`); the
difference is that the response of an unseen target is read off its neighbourhood.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from vcc26.graph import Graph
from vcc26.model import DeltaModel

NODE_FEATURES = ("esm", "expr")
GAIN_INIT = 0.01


class DeltaRGAT(DeltaModel):
    def __init__(
        self,
        n_features: int,
        n_genes: int,
        graph: Graph | None = None,
        node_esm: np.ndarray | None = None,
        control_expr: np.ndarray | None = None,
        node_features: tuple[str, ...] = ("esm", "expr"),
        gene_vectors: bool = True,
        hidden: int = 128,
        layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        n_edges: int | None = None,
        n_relations: int | None = None,
        n_contexts: int | None = None,
    ):
        """`graph`, `node_esm` [genes, esm dims + 1] and `control_expr` [contexts, genes] (log1p
        CP10k of each training context's controls) fill buffers a checkpoint later refills."""
        from torch_geometric.nn import RGATConv

        unknown = set(node_features) - set(NODE_FEATURES)
        if unknown:
            raise ValueError(f"unknown node features {unknown}; choose from {NODE_FEATURES}")
        if graph is not None:
            n_edges, n_relations = len(graph), len(graph.relations)
        if control_expr is not None:
            n_contexts = len(control_expr)
        super().__init__(n_features, n_genes, lr, weight_decay)
        self.save_hyperparameters(ignore=["graph", "node_esm", "control_expr"])
        self.node_features = tuple(node_features)

        self.register_buffer("edge_index", torch.zeros(2, n_edges, dtype=torch.long))
        self.register_buffer("edge_type", torch.zeros(n_edges, dtype=torch.long))
        self.register_buffer("edge_attr", torch.zeros(n_edges, 1))
        self.register_buffer("node_esm", torch.zeros(n_genes, n_features + 1))
        self.register_buffer("control_expr", torch.zeros(n_contexts or 0, n_genes))
        if graph is not None:
            self.edge_index = torch.from_numpy(np.stack([graph.src, graph.dst]))
            self.edge_type = torch.from_numpy(graph.rel)
            self.edge_attr = torch.from_numpy(graph.weight)[:, None].float()
        if node_esm is not None:
            self.node_esm = torch.as_tensor(node_esm, dtype=torch.float32)
        if control_expr is not None:
            self.control_expr = torch.as_tensor(control_expr, dtype=torch.float32)

        in_dim = 0
        if "esm" in node_features:
            in_dim += n_features + 1
        if "expr" in node_features:
            in_dim += 1
        self.encoder = nn.Linear(in_dim, hidden)
        self.gene_vectors = nn.Embedding(n_genes, hidden) if gene_vectors else None
        if self.gene_vectors is not None:
            nn.init.normal_(self.gene_vectors.weight, std=0.1)
        self.convs = nn.ModuleList(
            RGATConv(
                hidden, hidden, n_relations, heads=heads, concat=False, edge_dim=1, dropout=dropout
            )
            for _ in range(layers)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.target_encoder = nn.Linear(n_features + 1, hidden)  # targets off the gene axis
        self.w1 = nn.Linear(hidden, hidden, bias=False)
        self.w2 = nn.Linear(hidden, hidden, bias=False)
        # Responses are ~0.1 in log units while two bilinear terms start at O(hidden); a small
        # initial gain keeps the first steps from spending the budget on shrinking them.
        self.gain = nn.Parameter(torch.full((n_genes,), GAIN_INIT))
        self.bias = nn.Parameter(torch.zeros(n_genes))

    def encode(self, expr: torch.Tensor) -> torch.Tensor:
        """Node embeddings [genes, hidden] for a context given its control expression [genes]."""
        parts = []
        if "esm" in self.node_features:
            parts.append(self.node_esm)
        if "expr" in self.node_features:
            parts.append(expr[:, None])
        h = self.encoder(torch.cat(parts, dim=1))
        for conv, norm in zip(self.convs, self.norms, strict=True):
            h = norm(h + F.gelu(conv(h, self.edge_index, self.edge_type, self.edge_attr)))
        return h

    def score(self, nodes: torch.Tensor, expr: torch.Tensor, batch: dict) -> torch.Tensor:
        """Responses [rows, genes] of a batch's targets against the context's node embeddings."""
        on_axis = batch["pert_idx"] >= 0
        target = self.target_encoder(torch.cat([batch["pert_feat"], batch["target_expr"]], dim=1))
        h_t = torch.where(on_axis[:, None], nodes[batch["pert_idx"].clamp_min(0)], target)
        keys = nodes if self.gene_vectors is None else nodes + self.gene_vectors.weight
        out = self.w1(h_t) @ keys.T + self.w2(h_t) @ (keys * expr[:, None]).T
        return self.gain * out + self.bias

    def forward(self, batch: dict) -> torch.Tensor:
        if not bool((batch["ctx"] == batch["ctx"][0]).all()):
            raise ValueError("a batch must come from one context (context_batches=True)")
        expr = self.control_expr[batch["ctx"][0]]
        return self.score(self.encode(expr), expr, batch)
