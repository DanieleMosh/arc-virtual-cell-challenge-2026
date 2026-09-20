"""A relational graph attention network over the gene axis: target node -> response per gene.

Nodes are the model's genes; edges are the typed relations of a `Graph` (`vcc26.graph`). Node
features are what the trial asks for — the gene's ESM-2 components, its expression in the
context's controls and/or its knockdown signature from the training rows — encoded and passed
through relational graph attention layers (Busbridge et al. 2019; `RGATLayer` here, or PyTorch
Geometric's `RGATConv` with `layer="pyg"`). The target's node vector then scores every gene
with two bilinear terms, one of them expression-weighted, plus a per-gene gain and bias. On
the gene side of the readout a learned per-gene vector is added (`gene_vectors`): every gene
is an output in every row, so it is always trained — unlike a learned *target*-side embedding,
which an unseen target would enter untrained. Same batches, loss and validation metric as the
MLP (`DeltaModel`); the difference is that the response of an unseen target is read off its
neighbourhood. With `adapt`, a target's response measured in another context (`source`) is
added through a per-gene gate on the context's expression — the model then adapts a
transferred response instead of predicting from scratch.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from vcc26.graph import Graph
from vcc26.model import DeltaModel

NODE_FEATURES = ("esm", "expr", "response")
GAIN_INIT = 0.01
LAYERS = ("rgat", "pyg")


class RGATLayer(nn.Module):
    """Relational graph attention in O(relations x nodes + edges) memory.

    Each relation has its own linear map, applied to the nodes once; an edge's message is the
    source's mapped vector, its attention logit (GATv2-style, per head) comes from the mapped
    source and destination, softmax runs over each node's incoming edges of all relations
    together, and the edge weight multiplies the message. PyTorch Geometric's `RGATConv`
    computes the same family of models but gathers the [in, heads * out] weight matrix per
    edge, which is 130 GB on this gene graph; this layer is the same idea without that.
    """

    def __init__(self, dim: int, n_relations: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        if dim % heads:
            raise ValueError(f"hidden {dim} must be a multiple of heads {heads}")
        self.heads, self.dropout = heads, dropout
        self.weight = nn.Parameter(torch.empty(n_relations, dim, dim))
        self.attention = nn.Parameter(torch.empty(n_relations, heads, dim // heads))
        nn.init.xavier_uniform_(self.weight)
        nn.init.xavier_uniform_(self.attention)

    def forward(
        self,
        h: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        rel: torch.Tensor,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        n, dim = h.shape
        mapped = torch.einsum("gd,rde->rge", h, self.weight)  # [relations, nodes, dim]
        message = mapped[rel, src].view(-1, self.heads, dim // self.heads)
        receiver = mapped[rel, dst].view(-1, self.heads, dim // self.heads)
        logits = (F.leaky_relu(message + receiver, 0.2) * self.attention[rel]).sum(-1)  # [E, heads]
        index = dst[:, None].expand(-1, self.heads)
        peak = torch.full((n, self.heads), -torch.inf, device=h.device).scatter_reduce(
            0, index, logits, reduce="amax", include_self=True
        )
        score = torch.exp(logits - peak[dst])
        total = torch.zeros(n, self.heads, device=h.device).index_add_(0, dst, score)
        alpha = score / total[dst].clamp_min(1e-12)
        alpha = F.dropout(alpha, self.dropout, self.training) * weight[:, None]
        out = torch.zeros(n, self.heads, dim // self.heads, device=h.device)
        out.index_add_(0, dst, message * alpha[..., None])
        return out.view(n, dim)


class DeltaRGAT(DeltaModel):
    def __init__(
        self,
        n_features: int,
        n_genes: int,
        graph: Graph | None = None,
        node_esm: np.ndarray | None = None,
        control_expr: np.ndarray | None = None,
        node_response: np.ndarray | None = None,
        knockdown: list[Graph] | None = None,
        node_features: tuple[str, ...] = ("esm", "expr"),
        gene_vectors: bool = True,
        adapt: bool = False,
        layer: str = "rgat",
        hidden: int = 128,
        layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        n_edges: int | None = None,
        n_relations: int | None = None,
        n_contexts: int | None = None,
        n_response: int | None = None,
        n_knockdown: int | None = None,
    ):
        """`graph`, `node_esm` [genes, esm dims + 1], `control_expr` [contexts, genes] (log1p
        CP10k of each training context's controls), `node_response` [contexts + 1, genes, k + 1]
        (each gene's knockdown signature from the *other* contexts' rows, last entry from all
        rows, see `vcc26.features.response_features`) and `knockdown` (one `Graph` per entry of
        `node_response`: the `knockdown` relation, edges by signature similarity, likewise from
        the other contexts) fill buffers a checkpoint later refills."""
        if layer not in LAYERS:
            raise ValueError(f"unknown layer {layer!r}; choose from {LAYERS}")
        unknown = set(node_features) - set(NODE_FEATURES)
        if unknown:
            raise ValueError(f"unknown node features {unknown}; choose from {NODE_FEATURES}")
        if graph is not None:
            n_edges, n_relations = len(graph), len(graph.relations)
        if control_expr is not None:
            n_contexts = len(control_expr)
        if node_response is not None:
            n_response = node_response.shape[-1]
        if knockdown is not None:
            n_knockdown = sum(len(g) for g in knockdown)
        super().__init__(n_features, n_genes, lr, weight_decay)
        self.save_hyperparameters(
            ignore=["graph", "node_esm", "control_expr", "node_response", "knockdown"]
        )
        self.node_features = tuple(node_features)

        self.register_buffer("edge_index", torch.zeros(2, n_edges, dtype=torch.long))
        self.register_buffer("edge_type", torch.zeros(n_edges, dtype=torch.long))
        self.register_buffer("edge_attr", torch.zeros(n_edges, 1))
        self.register_buffer("node_esm", torch.zeros(n_genes, n_features + 1))
        self.register_buffer("control_expr", torch.zeros(n_contexts or 0, n_genes))
        n_tables = (n_contexts or 0) + 1 if n_response else 0  # one per context + all rows
        self.register_buffer("node_response", torch.zeros(n_tables, n_genes, n_response or 0))
        # The knockdown relation's edges, tagged with the context they are for (the last tag,
        # n_contexts, is the all-rows set a new context uses); relation id = the graph's count.
        self.register_buffer("kd_index", torch.zeros(2, n_knockdown or 0, dtype=torch.long))
        self.register_buffer("kd_attr", torch.zeros(n_knockdown or 0, 1))
        self.register_buffer("kd_ctx", torch.zeros(n_knockdown or 0, dtype=torch.long))
        self.n_static_relations = n_relations
        if graph is not None:
            self.edge_index = torch.from_numpy(np.stack([graph.src, graph.dst]))
            self.edge_type = torch.from_numpy(graph.rel)
            self.edge_attr = torch.from_numpy(graph.weight)[:, None].float()
        if node_esm is not None:
            self.node_esm = torch.as_tensor(node_esm, dtype=torch.float32)
        if control_expr is not None:
            self.control_expr = torch.as_tensor(control_expr, dtype=torch.float32)
        if node_response is not None:
            self.node_response = torch.as_tensor(node_response, dtype=torch.float32)
        if "response" in node_features and not (n_response or 0):
            raise ValueError("node feature 'response' needs node_response")
        if knockdown:
            if any(g.relations != ["knockdown"] for g in knockdown):
                raise ValueError("knockdown graphs carry the single relation 'knockdown'")
            n_relations += 1
            self.kd_index = torch.from_numpy(
                np.concatenate([np.stack([g.src, g.dst]) for g in knockdown], axis=1)
            )
            self.kd_attr = torch.from_numpy(np.concatenate([g.weight for g in knockdown]))[:, None]
            self.kd_ctx = torch.from_numpy(
                np.concatenate([np.full(len(g), c) for c, g in enumerate(knockdown)])
            )
        elif n_knockdown:
            n_relations += 1

        in_dim = 0
        if "esm" in node_features:
            in_dim += n_features + 1
        if "expr" in node_features:
            in_dim += 1
        if "response" in node_features:
            in_dim += n_response
        self.encoder = nn.Linear(in_dim, hidden)
        self.gene_vectors = nn.Embedding(n_genes, hidden) if gene_vectors else None
        if self.gene_vectors is not None:
            nn.init.normal_(self.gene_vectors.weight, std=0.1)
        if layer == "pyg":  # the reference implementation, for small graphs
            from torch_geometric.nn import RGATConv

            self.convs = nn.ModuleList(
                RGATConv(hidden, hidden, n_relations, heads=heads, concat=False, edge_dim=1)
                for _ in range(layers)
            )
        else:
            self.convs = nn.ModuleList(
                RGATLayer(hidden, n_relations, heads, dropout) for _ in range(layers)
            )
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.target_encoder = nn.Linear(n_features + 1, hidden)  # targets off the gene axis
        self.w1 = nn.Linear(hidden, hidden, bias=False)
        self.w2 = nn.Linear(hidden, hidden, bias=False)
        # Responses are ~0.1 in log units while two bilinear terms start at O(hidden); a small
        # initial gain keeps the first steps from spending the budget on shrinking them.
        self.gain = nn.Parameter(torch.full((n_genes,), GAIN_INIT))
        self.bias = nn.Parameter(torch.zeros(n_genes))
        self.adapt = adapt
        if adapt:
            # A response measured elsewhere passes through a per-gene gate on the context's
            # expression, open at start (= the plain transfer); the readout adds the rest. (A
            # low-rank remix of the source was tried and memorised training rows instead.)
            self.gate_w = nn.Parameter(torch.zeros(n_genes))
            self.gate_b = nn.Parameter(torch.full((n_genes,), 3.0))

    def encode(self, expr: torch.Tensor, ctx: int | None = None) -> torch.Tensor:
        """Node embeddings [genes, hidden] for a context given its control expression [genes].

        `ctx` is a training context's index — its node features and knockdown edges come from
        the other contexts' rows; None (a new context) uses the all-rows set.
        """
        which = self.node_response.shape[0] - 1 if ctx is None else ctx
        parts = []
        if "esm" in self.node_features:
            parts.append(self.node_esm)
        if "expr" in self.node_features:
            parts.append(expr[:, None])
        if "response" in self.node_features:
            parts.append(self.node_response[which])
        h = self.encoder(torch.cat(parts, dim=1))
        edge_index, edge_type, edge_attr = self.edge_index, self.edge_type, self.edge_attr
        if len(self.kd_ctx):
            keep = self.kd_ctx == (self.kd_ctx.max() if ctx is None else ctx)
            edge_index = torch.cat([edge_index, self.kd_index[:, keep]], dim=1)
            edge_type = torch.cat(
                [edge_type, torch.full((int(keep.sum()),), self.n_static_relations,
                                       dtype=torch.long, device=edge_type.device)]
            )  # fmt: skip
            edge_attr = torch.cat([edge_attr, self.kd_attr[keep]])
        for conv, norm in zip(self.convs, self.norms, strict=True):
            if isinstance(conv, RGATLayer):
                m = conv(h, edge_index[0], edge_index[1], edge_type, edge_attr[:, 0])
            else:
                m = conv(h, edge_index, edge_type, edge_attr)
            h = norm(h + F.gelu(m))
        return h

    def score(self, nodes: torch.Tensor, expr: torch.Tensor, batch: dict) -> torch.Tensor:
        """Responses [rows, genes] of a batch's targets against the context's node embeddings."""
        on_axis = batch["pert_idx"] >= 0
        target = self.target_encoder(torch.cat([batch["pert_feat"], batch["target_expr"]], dim=1))
        h_t = torch.where(on_axis[:, None], nodes[batch["pert_idx"].clamp_min(0)], target)
        keys = nodes if self.gene_vectors is None else nodes + self.gene_vectors.weight
        out = self.w1(h_t) @ keys.T + self.w2(h_t) @ (keys * expr[:, None]).T
        out = self.gain * out + self.bias
        if self.adapt and "source" in batch:
            source = batch["source"] * batch["has_source"][:, None].float()
            out = out + source * torch.sigmoid(self.gate_w * expr + self.gate_b)
        return out

    def forward(self, batch: dict) -> torch.Tensor:
        if not bool((batch["ctx"] == batch["ctx"][0]).all()):
            raise ValueError("a batch must come from one context (context_batches=True)")
        ctx = int(batch["ctx"][0])
        expr = self.control_expr[ctx]
        return self.score(self.encode(expr, ctx), expr, batch)
