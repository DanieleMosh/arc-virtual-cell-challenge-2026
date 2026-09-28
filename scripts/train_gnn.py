"""Train the relational GNN: a target's node in the gene graph -> its residual fold change.

Usage: [MLFLOW_TRACKING_URI=...] uv run --extra train --extra gnn scripts/train_gnn.py \
           --table models/pseudobulk/all.npz --esm SUPPORT_SET/ESM2_pert_features.pt \
           --graph models/graph/string.npz --output-dir models/runs [--name NAME] [--max-steps N]
           [--fold K|none] [--exclude CONTEXT ...] [--drop-targets pert_counts.csv]
           [--relations experimental,database,...] [--node-features esm,expr,response]
           [--knockdown-relation K] [--no-gene-vectors]
           [--layers 2] [--hidden 128] [--heads 4] [--seed S]

Same table, folds, holdout options and validation metric as `train_mlp.py`; batches are drawn
within one context so the graph is encoded once per batch. `--layers 0` is the no-message-
passing baseline through the same readout; `--relations` and `--node-features` are the two
ablation axes every trial reports. Uses CUDA when available.
"""

import argparse
from pathlib import Path

import lightning as L
import pandas as pd

from vcc26.data import PseudobulkDataModule
from vcc26.gnn import DeltaRGAT
from vcc26.graph import Graph, knn_edges
from vcc26.training import fit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--esm", type=Path, required=True)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--name", default="rgat--string--s0")
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--fold", default="0", help="validation fold of target symbols, or 'none'")
    parser.add_argument("--exclude", nargs="*", default=[], help="contexts kept out of training")
    parser.add_argument("--drop-targets", type=Path, default=None, help="a pert_counts.csv")
    parser.add_argument("--relations", default=None, help="comma list; default: all in the graph")
    parser.add_argument(
        "--node-features", default="esm,expr", help="comma list of esm,expr,response"
    )
    parser.add_argument(
        "--knockdown-relation",
        type=int,
        default=0,
        help="add a `knockdown` relation: each gene's K nearest by training-row signature",
    )
    parser.add_argument(
        "--no-gene-vectors", action="store_true", help="no learned per-gene readout"
    )
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--layer", default="rgat", choices=["rgat", "pyg"], help="attention layer")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument(
        "--val-contexts", nargs="*", default=[], help="validate only on these contexts"
    )
    parser.add_argument(
        "--response-k", type=int, default=64, help="PCA components of a knockdown signature"
    )
    parser.add_argument(
        "--pert-signature",
        action="store_true",
        help="describe a target by its measured effect in the other contexts, not ESM-2 alone",
    )
    args = parser.parse_args()

    L.seed_everything(args.seed)
    fold = None if args.fold == "none" else int(args.fold)
    drop = tuple(pd.read_csv(args.drop_targets)["target_gene"]) if args.drop_targets else ()
    data = PseudobulkDataModule(
        args.table,
        args.esm,
        fold,
        exclude=tuple(args.exclude),
        drop_targets=drop,
        batch_size=args.batch_size,
        context_batches=True,
        pert_signature=args.pert_signature,
        response_k=args.response_k,
        val_contexts=tuple(args.val_contexts),
    )
    data.setup()
    graph = Graph.load(args.graph)
    if graph.genes != data.genes:
        raise SystemExit(f"{args.graph} is not on the table's gene axis")
    if args.relations:
        graph = graph.select(args.relations.split(","))
    knockdown = None
    if args.knockdown_relation:  # one edge set per context, from the other contexts' signatures
        knockdown = [
            knn_edges(data.genes, r[:, :-1] * r[:, -1:], args.knockdown_relation, "knockdown")
            for r in data.node_response
        ]
    model = DeltaRGAT(
        data.n_features,
        len(data.genes),
        graph,
        data.node_esm,
        data.control_expr,
        data.node_response,
        knockdown,
        node_features=tuple(args.node_features.split(",")),
        gene_vectors=not args.no_gene_vectors,
        layer=args.layer,
        hidden=args.hidden,
        layers=args.layers,
        heads=args.heads,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    settings = {
        "model": "rgat",
        "table": str(args.table),
        "graph": str(args.graph),
        "relations": graph.relations,
        "node_features": args.node_features.split(","),
        "knockdown_relation": args.knockdown_relation,
        "gene_vectors": not args.no_gene_vectors,
        "layers": args.layers,
        "layer": args.layer,
        "pert_signature": args.pert_signature,
        "response_k": args.response_k,
        "val_contexts": list(args.val_contexts),
        "fold": args.fold,
        "exclude": list(args.exclude),
        "dropped_targets": len(drop),
        "seed": args.seed,
    }
    print(
        f"{args.name}: {len(data.train)} training rows, {len(data.val)} validation rows, "
        f"{len(data.genes)} genes, {len(graph)} edges over {graph.relations}, "
        f"node features {args.node_features}, {args.layers} layers"
    )
    trainer = fit(
        model, data, args.output_dir, args.name, args.max_steps, "vcc-2026/gnn", settings=settings
    )
    metrics = {k: round(float(v), 4) for k, v in trainer.callback_metrics.items()}
    print(f"{args.output_dir / args.name}: {metrics} on {trainer.strategy.root_device}")


if __name__ == "__main__":
    main()
