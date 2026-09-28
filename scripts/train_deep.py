"""Train a context-conditioned model: the same target, predicted for the cell type at hand.

Usage: [MLFLOW_TRACKING_URI=...] uv run --extra train scripts/train_deep.py \
           --arch film|cross|adaln --table models/pseudobulk/support.npz \
           --esm SUPPORT_SET/ESM2_pert_features.pt \
           --output-dir models/runs [--name NAME] [--max-steps N] [--fold K|none]
           [--exclude CONTEXT ...] [--drop-targets pert_counts.csv] [--seed S]

`--arch` picks the conditioning (see `vcc26.deep`). Otherwise identical to `train_mlp.py`:
`--fold K` validates on one fold of target symbols, unseen in every training context
(`val_pearson`, see `vcc26.evaluate`); `--fold none` trains on everything, for a submission.
`--exclude hepg2 --drop-targets data/holdout-hepg2/pert_counts.csv` is the honest setup for
`make score ROUND=holdout-hepg2`. Uses CUDA when available.
"""

import argparse
from pathlib import Path

import lightning as L
import pandas as pd

from vcc26.data import PseudobulkDataModule
from vcc26.deep import ARCHITECTURES, DeltaContext
from vcc26.features import response_basis
from vcc26.training import fit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--esm", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--arch", default="film", choices=ARCHITECTURES)
    parser.add_argument("--name", default="deep--film--s0")
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--fold", default="0", help="validation fold of target symbols, or 'none'")
    parser.add_argument("--exclude", nargs="*", default=[], help="contexts kept out of training")
    parser.add_argument("--drop-targets", type=Path, default=None, help="a pert_counts.csv")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--heads", type=int, default=4, help="cross: attention heads")
    parser.add_argument("--queries", type=int, default=32, help="cross: gene-program queries")
    parser.add_argument("--blocks", type=int, default=2, help="adaln: transformer blocks")
    parser.add_argument("--context-k", type=int, default=32, help="components of a context profile")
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
        pert_signature=args.pert_signature,
        response_k=args.response_k,
        val_contexts=tuple(args.val_contexts),
    )
    data.setup()
    model = DeltaContext(
        data.n_features,
        len(data.genes),
        args.arch,
        data.control_expr,
        response_basis(data.control_expr, args.context_k),
        hidden=args.hidden,
        rank=args.rank,
        heads=args.heads,
        queries=args.queries,
        blocks=args.blocks,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    settings = {
        "model": "deep",
        "arch": args.arch,
        "table": str(args.table),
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
        f"{len(data.genes)} genes, {data.n_features} target features, arch {args.arch}"
    )
    trainer = fit(model, data, args.output_dir, args.name, args.max_steps, settings=settings)
    metrics = {k: round(float(v), 4) for k, v in trainer.callback_metrics.items()}
    print(f"{args.output_dir / args.name}: {metrics} on {trainer.strategy.root_device}")


if __name__ == "__main__":
    main()
