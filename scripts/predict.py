"""Build a prediction .h5ad with a baseline.

Usage: uv run scripts/predict.py <control|knockdown|transfer|mlp> [--data DIR] [-o OUT.h5ad]
           [--signatures NPZ] [--run DIR] [--checkpoint FILE] [--measured TABLE.npz]
           [--scale S] [--residual] [--fallback model|generic]

`transfer` needs signatures built by scripts/build_signatures.py. `mlp` needs a run
directory trained by scripts/train_mlp.py; with `--measured` (a pseudobulk table), targets
some training context perturbed take that measured response instead of the model's.
`--scale` multiplies the predicted log fold changes (1 = as measured / as predicted).
"""

import argparse
from pathlib import Path

from vcc26.baselines import BASELINES, transfer
from vcc26.bundle import Bundle
from vcc26.predict import blocks, write_prediction
from vcc26.predictor import predictor
from vcc26.pseudobulk import PseudobulkTable
from vcc26.signatures import Signatures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", choices=[*BASELINES, "transfer", "mlp"])
    parser.add_argument("--data", type=Path, default=Path("data/validation"))
    parser.add_argument("-o", "--output", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--signatures", type=Path, default=Path("models/signatures/all.npz"))
    parser.add_argument("--run", type=Path, default=None, help="mlp: run directory")
    parser.add_argument("--checkpoint", default=None, help="mlp: file under checkpoints/")
    parser.add_argument("--measured", type=Path, default=None, help="mlp: pseudobulk table")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument(
        "--residual",
        action="store_true",
        help="mlp: measured responses minus their source's mean response",
    )
    parser.add_argument(
        "--match",
        action="store_true",
        help="mlp: steer each block onto the context's control profile (no draw noise in its mean)",
    )
    parser.add_argument(
        "--rank-scale",
        type=float,
        default=None,
        help="mlp, with --match: move most cells by this scale for the rank test while the "
        "block's mean stays at --scale",
    )
    parser.add_argument(
        "--absorb",
        type=float,
        default=0.1,
        help="mlp, with --rank-scale: fraction of cells that hold the block's mean at --scale",
    )
    parser.add_argument(
        "--aggregate",
        choices=("mean", "median"),
        default="mean",
        help="mlp, with --measured: how the sources that measured a target are combined",
    )
    parser.add_argument(
        "--cell-weight",
        type=float,
        default=None,
        help="mlp, with --measured: weigh each source row by n / (n + CELL_WEIGHT) of its cells",
    )
    parser.add_argument(
        "--rank-top-k",
        type=int,
        default=None,
        help="mlp, with --rank-scale: move only the k largest |lfc| genes on the rank path",
    )
    parser.add_argument(
        "--fallback",
        choices=("model", "generic"),
        default="model",
        help="mlp: what serves a target --measured does not hold (the generic beat the model "
        "on the depth-matched holdout)",
    )
    args = parser.parse_args()
    output = args.output or Path("predictions") / f"{args.baseline}.h5ad"

    bundle = Bundle.load(args.data)
    if args.baseline == "transfer":
        signatures = Signatures.load(args.signatures)
        known = sum(t in set(signatures.targets) for t in bundle.perts)
        print(
            f"{args.signatures}: {len(signatures.targets)} targets; "
            f"{known}/{len(bundle.perts)} bundle targets covered, the rest get the generic response"
        )
        perturb = transfer(signatures, bundle.genes, args.scale, seed=args.seed)
    elif args.baseline == "mlp":
        if args.run is None:
            parser.error("mlp needs --run")
        measured = PseudobulkTable.load(args.measured) if args.measured else None
        known = set(measured.target) if measured is not None else set()
        covered = sum(t in known for t in bundle.perts)
        print(
            f"{args.run}: {covered}/{len(bundle.perts)} bundle targets take a measured "
            f"response, the remaining {len(bundle.perts) - covered} the {args.fallback} "
            f"(see `make audit` for the per-branch breakdown)"
        )
        perturb = predictor(
            args.run,
            bundle.genes,
            args.scale,
            measured,
            args.checkpoint,
            seed=args.seed,
            residual=args.residual,
            fallback=args.fallback,
            match=args.match,
            rank_scale=args.rank_scale,
            absorb=args.absorb,
            aggregate=args.aggregate,
            cell_weight=args.cell_weight,
            rank_top_k=args.rank_top_k,
        )
    else:
        perturb = BASELINES[args.baseline]
    stream = blocks(bundle, perturb, seed=args.seed)
    n_cells, nnz = write_prediction(output, bundle.genes, stream)
    print(f"{output}: {n_cells} cells x {len(bundle.genes)} genes, nnz={nnz:,}")


if __name__ == "__main__":
    main()
