"""Build a prediction .h5ad with a baseline.

Usage: uv run scripts/predict.py <control|knockdown|transfer|mlp> [--data DIR] [-o OUT.h5ad]
           [--signatures NPZ] [--run DIR] [--checkpoint FILE] [--measured TABLE.npz]
           [--scale S] [--blend-max W --blend-cells N] [--residual]

`transfer` needs signatures built by scripts/build_signatures.py. `mlp` needs a run
directory trained by scripts/train_mlp.py; with `--measured` (a pseudobulk table), targets
some training context perturbed take that measured response instead of the model's.
`--scale` multiplies the predicted log fold changes (1 = as measured / as predicted).
`--blend-max` mixes the model into a measured response in inverse proportion to how
many cells back it, halving at `--blend-cells` (see `vcc26.predictor.Predictor.weight`).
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
        "--blend-max",
        type=float,
        default=0.0,
        help="mix the model into a measured response where it is thin (0 = never)",
    )
    parser.add_argument(
        "--blend-cells", type=float, default=600.0, help="cells at which the mix is halved"
    )
    parser.add_argument(
        "--residual",
        action="store_true",
        help="mlp: measured responses minus their source's mean response",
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
        print(
            f"{args.run}: {sum(t in known for t in bundle.perts)}/"
            f"{len(bundle.perts)} bundle targets take a measured response, the rest the model's"
        )
        perturb = predictor(
            args.run,
            bundle.genes,
            args.scale,
            measured,
            args.checkpoint,
            seed=args.seed,
            residual=args.residual,
            blend_max=args.blend_max,
            blend_cells=args.blend_cells,
        )
    else:
        perturb = BASELINES[args.baseline]
    stream = blocks(bundle, perturb, seed=args.seed)
    n_cells, nnz = write_prediction(output, bundle.genes, stream)
    print(f"{output}: {n_cells} cells x {len(bundle.genes)} genes, nnz={nnz:,}")


if __name__ == "__main__":
    main()
