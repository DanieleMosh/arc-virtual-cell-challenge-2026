"""Build a prediction .h5ad with a STATE transition model.

Usage: uv run --extra state scripts/predict_state.py [--data DIR] [--model-dir DIR] [-o OUT.h5ad]
           [--checkpoint final.ckpt] [--ttft EPOCHS] [--mode direct|delta]
           [--space counts|log1p] [--target-sum N]

The expression space comes from the run directory's `predict.toml` (written by
`scripts/train_state.py`; the released checkpoints, which have none, are raw counts at
1300 counts per cell). `--space`/`--target-sum` override it.

`--ttft EPOCHS` fine-tunes the model on each context's control cells before predicting
that context (Arc's test-time fine-tuning: controls -> controls with the control
embedding), then restores the weights for the next context. On a context the model never
saw this removes the reconstruction offset the decoder otherwise carries.

`--mode direct` emits the model's output as the perturbed profile. `--mode delta` keeps
the control cell and adds only what the model attributes to the perturbation,
`x + model(x, target) - model(x, control)`, in model space.

Every target must be in the model's perturbation vocabulary (ESM-2 features cover any
gene symbol); a run whose map misses some refuses to predict unless `--allow-missing`,
in which case those targets are predicted from the control embedding, i.e. unperturbed.
"""

import argparse
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from vcc26.bundle import Bundle
from vcc26.predict import Block, write_prediction
from vcc26.sampling import SampledSets
from vcc26.state import (
    CONTROL,
    StateModel,
    from_model_space,
    gene_columns,
    library_size,
    merge_counts,
    to_counts,
    to_model_space,
)


def state_blocks(
    sets: SampledSets,
    model: StateModel,
    cols: np.ndarray,
    target_sum: float,
    space: str,
    mode: str = "direct",
    ttft: int = 0,
    ttft_lr: float = 1e-5,
    ttft_cells: int = 0,
) -> Iterator[Block]:
    """One predicted block per (context, target gene), in submission order."""
    present = cols >= 0
    for context in sets.bundle.contexts:
        controls = sets.controls[context]
        weights = None
        if ttft:
            rows = np.arange(controls.shape[0])
            if ttft_cells and ttft_cells < len(rows):
                rows = np.random.default_rng(0).choice(rows, ttft_cells, replace=False)
            weights = model.snapshot()
            losses = model.finetune_on_controls(
                to_model_space(controls[rows], cols, target_sum, space), ttft, ttft_lr
            )
            print(
                f"context {context}: ttft {len(rows)} cells, loss "
                + " ".join(f"{v:.4f}" for v in losses)
            )
        for task, rows in sets.items(context):
            cells = controls[rows]
            inp = to_model_space(cells, cols, target_sum, space)
            predicted = model.predict(inp, task.target_gene)
            if mode == "delta":
                predicted = inp + predicted - model.predict(inp, CONTROL)
            block = to_counts(
                from_model_space(predicted, space)[:, present], library_size(cells, cols)
            )
            yield task, merge_counts(cells, block, cols[present])
        if weights is not None:
            model.restore(weights)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/validation"))
    default_model = Path("models/st-x-replogle-full/k562_0.99")
    parser.add_argument("--model-dir", type=Path, default=default_model)
    parser.add_argument("--checkpoint", default="final.ckpt", help="file under checkpoints/")
    parser.add_argument("-o", "--output", type=Path, default=Path("predictions/state.h5ad"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target-sum", type=float, default=None, help="default: predict.toml")
    parser.add_argument("--space", choices=["counts", "log1p"], default=None)
    parser.add_argument("--mode", choices=["direct", "delta"], default="direct")
    parser.add_argument("--ttft", type=int, default=0, help="test-time fine-tuning epochs")
    parser.add_argument("--ttft-lr", type=float, default=1e-5)
    parser.add_argument("--ttft-cells", type=int, default=0, help="controls to tune on (0: all)")
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args()

    bundle = Bundle.load(args.data)
    sets = SampledSets(bundle, seed=args.seed)
    model = StateModel.load(args.model_dir, checkpoint=args.checkpoint)
    space = args.space or model.space
    target_sum = model.target_sum if args.target_sum is None else args.target_sum
    print(
        f"{args.model_dir}/{args.checkpoint}: {len(model.genes)} genes, {model.device}, "
        f"space={space} target_sum={target_sum:g} mode={args.mode} ttft={args.ttft}"
    )
    missing = model.missing(bundle.perts)
    print(f"targets covered: {len(bundle.perts) - len(missing)}/{len(bundle.perts)}")
    if missing and not args.allow_missing:
        raise SystemExit(
            f"targets outside the model's vocabulary: {missing[:10]}... (--allow-missing)"
        )

    cols = gene_columns(model.genes, bundle.genes)
    stream = state_blocks(
        sets, model, cols, target_sum, space, args.mode, args.ttft, args.ttft_lr, args.ttft_cells
    )
    n_cells, nnz = write_prediction(args.output, bundle.genes, stream)
    print(f"{args.output}: {n_cells} cells x {len(bundle.genes)} genes, nnz={nnz:,}")


if __name__ == "__main__":
    main()
