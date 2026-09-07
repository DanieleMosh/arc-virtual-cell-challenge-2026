"""Build a prediction .h5ad with a STATE transition model.

Usage: uv run --extra state scripts/predict_state.py [--data DIR] [--model-dir DIR] [-o OUT.h5ad]
           [--space counts|log1p] [--mode direct|delta]

`--space` is the expression space the model was trained in: raw counts (the released
checkpoints) or log1p of counts, both at `--target-sum` counts per cell (0 = each cell's
own depth, as in the 2025 H1 training data).

`--mode direct` emits the model's output as the perturbed profile. `--mode delta` keeps
the control cell and adds only what the model attributes to the perturbation,
`x + model(x, target) - model(x, control)`, in model space: the reconstruction offset a
zero-shot model carries on an unseen context (thousands of shifted genes, near-identical
profiles across targets) cancels out, leaving the fold change on top of the real cell.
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
    gene_columns,
    library_size,
    merge_counts,
    to_counts,
    to_model_space,
)

# Median counts per cell over the model's genes in its Replogle training data.
TARGET_SUM = 1300.0


def state_blocks(
    sets: SampledSets,
    model: StateModel,
    cols: np.ndarray,
    target_sum: float,
    space: str = "counts",
    mode: str = "direct",
) -> Iterator[Block]:
    """One predicted block per (context, target gene), in submission order."""
    present = cols >= 0
    log = space == "log1p"
    for context in sets.bundle.contexts:
        controls = sets.controls[context]
        missing = []
        for task, rows in sets.items(context):
            cells = controls[rows]
            if not model.knows(task.target_gene):
                missing.append(task.target_gene)
            x = to_model_space(cells, cols, target_sum)
            inp = np.log1p(x) if log else x
            predicted = model.predict(inp, task.target_gene)
            if mode == "delta":
                predicted = inp + predicted - model.predict(inp, CONTROL)
            if log:
                predicted = np.expm1(predicted)
            predicted = predicted.clip(0)
            block = to_counts(predicted[:, present], library_size(cells, cols))
            yield task, merge_counts(cells, block, cols[present])
        if missing:
            print(
                f"context {context}: {len(missing)}/{len(sets.bundle.perts)} targets outside "
                f"the model's vocabulary, predicted from the control one-hot"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/validation"))
    default_model = Path("models/st-x-replogle-full/k562_0.99")
    parser.add_argument("--model-dir", type=Path, default=default_model)
    parser.add_argument("-o", "--output", type=Path, default=Path("predictions/state.h5ad"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target-sum", type=float, default=TARGET_SUM)
    parser.add_argument("--space", choices=["counts", "log1p"], default="counts")
    parser.add_argument("--mode", choices=["direct", "delta"], default="direct")
    args = parser.parse_args()

    bundle = Bundle.load(args.data)
    sets = SampledSets(bundle, seed=args.seed)
    model = StateModel.load(args.model_dir)
    print(f"{args.model_dir}: {len(model.genes)} genes, {model.device}")
    cols = gene_columns(model.genes, bundle.genes)
    stream = state_blocks(sets, model, cols, args.target_sum, args.space, args.mode)
    n_cells, nnz = write_prediction(args.output, bundle.genes, stream)
    print(f"{args.output}: {n_cells} cells x {len(bundle.genes)} genes, nnz={nnz:,}")


if __name__ == "__main__":
    main()
