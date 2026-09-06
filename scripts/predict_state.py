"""Build a prediction .h5ad with a STATE transition model.

Usage: uv run --extra state scripts/predict_state.py [--data DIR] [--model-dir DIR] [-o OUT.h5ad]
"""

import argparse
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from vcc26.bundle import Bundle
from vcc26.predict import Block, write_prediction
from vcc26.sampling import SampledSets
from vcc26.state import (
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
    sets: SampledSets, model: StateModel, cols: np.ndarray, target_sum: float
) -> Iterator[Block]:
    """One predicted block per (context, target gene), in submission order."""
    present = cols >= 0
    for context in sets.bundle.contexts:
        controls = sets.controls[context]
        skipped = []
        for task, rows in sets.items(context):
            cells = controls[rows]
            if model.knows(task.target_gene):
                predicted = model.predict(to_model_space(cells, cols, target_sum), task.target_gene)
                block = to_counts(predicted[:, present], library_size(cells, cols))
                yield task, merge_counts(cells, block, cols[present])
            else:
                # Outside the model's vocabulary the model can only return its unperturbed
                # profile, and writing that over real control counts scores below the
                # control floor. Leave the cells alone instead.
                yield task, cells
                skipped.append(task.target_gene)
        if skipped:
            print(
                f"context {context}: {len(skipped)}/{len(sets.bundle.perts)} targets outside "
                f"the model's vocabulary, left as controls"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/validation"))
    default_model = Path("models/st-x-replogle-full/k562_0.99")
    parser.add_argument("--model-dir", type=Path, default=default_model)
    parser.add_argument("-o", "--output", type=Path, default=Path("predictions/state.h5ad"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target-sum", type=float, default=TARGET_SUM)
    args = parser.parse_args()

    bundle = Bundle.load(args.data)
    sets = SampledSets(bundle, seed=args.seed)
    model = StateModel.load(args.model_dir)
    cols = gene_columns(model.genes, bundle.genes)
    stream = state_blocks(sets, model, cols, args.target_sum)
    n_cells, nnz = write_prediction(args.output, bundle.genes, stream)
    print(f"{args.output}: {n_cells} cells x {len(bundle.genes)} genes, nnz={nnz:,}")


if __name__ == "__main__":
    main()
