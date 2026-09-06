"""Build a prediction .h5ad with a STATE transition model.

Usage: uv run --extra state scripts/predict_state.py [--data DIR] [--model-dir DIR] [-o OUT.h5ad]
"""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import scipy.sparse as sp

from vcc26.bundle import Bundle
from vcc26.predict import assemble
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


def predict_context(
    context: str, sets: SampledSets, model: StateModel, cols: np.ndarray, target_sum: float
) -> ad.AnnData:
    controls = sets.controls[context]
    present = cols >= 0
    blocks, labels, skipped = [], [], []
    for task, rows in sets.items(context):
        cells = controls[rows]
        if model.knows(task.target_gene):
            predicted = model.predict(to_model_space(cells, cols, target_sum), task.target_gene)
            block = to_counts(predicted[:, present], library_size(cells, cols))
            blocks.append(merge_counts(cells, block, cols[present]))
        else:
            # Outside the model's vocabulary the model can only return its unperturbed
            # profile, and writing that over real control counts scores below the control
            # floor. Leave the cells alone instead.
            blocks.append(cells)
            skipped.append(task.target_gene)
        labels.extend([task.target_gene] * task.n_cells)
    if skipped:
        print(
            f"context {context}: {len(skipped)}/{len(sets.bundle.perts)} targets outside the "
            f"model's vocabulary, left as controls"
        )
    return assemble(sp.vstack(blocks, format="csr"), labels, context, sets.bundle.genes)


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
    pred = ad.concat(
        [predict_context(c, sets, model, cols, args.target_sum) for c in bundle.contexts]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pred.write_h5ad(args.output)
    print(f"{args.output}: {pred.n_obs} cells x {pred.n_vars} genes, nnz={pred.X.nnz:,}")


if __name__ == "__main__":
    main()
