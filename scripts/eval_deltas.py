"""Score the reference predictors on unseen-target folds of the pseudobulk table.

Usage: uv run scripts/eval_deltas.py TABLE.npz --esm ESM2_pert_features.pt [--exclude CONTEXT]

Prints the residual Pearson (see `vcc26.evaluate`) of: `generic` (the mean response, the
leaderboard's zero), `signature` (the target's measured response elsewhere — the generic
for an unseen target) and `ridge` (ESM-2 features -> residual, closed form). Validation
targets are unseen in every training context; `--exclude` also keeps one context out of
training and validates on it alone, which is the round's situation. A model is worth the
scorer's time only if it beats all three here.
"""

import argparse
from pathlib import Path

import numpy as np

from vcc26.evaluate import (
    folds,
    predict_generic,
    predict_ridge,
    predict_signature,
    residual_pearson,
)
from vcc26.features import esm_features, table_features
from vcc26.pseudobulk import PseudobulkTable


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("table", type=Path)
    parser.add_argument("--esm", type=Path, required=True)
    parser.add_argument("--exclude", default=None, help="context held out of training")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=100.0, help="ridge penalty")
    args = parser.parse_args()

    table = PseudobulkTable.load(args.table)
    features, known = table_features(table, *esm_features(args.esm))
    print(f"{args.table}: {len(table)} rows, {int((~known).sum())} without an ESM-2 embedding")
    table, features = table.rows(known), features[known]
    fold = folds(table, args.folds)
    held = table.context == table.contexts.index(args.exclude) if args.exclude else None

    scores: dict[str, list[float]] = {"generic": [], "signature": [], "ridge": []}
    for f in range(args.folds):
        val = (fold == f) & (held if held is not None else True)
        fit = (fold != f) & (~held if held is not None else True)
        rows, train = np.flatnonzero(val), table.rows(fit)
        if not len(rows):
            continue
        targets = table.target[rows]
        predictions = {
            "generic": predict_generic(train, targets),
            "signature": predict_signature(train, targets),
            "ridge": predict_ridge(train, features[fit], features[rows], args.alpha),
        }
        for name, pred in predictions.items():
            scores[name].append(residual_pearson(pred, table, rows)[0])
        print(f"fold {f}: {len(rows)} validation rows, {len(train)} training rows")
    for name, values in scores.items():
        print(f"{name:10s} residual Pearson {np.mean(values):+.3f} +- {np.std(values):.3f}")


if __name__ == "__main__":
    main()
