"""How many off-target genes does a baseline actually call? Run this before spending a slot.

Four of the six scored metrics look only at genes the prediction calls significant, with
the target's own gene removed first. A prediction that calls nothing scores 0 there, which
is well below the baseline — `knockdown` lost 94% of its score that way (see README,
Scoring). This is the pre-flight check for that: it needs no ground truth and no
submission file, only the controls bundle.

Usage: uv run scripts/de_calls.py <baseline> [--data DIR] [--targets N] [--context A]
"""

import argparse
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.stats import mannwhitneyu

from vcc26.baselines import BASELINES
from vcc26.bundle import Bundle

N_REFERENCE = 400


def cpm_log(counts: sp.csr_matrix) -> np.ndarray:
    """Counts -> log1p CPM-per-10k, the space a DE test sees."""
    x = np.asarray(counts.todense(), dtype=np.float64)
    return np.log1p(x / x.sum(1, keepdims=True).clip(1) * 1e4)


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    q = p[order] * len(p) / np.arange(1, len(p) + 1)
    out = np.empty_like(q)
    out[order] = np.minimum.accumulate(q[::-1])[::-1].clip(0, 1)
    return out


def n_called(pred: sp.csr_matrix, reference: np.ndarray, target: int, alpha: float) -> int:
    """Off-target genes the prediction calls differentially expressed, the scorer's n_pred.

    ponytail: Mann-Whitney + BH on one context against held-out controls, where the scorer
    runs its own DE engine against the real controls. Good enough to tell "calls nothing"
    from "calls something", which is the failure this catches; not a score. For a score,
    use cell-eval2 against real perturbed cells.
    """
    _, p = mannwhitneyu(cpm_log(pred), reference, axis=0)
    significant = benjamini_hochberg(np.nan_to_num(p, nan=1.0)) < alpha
    significant[target] = False  # the scorer anti-joins the target's own gene (spec 2.7c)
    return int(significant.sum())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", choices=BASELINES)
    parser.add_argument("--data", type=Path, default=Path("data/validation"))
    parser.add_argument("--context", default=None, help="default: the bundle's first")
    parser.add_argument("--targets", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    bundle = Bundle.load(args.data)
    context = args.context or bundle.contexts[0]
    controls = sp.csr_matrix(bundle.load_controls(context).X)
    gene_index = {g: i for i, g in enumerate(bundle.genes)}
    perturb = BASELINES[args.baseline]

    rng = np.random.default_rng(args.seed)
    held_out = rng.choice(controls.shape[0], N_REFERENCE, replace=False)
    reference = cpm_log(controls[held_out])
    pool = np.setdiff1d(np.arange(controls.shape[0]), held_out)

    targets = rng.choice(list(bundle.perts), min(args.targets, len(bundle.perts)), replace=False)
    counts = []
    for gene in targets:
        rows = rng.choice(pool, bundle.perts[gene], replace=False)
        cells = controls[rows]
        counts.append(
            n_called(perturb(cells, gene_index.get(gene)), reference, gene_index[gene], args.alpha)
        )
    counts = np.array(counts)

    print(f"{args.baseline} on context {context}, {len(targets)} targets, alpha={args.alpha}")
    print(
        f"  off-target genes called: median {np.median(counts):.0f}, "
        f"mean {counts.mean():.1f}, max {counts.max()}"
    )
    silent = int((counts == 0).sum())
    print(f"  targets calling nothing : {silent}/{len(counts)}")
    if silent == len(counts):
        print(
            "\n  This prediction is SILENT. Four of the six scored metrics see an empty\n"
            "  set and return 0, which is far below the baseline. Do not submit it."
        )


if __name__ == "__main__":
    main()
