"""Does low-rank denoising across targets raise agreement between independent screens?

Usage: uv run scripts/eval_denoise.py A.h5ad B.h5ad [--ranks 8,32,128] [--folds 20]

Two published pseudobulk screens of the same knockdowns are two noisy measurements of one
quantity, so their per-target agreement is a direct read on measurement noise. Denoising one
side and scoring against the *other* (untouched) side cannot be circular. Reports the paired
gain with a bootstrap interval, plus the controls a proxy needs: Spearman (ranking), mean
|lfc| (magnitude), and the per-gene error on the truth's strongest genes.
"""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
from scipy.stats import spearmanr

from vcc26.denoise import leave_one_out
from vcc26.pseudobulk import EPS, from_replogle_bulk

TOP = 200


def residual(p) -> np.ndarray:
    lfc = np.log((p.mean + EPS) / (p.control[None, :] + EPS))
    return (lfc - lfc.mean(0, keepdims=True)).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--ranks", default="8,16,32,64,128,256")
    parser.add_argument("--folds", type=int, default=20)
    args = parser.parse_args()

    genes = list(dict.fromkeys(ad.read_h5ad(args.a, backed="r").var["gene_name"].astype(str)))
    pa, pb = (from_replogle_bulk(p, genes) for p in (args.a, args.b))
    ia = {t: i for i, t in enumerate(pa.targets)}
    ib = {t: i for i, t in enumerate(pb.targets)}
    shared = sorted(set(ia) & set(ib))
    keep = pa.measured & pb.measured
    A = residual(pa)[[ia[t] for t in shared]][:, keep]
    B = residual(pb)[[ib[t] for t in shared]][:, keep]
    print(f"{len(shared)} shared targets, {int(keep.sum())} genes measured in both")

    def rows(x, y):
        return np.array(
            [np.corrcoef(u, v)[0, 1] for u, v in zip(x, y, strict=True) if u.std() > 1e-9]
        )

    def top_error(x):
        return float(
            np.mean(
                [
                    np.abs(u - v)[np.argsort(-np.abs(v))[:TOP]].mean()
                    for u, v in zip(x, B, strict=True)
                ]
            )
        )

    base = rows(A, B)
    head = f"\n{'rank':>5} {'agree':>7} {'gain':>8} {'95% CI':>19}"
    print(head + f" {'spear':>7} {'|lfc|':>7} {'topErr':>8}")
    print(
        f"{'raw':>5} {base.mean():7.4f} {0.0:+8.4f} {'':>19} "
        f"{np.mean([spearmanr(u, v).statistic for u, v in zip(A, B, strict=True)]):7.4f} "
        f"{np.abs(A).mean():7.5f} {top_error(A):8.5f}"
    )
    for k in (int(v) for v in args.ranks.split(",")):
        d = leave_one_out(A, k, args.folds)
        r = rows(d, B)
        gain = r - base[: len(r)]
        boot = np.random.default_rng(0).choice(gain, (2000, len(gain))).mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        star = " *" if lo > 0 else ""
        print(
            f"{k:5d} {r.mean():7.4f} {gain.mean():+8.4f}   [{lo:+.4f}, {hi:+.4f}] "
            f"{np.mean([spearmanr(u, v).statistic for u, v in zip(d, B, strict=True)]):7.4f} "
            f"{np.abs(d).mean():7.5f} {top_error(d):8.5f}{star}"
        )


if __name__ == "__main__":
    main()
