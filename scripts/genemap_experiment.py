"""Per-gene cross-context mapping of fold changes, judged leave-one-context-out on the table.

For every ordered pair of training contexts (source s, destination d) and every target both
perturbed, each gene gives one point (lfc_s, lfc_d). Genes are binned by the destination's and
the source's control expression (log1p cp10k); each bin gets a least-squares slope `a` and
intercept `b`, so the mapped response is `a[bin] * lfc_s + b[bin]` where the bin is read from
the held-out context's controls (all we have for a round context) and the source's. The
baseline is the identity (a=1, b=0), which is what the submission lookup does.

Usage: uv run scripts/genemap_experiment.py TABLE.npz [--dst ctx,ctx] [--max-targets N] [--leaky]
"""

import argparse
import sys
import time

import numpy as np

EPS = 1.0
MAX_ABS = 8.0
EDGES = np.array([0.05, 0.15, 0.3, 0.6, 1.0, 1.6, 2.5, 4.0])  # on log1p(cp10k)
NB = len(EDGES) + 1
TARGET_SUM = 1e4


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load(path):
    z = np.load(path, allow_pickle=True)
    t = {k: z[k] for k in z.files}
    t["contexts"] = [str(c) for c in t["contexts"]]
    t["target"] = t["target"].astype(str)
    return t


def fit(lfc, t, train_ctx, max_targets, rng, exclude_target_gene=True):
    """Sufficient statistics per (dst-bin, src-bin): n, Sx, Sy, Sxx, Sxy."""
    nb2 = NB * NB
    stats = np.zeros((5, nb2))
    zb = [np.digitize(np.log1p(t["control"][c]), EDGES) for c in range(len(t["contexts"]))]
    gene_index = {g: i for i, g in enumerate(t["genes"])}
    for d in train_ctx:
        for s in train_ctx:
            if s == d:
                continue
            rd = np.flatnonzero(t["context"] == d)
            rs = np.flatnonzero(t["context"] == s)
            shared, id_, is_ = np.intersect1d(t["target"][rd], t["target"][rs], return_indices=True)
            if len(shared) == 0:
                continue
            if len(shared) > max_targets:
                pick = rng.choice(len(shared), max_targets, replace=False)
                shared, id_, is_ = shared[pick], id_[pick], is_[pick]
            rows_d, rows_s = rd[id_], rs[is_]
            mask = t["measured"][d] & t["measured"][s]
            bins = (zb[d] * NB + zb[s])[mask]
            x = lfc[rows_s][:, mask].astype(np.float64)
            y = lfc[rows_d][:, mask].astype(np.float64)
            w = np.ones_like(x)
            if exclude_target_gene:
                cols = np.array([gene_index.get(g, -1) for g in shared])
                for i, c in enumerate(cols):
                    if c >= 0 and mask[c]:
                        w[i, np.searchsorted(np.flatnonzero(mask), c)] = 0.0
            b = np.broadcast_to(bins, x.shape).ravel()
            stats[0] += np.bincount(b, w.ravel(), nb2)
            stats[1] += np.bincount(b, (w * x).ravel(), nb2)
            stats[2] += np.bincount(b, (w * y).ravel(), nb2)
            stats[3] += np.bincount(b, (w * x * x).ravel(), nb2)
            stats[4] += np.bincount(b, (w * x * y).ravel(), nb2)
            log(f"  pair {t['contexts'][s]:>26} -> {t['contexts'][d]:<22} {len(shared):5d} targets")
    n, sx, sy, sxx, sxy = stats
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sxy - sx * sy / n
        var = sxx - sx * sx / n
        a = np.where((n >= 2000) & (var > 1e-9), cov / var, 1.0)
        b = np.where(n >= 2000, sy / n - a * sx / n, 0.0)
    return a, b, n


def mu(v):
    return np.log1p(5.0 * v)  # cp10k -> log1p cp50k, the scorer's space


def evaluate(lfc, t, d, train_ctx, a, b, max_targets, rng, scales=(1.0, 1.5, 2.0)):
    zb = [np.digitize(np.log1p(t["control"][c]), EDGES) for c in range(len(t["contexts"]))]
    rd = np.flatnonzero(t["context"] == d)
    train_rows = np.isin(t["context"], train_ctx)
    have = np.isin(t["target"][rd], t["target"][train_rows])
    rd = rd[have]
    if len(rd) > max_targets:
        rd = rd[rng.choice(len(rd), max_targets, replace=False)]
    ctrl = t["control"][d].astype(np.float64)
    out = {
        k: {"rho": [], "num": {s: 0.0 for s in scales}, "nmae": {s: 0.0 for s in scales}}
        for k in ("base", "slope", "map", "shape")
    }
    den = 0.0
    den_abs = 0.0
    gene_index = {g: i for i, g in enumerate(t["genes"])}
    for r in rd:
        target = t["target"][r]
        true = lfc[r].astype(np.float64)
        truth_cp = t["mean"][r].astype(np.float64)
        src = np.flatnonzero(train_rows & (t["target"] == target))
        preds = {k: np.zeros(len(ctrl)) for k in ("base", "slope", "map", "shape")}
        weight = np.zeros(len(ctrl))
        for rs in src:
            c = t["context"][rs]
            m = t["measured"][c].astype(np.float64)
            bins = zb[d] * NB + zb[c]
            x = lfc[rs].astype(np.float64)
            preds["base"] += m * x
            preds["slope"] += m * a[bins] * x
            preds["map"] += m * (a[bins] * x + b[bins])
            weight += m
        gi = gene_index.get(target, -1)
        ok = (weight > 0) & t["measured"][d]
        if gi >= 0:
            ok[gi] = False
        den_t = ((mu(ctrl) - mu(truth_cp)) ** 2)[ok].sum()
        den += den_t
        den_abs += np.abs(ctrl - truth_cp)[ok].sum()
        norm = {}
        for k in ("base", "slope", "map"):
            p = np.where(weight > 0, preds[k] / np.maximum(weight, 1), 0.0)
            if gi >= 0:
                p[gi] = 0.0
            norm[k] = p
        # shape: the slope-mapped direction at the baseline's size (L2 over scored genes)
        norm["shape"] = norm["slope"] * (
            np.linalg.norm(norm["base"][ok]) / max(np.linalg.norm(norm["slope"][ok]), 1e-12)
        )
        for k, p in norm.items():
            pe = p[ok] - p[ok].mean()
            te = true[ok] - true[ok].mean()
            out[k]["rho"].append(
                float((pe * te).sum() / max(np.sqrt((pe**2).sum() * (te**2).sum()), 1e-12))
            )
            for s in scales:
                cp = ctrl * np.exp(np.clip(s * p, -MAX_ABS, MAX_ABS))
                cp = cp * (TARGET_SUM / cp.sum())
                out[k]["num"][s] += ((mu(cp) - mu(truth_cp)) ** 2)[ok].sum()
                out[k]["nmae"][s] += np.abs(cp - truth_cp)[ok].sum()
    rows = []
    for k in ("base", "slope", "map", "shape"):
        rho = np.array(out[k]["rho"])
        rows.append(
            (
                k,
                len(rd),
                float(np.median(rho)),
                float(rho.mean()),
                *[out[k]["num"][s] / den for s in scales],
                *[out[k]["nmae"][s] / den_abs for s in scales],
            )
        )
    return rows, scales


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("table")
    ap.add_argument(
        "--dst", default="competition_train,jurkat,hepg2,rpe1_raw_bulk_01,HCT116_orion_bulk_01"
    )
    ap.add_argument("--max-targets", type=int, default=1500, help="per training pair")
    ap.add_argument("--eval-targets", type=int, default=300)
    ap.add_argument(
        "--leaky", action="store_true", help="fit on every context incl. the held-out one"
    )
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    log("loading", args.table)
    t = load(args.table)
    ctx = t["context"]
    log("lfc")
    lfc = np.log((t["mean"] + EPS) / (t["control"][ctx] + EPS)).astype(np.float32)
    all_ctx = list(range(len(t["contexts"])))
    for name in args.dst.split(","):
        d = t["contexts"].index(name)
        train_ctx = all_ctx if args.leaky else [c for c in all_ctx if c != d]
        log(f"== held out: {name}  ({'LEAKY fit' if args.leaky else 'fit on the other contexts'})")
        a, b, n = fit(lfc, t, train_ctx, args.max_targets, rng)
        grid = a.reshape(NB, NB)
        log("slope grid rows=dst expression bin (low->high), cols=src bin:")
        for i in range(NB):
            print("   " + " ".join(f"{v:5.2f}" for v in grid[i]))
        log("intercept grid:")
        for i in range(NB):
            print("   " + " ".join(f"{v:+5.2f}" for v in b.reshape(NB, NB)[i]))
        eval_ctx = [c for c in all_ctx if c != d]
        rows, scales = evaluate(lfc, t, d, eval_ctx, a, b, args.eval_targets, rng)
        hdr = (
            f"{'variant':>6} {'n':>4} {'rho_med':>8} {'rho_mean':>8} "
            + " ".join(f"mse@{s:<4}" for s in scales)
            + "  "
            + " ".join(f"mae@{s:<4}" for s in scales)
        )
        print(hdr)
        for r in rows:
            print(
                f"{r[0]:>6} {r[1]:4d} {r[2]:8.3f} {r[3]:8.3f} "
                + " ".join(f"{v:8.3f}" for v in r[4 : 4 + len(scales)])
                + "  "
                + " ".join(f"{v:8.3f}" for v in r[4 + len(scales) :])
            )
        sys.stdout.flush()


if __name__ == "__main__":
    main()
