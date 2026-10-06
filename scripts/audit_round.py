"""Pre-flight audit of a round before anything is packaged.

Usage: uv run scripts/audit_round.py --data data/final --run models/runs/NAME \
           [--measured TABLE.npz] [--scale 4] [--fallback model|generic] [--checkpoint F]

The final round gives no leaderboard feedback, so a coverage or axis bug is invisible from a
score. This loads the actual bundle, run directory and measured table and reports what the
prediction would really be made of: which branch of `Predictor.response` each target takes,
how much of the control-cell expression sits on bundle genes the model's axis lacks (those
genes keep their control value, silently), and whether a sample of targets emits a non-zero,
finite, unclipped response. Exits non-zero if a threshold is violated — nothing gets packaged
until it exits 0.
"""

import argparse
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from vcc26.bundle import Bundle
from vcc26.counts import MAX_ABS_LFC, rates
from vcc26.predictor import Predictor
from vcc26.pseudobulk import TARGET_SUM, PseudobulkTable

MASS_LIMIT = 0.05  # control expression allowed on genes the model axis lacks
CLIP_LIMIT = 0.02  # genes a response may rail at MAX_ABS_LFC
MIN_MEASURED = 0.80  # targets that must take the measured lookup
SAMPLE = 8


def expression_mass(bundle: Bundle, off_axis: list[str]) -> tuple[float, list[tuple[str, float]]]:
    """Share of control counts carried by `off_axis` genes, and the heaviest of them.

    Each context is normalised to its own total before averaging, so one deep context cannot
    mask another's loss. Sparse sums only — a round's controls are ~18,400 cells per context.
    """
    index = {g: i for i, g in enumerate(bundle.genes)}
    cols = np.array([index[g] for g in off_axis if g in index], dtype=int)
    shares = np.zeros(len(bundle.genes))
    for context in bundle.contexts:
        totals = np.asarray(sp.csr_matrix(bundle.load_controls(context).X).sum(0)).ravel()
        shares += totals / max(totals.sum(), 1.0)
    shares /= max(len(bundle.contexts), 1)
    if not len(cols):
        return 0.0, []
    heaviest = sorted(((bundle.genes[c], shares[c]) for c in cols), key=lambda kv: -kv[1])
    return float(shares[cols].sum()), heaviest[:5]


def sample_responses(pred: Predictor, targets: list[str], bundle: Bundle, seed: int = 0) -> list:
    """Per sampled target: its branch, response size, finiteness and clipped fraction."""
    report = pred.audit(targets)
    branch = {t: "measured" for t in report["measured"]}
    branch |= {t: "model" for t in report["model"]} | {t: "generic" for t in report["generic"]}
    rng = np.random.default_rng(seed)
    pick = [targets[i] for i in rng.permutation(len(targets))[:SAMPLE]] if targets else []
    controls = sp.csr_matrix(bundle.load_controls(bundle.contexts[0]).X)
    totals = np.asarray(controls.sum(0)).ravel()
    total = max(totals.sum(), 1.0)
    index = {g: i for i, g in enumerate(bundle.genes)}
    out = []
    for t in sorted(pick):
        on_target = totals[index[t]] if t in index else 0.0
        response = pred.response(t, float(np.log1p(TARGET_SUM * on_target / total)))
        rail = rates(response, pred.scale)
        clipped = float(np.mean(np.abs(np.log(np.maximum(rail, 1e-300))) >= MAX_ABS_LFC - 1e-9))
        out.append(
            {
                "target": t,
                "branch": branch.get(t, "?"),
                "nonzero": int(np.count_nonzero(response[pred.present])),
                "max": float(np.abs(response).max()) if len(response) else 0.0,
                "finite": bool(np.isfinite(response).all()),
                "clipped": clipped,
            }
        )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/validation"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--measured", type=Path, default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--fallback", choices=("model", "generic"), default="model")
    parser.add_argument("--mass-limit", type=float, default=MASS_LIMIT)
    parser.add_argument("--clip-limit", type=float, default=CLIP_LIMIT)
    parser.add_argument("--min-measured", type=float, default=MIN_MEASURED)
    args = parser.parse_args(argv)

    failures: list[str] = []

    def check(ok: bool, msg: str) -> None:
        print(f"  {'ok' if ok else 'FAIL'}: {msg}")
        if not ok:
            failures.append(msg)

    bundle = Bundle.load(args.data)
    measured = PseudobulkTable.load(args.measured) if args.measured else None
    pred = Predictor(
        args.run,
        bundle.genes,
        args.scale,
        measured,
        args.checkpoint,
        fallback=args.fallback,
    )
    targets = [t for t in bundle.perts if t != "non-targeting"]
    print(f"{args.data}: {len(targets)} targets, {len(bundle.genes)} genes, {bundle.contexts}")
    print(f"{args.run}: fallback={args.fallback}, scale={args.scale}\n")

    report = pred.audit(targets)
    print(f"targets ({len(targets)})")
    for name in ("measured", "model", "generic"):
        print(f"  {name:9s}: {len(report[name])}")
    for name in ("model", "generic"):
        if report[name]:
            print(f"    {name}: {' '.join(sorted(report[name])[:20])}")
    if report["embeddable"]:
        print(f"    of the generic, {len(report['embeddable'])} have an embedding")
    counted = sum(len(report[k]) for k in ("measured", "model", "generic"))
    check(counted == len(targets), f"every target resolves to a branch ({counted}/{len(targets)})")
    share = len(report["measured"]) / max(len(targets), 1)
    check(share >= args.min_measured, f"measured coverage {share:.1%} >= {args.min_measured:.0%}")

    print("\ngene axis")
    print(f"  on both axes               : {report['on_axis']:,}")
    print(f"  bundle genes off the model : {len(report['off_axis']):,}")
    mass, heaviest = expression_mass(bundle, report["off_axis"])
    if heaviest:
        print("    heaviest: " + "  ".join(f"{g} {m:.2%}" for g, m in heaviest))
    check(mass <= args.mass_limit, f"off-axis expression mass {mass:.2%} <= {args.mass_limit:.2%}")
    check(report["on_axis"] > 0, f"{report['on_axis']:,} genes can carry a response")

    print(f"\nemitted response ({SAMPLE} sampled targets, scale={args.scale})")
    rows = sample_responses(pred, targets, bundle)
    print(f"  {'target':16s} {'branch':9s} {'nonzero':>8s} {'max|lfc|':>9s} {'clipped':>9s}")
    for r in rows:
        print(
            f"  {r['target'][:16]:16s} {r['branch']:9s} {r['nonzero']:8d} "
            f"{r['max']:9.3f} {r['clipped']:8.2%}"
        )
    check(all(r["nonzero"] for r in rows), "no sampled target emits an all-zero response")
    check(all(r["finite"] for r in rows), "every sampled response is finite")
    worst = max((r["clipped"] for r in rows), default=0.0)
    check(worst <= args.clip_limit, f"clipped {worst:.2%} <= {args.clip_limit:.2%} at MAX_ABS_LFC")

    print(f"\n{len(failures)} check(s) failed" if failures else "\nAll checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
