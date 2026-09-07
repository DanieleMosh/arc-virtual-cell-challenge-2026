"""Score a prediction on a holdout bundle with cell-eval2, on the leaderboard's scale.

cell-eval2's competition scale is a "real bundle": the mean-response baseline (0) and the
replicate anchor (1) of one reference, built once per holdout into `<data>/real-bundle/`.
The scorer also wants the prediction to carry the control cells it is compared against,
which a submission must not, so the bundle's controls are appended for scoring only.
"""

import subprocess
from pathlib import Path

import anndata as ad
import pandas as pd

from vcc26.bundle import Bundle

PRESET = ["--preset", "vcc2026", "--pert-col", "target_gene", "--control", "non-targeting"]
COUNTS = ["--input-type", "counts"]


def run(*args: str | Path) -> None:
    cmd = ["cell-eval2", *map(str, args)]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def real_bundle(data: Path) -> Path:
    """Build (once) the baseline arm and the anchor of this holdout's reference."""
    bundle = data / "real-bundle"
    if (bundle / "manifest.json").exists():
        return bundle
    real, baseline = data / "real.h5ad", data / "baseline" / "pred.h5ad"
    if not baseline.exists():  # ~15 min on 45 targets
        run(
            "baseline",
            "-ar",
            real,
            *PRESET,
            *COUNTS,
            "-o",
            baseline.parent,
            "--save-pred",
            baseline,
        )
    run("prep-real-bundle", "--real", real, "--baseline", baseline, "-o", bundle, *PRESET, *COUNTS)
    return bundle


def with_controls(pred: Path, bundle: Bundle, out: Path) -> Path:
    """The prediction plus the bundle's control cells, as the scorer wants it."""
    controls = [bundle.load_controls(c) for c in bundle.contexts]
    for c, adata in zip(bundle.contexts, controls, strict=True):
        adata.obs = pd.DataFrame(
            {"target_gene": "non-targeting", "context": c}, index=adata.obs_names
        )
    merged = ad.concat([ad.read_h5ad(pred), *controls], join="inner")
    merged.obs_names_make_unique()
    merged.write_h5ad(out)
    return out


def score(pred: Path, data: Path, out: Path) -> pd.DataFrame:
    """Run cell-eval2 on `pred` against `data/real.h5ad`; returns the scored table."""
    out.mkdir(parents=True, exist_ok=True)
    scale = real_bundle(data)
    scored = with_controls(pred, Bundle.load(data), out / "pred+controls.h5ad")
    run("run", "-ap", scored, "-ar", data / "real.h5ad", *PRESET, *COUNTS, "-o", out / "run")
    aggs = sorted((out / "run").glob("*agg*.csv"))
    if len(aggs) != 1:
        raise SystemExit(f"expected one agg csv under {out / 'run'}, found {aggs}")
    run("score", "--user-agg", aggs[0], "--real-bundle", scale, "-o", out / "scored.csv")
    scored.unlink()
    return pd.read_csv(out / "scored.csv")
