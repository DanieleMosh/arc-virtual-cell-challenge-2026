"""Review scored predictions the same way every time, whatever produced them.

Reads what `make score` leaves behind for each candidate — `scored.csv` (the six metrics on
the leaderboard's scale) and `run/results.csv` (every metric per target) — and turns them
into numbers a reader can weigh:

- each score with a **bootstrap confidence interval over targets** (the targets are the
  units of evidence; a mean without its spread says little with 45 of them);
- a **paired comparison** against a baseline on the same targets — mean difference, its
  interval, and the share of targets on which the candidate wins — since two predictions
  scored on the same targets are paired, and paired differences are far tighter than two
  separate intervals;
- an optional leaderboard entry alongside, on the same scale.

The leaderboard scale is affine in each metric's mean raw value (0 = mean-response
baseline, 1 = replicate); with two or more candidates that map is solved exactly from the
scored files, so per-target raw values can be put on the scale and resampled.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = {
    "pds_cosine": "pds",
    "expr_mse_unbiased_capped_norm": "mse",
    "de_wilcoxon_direction_fidelity_yield_raw": "fid",
    "de_wilcoxon_direction_reach_raw": "reach",
    "de_wilcoxon_sig_jaccard": "jac",
    "de_wilcoxon_lfc_nmae": "nmae",
}
OVERALL = "avg_score"
# scored-scale metrics whose per-target raw value is filed under another name
RAW = {"expr_mse_unbiased_capped_norm": "expr_mse_unbiased_capped"}
BOOTSTRAPS = 2000


@dataclass(frozen=True)
class Scored:
    name: str
    scaled: pd.Series  # metric -> leaderboard-scale score (from_replicate), incl. OVERALL
    per_target: pd.DataFrame  # targets x metrics, raw values (NaN where gated out)


def load(round_dir: Path | str, name: str) -> Scored:
    root = Path(round_dir) / f"{name}.scores"
    scored = pd.read_csv(root / "scored.csv").set_index("metric")["from_replicate"]
    per_target = (
        pd.read_csv(root / "run" / "results.csv")
        .pivot(index="perturbation", columns="metric", values="value")
        .reindex(columns=[RAW.get(m, m) for m in METRICS])
        .set_axis(list(METRICS), axis=1)
    )
    return Scored(name, scored.astype(float), per_target)


def scale_maps(candidates: list[Scored]) -> dict[str, tuple[float, float]]:
    """metric -> (slope, intercept) with scaled = slope * mean_raw + intercept.

    Solved from the candidates themselves (two with different raw means suffice); a metric
    that cannot be solved maps to NaN and is reported without intervals.
    """
    maps = {}
    for metric in METRICS:
        u = np.array([c.per_target[metric].mean() for c in candidates])
        s = np.array([c.scaled.get(metric, np.nan) for c in candidates])
        ok = np.isfinite(u) & np.isfinite(s)
        if ok.sum() >= 2 and np.ptp(u[ok]) > 1e-9:
            slope, intercept = np.polyfit(u[ok], s[ok], 1)
            maps[metric] = (float(slope), float(intercept))
        else:
            maps[metric] = (np.nan, np.nan)
    return maps


def on_scale(scored: Scored, maps: dict) -> pd.DataFrame:
    """Per-target values on the leaderboard scale (higher is better for every metric)."""
    out = scored.per_target.copy()
    for metric, (slope, intercept) in maps.items():
        out[metric] = slope * out[metric] + intercept
    return out


def bootstrap_mean(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    """(mean, low, high): the mean and its 95% percentile bootstrap interval over targets."""
    v = values[np.isfinite(values)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    draws = rng.choice(v, size=(BOOTSTRAPS, len(v)), replace=True).mean(1)
    return float(v.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def summarize(candidates: list[Scored], baseline: str, seed: int = 0) -> pd.DataFrame:
    """One row per (candidate, metric): score, interval, paired difference to the baseline."""
    maps = scale_maps(candidates)
    scaled = {c.name: on_scale(c, maps) for c in candidates}
    base = scaled[baseline]
    rng = np.random.default_rng(seed)
    rows = []
    for c in candidates:
        table = scaled[c.name]
        for metric, short in METRICS.items():
            mean, lo, hi = bootstrap_mean(table[metric].to_numpy(), rng)
            paired = (table[metric] - base[metric]).dropna()
            d_mean, d_lo, d_hi = bootstrap_mean(paired.to_numpy(), rng)
            wins = float((paired > 0).mean()) if len(paired) else np.nan
            rows.append(
                dict(
                    candidate=c.name,
                    metric=short,
                    score=c.scaled.get(metric, np.nan),
                    lo=lo,
                    hi=hi,
                    n=int(table[metric].notna().sum()),
                    delta=d_mean,
                    delta_lo=d_lo,
                    delta_hi=d_hi,
                    wins=wins,
                )
            )
        rows.append(dict(candidate=c.name, metric="overall", score=c.scaled.get(OVERALL, np.nan)))
    return pd.DataFrame(rows)


def markdown(summary: pd.DataFrame, baseline: str, entry: dict | None = None) -> str:
    """The table to paste into a PR: scores with intervals, and paired gains over the baseline."""
    metrics = [*METRICS.values(), "overall"]
    lines = ["| candidate | " + " | ".join(metrics) + " |", "|---|" + "---|" * len(metrics)]
    for name, group in summary.groupby("candidate", sort=False):
        cells = []
        for m in metrics:
            r = group[group.metric == m].iloc[0]
            ci = f" [{r.lo:+.2f}, {r.hi:+.2f}]" if m != "overall" and np.isfinite(r.lo) else ""
            cells.append(f"{r.score:+.3f}{ci}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    if entry:
        cells = [f"{entry[f'score_{m}']:+.3f}" for m in METRICS.values()]
        cells.append(f"{entry['score_avg']:+.3f} (rank {entry.get('rank', '?')})")
        lines.append(f"| leaderboard `{entry.get('model_name', '')}` | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"Paired against `{baseline}` on the same targets "
        "(mean gain [95% CI], share of targets won):",
        "",
        "| candidate | " + " | ".join(METRICS.values()) + " |",
        "|---|" + "---|" * len(METRICS),
    ]
    for name, group in summary.groupby("candidate", sort=False):
        if name == baseline:
            continue
        cells = []
        for m in METRICS.values():
            r = group[group.metric == m].iloc[0]
            cells.append(
                "—"
                if not np.isfinite(r.delta)
                else f"{r.delta:+.2f} [{r.delta_lo:+.2f}, {r.delta_hi:+.2f}] {100 * r.wins:.0f}%"
            )
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    n = int(summary.n.dropna().max()) if "n" in summary else 0
    lines.append("")
    lines.append(
        f"Scale: 0 = the context's mean-response baseline, 1 = a replicate. Intervals: percentile "
        f"bootstrap over the {n} scored targets ({BOOTSTRAPS} resamples); they reflect target-to-"
        "target variability, not training seeds."
    )
    return "\n".join(lines)
