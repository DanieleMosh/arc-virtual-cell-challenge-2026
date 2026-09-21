"""Review scored predictions: a figure for the PR and the markdown table to go with it.

Usage: uv run --extra train scripts/review.py ROUND NAME [NAME ...] [--baseline NAME]
           [--entry ENTRY_ID | --entry-json FILE] [--run RUN_DIR] [-o docs/results/SLUG.png]

ROUND is a holdout round (`predictions/ROUND/NAME.scores/` from `make score`). The first
NAME is the baseline for the paired comparison unless `--baseline` says otherwise (use
`control`: it is what every model must beat). `--entry` adds the leaderboard entry's scores
(`vcc --json status`); `--run` adds the training curves. Prints the markdown to paste.
"""

import argparse
import json
import subprocess
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from vcc26.review import METRICS, load, markdown, summarize  # noqa: E402


def entry_scores(entry: str | None, path: Path | None) -> dict | None:
    if path:
        return json.loads(path.read_text())
    if entry:
        out = subprocess.run(["vcc", "--json", "status", entry], capture_output=True, text=True)
        return json.loads(out.stdout) if out.returncode == 0 else None
    return None


def plot(summary: pd.DataFrame, baseline: str, entry: dict | None, run: Path | None, title: str):
    metrics = list(METRICS.values())
    names = list(dict.fromkeys(summary.candidate))
    n_panels = 3 if run else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 4.2))
    x = range(len(metrics) + 1)

    ax = axes[0]  # scores on the leaderboard scale, with intervals over targets
    for i, name in enumerate(names):
        g = summary[summary.candidate == name].set_index("metric")
        y = [g.loc[m, "score"] for m in metrics] + [g.loc["overall", "score"]]
        # A ratio-of-sums metric (mse) is scored on the pooled panel, its interval comes from
        # per-target values: the score can sit outside it, and a bar cannot be negative.
        err = [
            [max(g.loc[m, "score"] - g.loc[m, "lo"], 0) for m in metrics] + [0],
            [max(g.loc[m, "hi"] - g.loc[m, "score"], 0) for m in metrics] + [0],
        ]
        off = (i - (len(names) - 1) / 2) * 0.8 / max(len(names), 1)
        ax.errorbar([k + off for k in x], y, yerr=err, fmt="o", ms=4, capsize=2, label=name)
    if entry:
        y = [entry[f"score_{m}"] for m in metrics] + [entry["score_avg"]]
        ax.scatter(list(x), y, marker="*", s=110, color="black", zorder=5, label="leaderboard")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(list(x), metrics + ["overall"])
    ax.set_ylabel("score (0 = mean response, 1 = replicate)")
    ax.set_title("scores, 95% bootstrap CI over targets")
    ax.legend(fontsize=8)

    ax = axes[1]  # paired gains over the baseline
    for i, name in enumerate(n for n in names if n != baseline):
        g = summary[summary.candidate == name].set_index("metric")
        y = [g.loc[m, "delta"] for m in metrics]
        err = [[y[k] - g.loc[m, "delta_lo"] for k, m in enumerate(metrics)],
               [g.loc[m, "delta_hi"] - y[k] for k, m in enumerate(metrics)]]  # fmt: skip
        off = (i - (len(names) - 2) / 2) * 0.8 / max(len(names) - 1, 1)
        ax.errorbar(
            [k + off for k in range(len(metrics))],
            y,
            yerr=err,
            fmt="s",
            ms=4,
            capsize=2,
            label=name,
        )
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(range(len(metrics)), metrics)
    ax.set_ylabel(f"gain over {baseline}, same targets")
    ax.set_title("paired difference, 95% bootstrap CI")
    ax.legend(fontsize=8)

    if run:  # training curves
        ax = axes[2]
        files = sorted(Path(run).glob("**/metrics.csv"))
        df = pd.read_csv(files[-1]) if files else pd.DataFrame()
        for col in ("train_loss", "val_loss"):
            if col in df:  # the training loss as its rolling mean, as in `make plot`
                s = df[["step", col]].dropna().groupby("step").mean()[col]
                if col == "train_loss" and len(s) > 40:
                    s = s.rolling(20, min_periods=1).mean()
                ax.plot(s.index, s.to_numpy(), label=col, lw=1)
        ax.set(xlabel="step", title=f"training: {Path(run).name}")
        if "val_pearson" in df:
            twin = ax.twinx()
            s = df[["step", "val_pearson"]].dropna().groupby("step").mean()
            twin.plot(s, color="C3", lw=1, label="val_pearson")
            twin.set_ylabel("val_pearson", color="C3")
        ax.legend(fontsize=8, loc="lower left")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("round")
    parser.add_argument("names", nargs="+")
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--entry", default=None)
    parser.add_argument("--entry-json", type=Path, default=None)
    parser.add_argument("--run", type=Path, default=None)
    parser.add_argument("-o", "--output", type=Path, default=None)
    args = parser.parse_args()

    baseline = args.baseline or args.names[0]
    candidates = [load(Path("predictions") / args.round, n) for n in args.names]
    summary = summarize(candidates, baseline)
    entry = entry_scores(args.entry, args.entry_json)
    out = args.output or Path("docs/results") / f"{args.round}--{args.names[-1]}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plot(summary, baseline, entry, args.run, args.round).savefig(out, dpi=130)
    print(markdown(summary, baseline, entry))
    print(f"\n![{out.stem}](https://github.com/<owner>/<repo>/blob/<branch>/{out}?raw=true)")


if __name__ == "__main__":
    main()
