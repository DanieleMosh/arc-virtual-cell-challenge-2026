"""Plot a training run from its Lightning CSV log — any model, any metric names.

Usage: uv run --extra train scripts/plot_metrics.py RUN_DIR [-o docs/training/RUN.png]

Panels: the loss (train and validation, log scale), then one panel per validation metric
the model logged (`val_<name>`: Pearson, R2, ...), then run health (throughput, temperature)
when present. Prints a one-line markdown summary for the PR: final losses, the best value
and step of each validation metric.
"""

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HEALTH = {  # title -> columns, shown when logged
    "throughput (batches/s)": ["batches_per_second"],
    "temperature (°C)": ["cpu_temp_c", "gpu_temp_c"],
}


def load_metrics(run_dir: Path) -> pd.DataFrame:
    files = sorted(run_dir.glob("**/metrics.csv"))
    if not files:
        raise FileNotFoundError(f"no metrics.csv under {run_dir}")
    return pd.read_csv(files[-1])


def series(df: pd.DataFrame, col: str, smooth: int = 1) -> pd.Series:
    """`col` by step; the training loss is a rolling mean when it is logged often enough."""
    s = df[["step", col]].dropna().groupby("step").mean()[col]
    return s.rolling(smooth, min_periods=1).mean() if len(s) > 2 * smooth else s


def val_metrics(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("val_") and c != "val_loss"]


def plot(df: pd.DataFrame, title: str, smooth: int) -> plt.Figure:
    panels = [("loss", ["train_loss", "val_loss"])]
    panels += [(m, [m]) for m in val_metrics(df)]
    panels += [(k, v) for k, v in HEALTH.items() if any(c in df for c in v)]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4), squeeze=False)
    for ax, (name, cols) in zip(axes[0], panels, strict=True):
        drawn = []
        for col in cols:
            if col in df:
                if col == "train_loss":  # per-batch values behind their rolling mean
                    raw = series(df, col)
                    ax.plot(raw.index, raw.to_numpy(), color="C0", lw=0.5, alpha=0.12)
                s = series(df, col, smooth if col == "train_loss" else 1)
                ax.plot(s.index, s.to_numpy(), label=col, lw=1.2)
                drawn.append(s)
                if col.startswith("val_") and col != "val_loss":  # mark the best epoch
                    ax.axvline(s.idxmax(), color="grey", lw=0.8, ls="--")
        if name == "loss" and drawn:  # zoom on the smoothed curves; the batch trace is clipped
            lo, hi = min(s.min() for s in drawn), max(s.max() for s in drawn)
            ax.set_ylim(lo - 0.15 * (hi - lo), hi + 0.15 * (hi - lo))
        ax.set(title=name, xlabel="step")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def summary(df: pd.DataFrame, smooth: int) -> str:
    parts = []
    for col in ("train_loss", "val_loss"):
        if col in df:
            final = series(df, col, smooth if col == "train_loss" else 1).iloc[-1]
            parts.append(f"final {col} {final:.4g}")
    for m in val_metrics(df):
        s = df[["step", m]].dropna()
        parts.append(f"best {m} {s[m].max():.4f} at step {int(s.loc[s[m].idxmax(), 'step'])}")
    steps = int(df["step"].max()) if "step" in df else 0
    return f"{steps} steps; " + "; ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--smooth", type=int, default=20, help="rolling window in logged steps")
    args = parser.parse_args()

    df = load_metrics(args.run_dir)
    out = args.output or Path("docs/training") / f"{args.run_dir.name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plot(df, args.run_dir.name, args.smooth).savefig(out, dpi=130)
    print(
        f"`{args.run_dir.name}`: {summary(df, args.smooth)}\n\n"
        f"![{out.stem}](https://github.com/<owner>/<repo>/blob/<branch>/{out}?raw=true)"
    )


if __name__ == "__main__":
    main()
