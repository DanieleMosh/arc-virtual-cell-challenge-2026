"""Plot the training curves of a STATE run from its Lightning CSV log.

Usage: uv run --extra train scripts/plot_metrics.py RUN_DIR [-o OUT.png]
"""

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PANELS = {  # title -> (columns, log scale)
    "loss": (["train_loss", "val_loss"], True),
    "validation Pearson beyond the mean response": (["val_pearson"], False),
    "throughput (batches/s)": (["batches_per_second"], False),
    "temperature (°C)": (["cpu_temp_c", "gpu_temp_c"], False),
}


def load_metrics(run_dir: Path) -> pd.DataFrame:
    files = sorted(run_dir.glob("**/metrics.csv"))
    if not files:
        raise FileNotFoundError(f"no metrics.csv under {run_dir}")
    return pd.read_csv(files[-1])


def series(df: pd.DataFrame, col: str, smooth: int) -> pd.DataFrame:
    s = df[["step", col]].dropna().groupby("step").mean()
    return s.rolling(smooth, min_periods=1).mean() if len(s) > 10 * smooth else s


def plot(df: pd.DataFrame, title: str, smooth: int) -> plt.Figure:
    panels = {k: v for k, v in PANELS.items() if any(c in df for c in v[0])}
    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 4), squeeze=False)
    for ax, (name, (cols, log)) in zip(axes[0], panels.items(), strict=True):
        for col in cols:
            if col in df:
                ax.plot(series(df, col, smooth), label=col, lw=1.2)
        ax.set(title=name, xlabel="step", yscale="log" if log else "linear")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--smooth", type=int, default=50, help="rolling window in logged steps")
    args = parser.parse_args()

    out = args.output or Path("docs/training") / f"{args.run_dir.name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plot(load_metrics(args.run_dir), args.run_dir.name, args.smooth).savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main()
