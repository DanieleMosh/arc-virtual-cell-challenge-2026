"""Print what a `cell-eval2 run` output directory holds.

Usage: uv run scripts/show_scores.py OUT_DIR
"""

import sys
from pathlib import Path

import pandas as pd


def main() -> None:
    out = Path(sys.argv[1])
    files = sorted(p for p in out.rglob("*") if p.suffix in {".csv", ".json"})
    if not files:
        print(f"{out}: no csv/json results")
        return
    with pd.option_context("display.max_rows", 200, "display.width", 160):
        for path in files:
            print(f"\n== {path.relative_to(out)}")
            if path.suffix == ".csv":
                print(pd.read_csv(path).to_string(index=False))
            else:
                print(path.read_text())


if __name__ == "__main__":
    main()
