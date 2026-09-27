"""Validate and package a prediction into a .vcc with `vcc prep`, for any round.

Usage: uv run scripts/prep.py PRED.h5ad --data data/<round> [-o PRED.vcc] [--dry-run]

`vcc prep` checks the contexts and gene count it is told, and defaults to the validation
round's; this passes the round's own (`Bundle.prep_args`), read from the bundle the prediction
was built from.
"""

import argparse
import subprocess
from pathlib import Path

from vcc26.bundle import Bundle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pred", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("-o", "--output", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="validate only, write nothing")
    args = parser.parse_args()

    bundle = Bundle.load(args.data)
    cmd = ["vcc", "prep", str(args.pred), "-g", str(args.data / "gene_names.csv")]
    cmd += ["--perts", str(args.data / "pert_counts.csv"), *bundle.prep_args()]
    if args.dry_run:
        cmd.append("--dry-run")
    else:
        cmd += ["-o", str(args.output or args.pred.with_suffix(".vcc")), "-f"]
    print("+", " ".join(cmd), flush=True)
    raise SystemExit(subprocess.run(cmd).returncode)


if __name__ == "__main__":
    main()
