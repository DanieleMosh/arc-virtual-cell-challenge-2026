"""Map a round's targets into a known cell line: a context of mapped responses for the predictor.

Usage: uv run scripts/build_line_map.py --table models/pseudobulk/all.npz --screen SCREEN
           --sources K562_gwps_raw_bulk_01 HCT116_orion_bulk_01 HEK293T_orion_bulk_01
           --targets data/validation/pert_counts.csv --name jurkat_mapped -o mapped.npz

SCREEN is the line's own published screen: a raw single-cell `.h5ad` (Nadig et al. 2025's
`*_raw_singlecell_01.h5ad`) or a one-context table `.npz` built from one. The map (see
`vcc26.linemap`) is fit on the screen's targets — never on a target it is asked to predict —
and the output is a one-context table holding the mapped responses of `--targets`, which
`predict.py --measured` takes like any measured table.
"""

import argparse
from pathlib import Path

import pandas as pd

from vcc26.linemap import mapped_context
from vcc26.pseudobulk import PseudobulkTable, from_singlecell


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--screen", type=Path, required=True)
    parser.add_argument("--sources", nargs="+", required=True)
    parser.add_argument("--targets", type=Path, required=True, help="a pert_counts.csv")
    parser.add_argument("--name", default="line_mapped")
    parser.add_argument("--components", type=int, default=50)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()

    table = PseudobulkTable.load(args.table)
    if args.screen.suffix == ".npz":
        screen = PseudobulkTable.load(args.screen)
    else:
        screen = PseudobulkTable.concat(
            [from_singlecell(args.screen, table.genes, args.screen.stem)]
        )
    targets = pd.read_csv(args.targets)["target_gene"].astype(str).tolist()
    mapped, model = mapped_context(
        table, screen, args.sources, targets, args.name, k=args.components
    )
    PseudobulkTable.concat([mapped]).save(args.output)
    print(
        f"{args.output}: {len(mapped.targets)}/{len(targets)} targets mapped on "
        f"{int(model.genes.sum())} genes; weight on the measured mean {model.weight:.2f}, "
        f"{len(model.components)} components"
    )


if __name__ == "__main__":
    main()
