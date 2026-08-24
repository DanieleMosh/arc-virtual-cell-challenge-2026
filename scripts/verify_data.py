"""Sanity-check a downloaded challenge controls bundle (validation or final round).

Usage: uv run scripts/verify_data.py [bundle_dir]
"""

import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

N_GENES = 18_533
N_CONTROL_CELLS = 18_400
N_PERTS = 300
N_CONTEXTS = 3


def fail(msg: str) -> None:
    print(f"  FAIL: {msg}")
    fail.count += 1


fail.count = 0


def check_context(path: Path, genes: list[str]) -> None:
    print(f"{path.name}:")
    adata = ad.read_h5ad(path)
    if adata.shape != (N_CONTROL_CELLS, N_GENES):
        fail(f"shape {adata.shape}, expected ({N_CONTROL_CELLS}, {N_GENES})")
    if list(adata.var_names) != genes:
        fail("var_names do not match gene_names.csv order")
    if not (adata.obs["target_gene"] == "non-targeting").all():
        fail("found rows with target_gene != 'non-targeting'")
    x = adata.X.data if hasattr(adata.X, "data") else np.asarray(adata.X)
    if x.min() < 0 or np.any(x != np.round(x)):
        fail("X is not non-negative raw integer counts")
    n_guides = adata.obs["ntc_id"].nunique()
    print(f"  {adata.n_obs} cells x {adata.n_vars} genes, {n_guides} NTC guides — ok")


def main() -> int:
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/validation")

    genes = pd.read_csv(data_dir / "gene_names.csv", header=None)[0].tolist()
    print(f"gene_names.csv: {len(genes)} genes" + ("" if len(genes) == N_GENES else " FAIL"))
    if len(genes) != N_GENES:
        fail.count += 1

    perts = pd.read_csv(data_dir / "pert_counts.csv")
    perts_ok = "" if len(perts) == N_PERTS else " FAIL"
    print(f"pert_counts.csv: {len(perts)} perturbations{perts_ok}")
    if len(perts) != N_PERTS:
        fail.count += 1

    # Discover contexts (A/B/C in validation, D/E/F in the final round)
    context_files = sorted(data_dir.glob("context_*.h5ad"))
    if len(context_files) != N_CONTEXTS:
        fail(f"found {len(context_files)} context_*.h5ad files, expected {N_CONTEXTS}")
    for path in context_files:
        check_context(path, genes)

    if fail.count:
        print(f"\n{fail.count} check(s) failed")
        return 1
    print("\nAll checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
