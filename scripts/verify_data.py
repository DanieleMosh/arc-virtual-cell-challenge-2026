"""Sanity-check a downloaded challenge controls bundle (validation or final round).

Usage: uv run scripts/verify_data.py [bundle_dir]
"""

import sys

import numpy as np

from vcc26.bundle import Bundle

N_GENES = 18_533
N_CONTROL_CELLS = 18_400
N_PERTS = 300
N_CONTEXTS = 3


def main() -> int:
    bundle = Bundle.load(sys.argv[1] if len(sys.argv) > 1 else "data/validation")
    failures = []

    def check(ok: bool, msg: str) -> None:
        print(f"  {'ok' if ok else 'FAIL'}: {msg}")
        if not ok:
            failures.append(msg)

    print(bundle.root)
    check(len(bundle.genes) == N_GENES, f"{len(bundle.genes)} genes")
    check(len(bundle.perts) == N_PERTS, f"{len(bundle.perts)} perturbations")
    check(len(bundle.contexts) == N_CONTEXTS, f"contexts {bundle.contexts}")

    for context in bundle.contexts:
        adata = bundle.load_controls(context)
        x = adata.X.data if hasattr(adata.X, "data") else np.asarray(adata.X)
        n_guides = adata.obs["ntc_id"].nunique()
        print(f"context_{context}: {adata.shape[0]} x {adata.shape[1]}, {n_guides} NTC guides")
        check(adata.shape == (N_CONTROL_CELLS, N_GENES), "shape")
        check((adata.obs["target_gene"] == "non-targeting").all(), "all cells non-targeting")
        check(x.min() >= 0 and np.array_equal(x, np.round(x)), "raw non-negative integer counts")

    print(f"\n{len(failures)} check(s) failed" if failures else "\nAll checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
