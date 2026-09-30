"""Sanity-check a downloaded challenge controls bundle (validation or final round).

Usage: uv run scripts/verify_data.py [bundle_dir]

Expectations come from the bundle's own manifest.json — each round ships its own gene list
and panel — falling back to the validation round's numbers for any field it lacks. A bundle
in data/final must not be the validation panel: the dataset id is the same, so a stale
download is otherwise indistinguishable.
"""

import json
import sys

import numpy as np

from vcc26.bundle import Bundle

# The validation round's shape, for fields a manifest does not carry.
N_GENES = 18_533
N_CONTROL_CELLS = 18_400
N_PERTS = 300
VALIDATION = "val"


def main() -> int:
    bundle = Bundle.load(sys.argv[1] if len(sys.argv) > 1 else "data/validation")
    failures = []

    def check(ok: bool, msg: str) -> None:
        print(f"  {'ok' if ok else 'FAIL'}: {msg}")
        if not ok:
            failures.append(msg)

    path = bundle.root / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    partition = manifest.get("partition")
    print(f"{bundle.root}: partition {partition}, panel {manifest.get('panel_id')}")
    check(bool(manifest), "manifest.json present")
    if bundle.root.name == "final":
        check(partition not in (None, VALIDATION), f"final bundle, partition {partition}")
    check(
        len(bundle.genes) == manifest.get("n_genes", N_GENES),
        f"{len(bundle.genes)} genes (manifest: {manifest.get('n_genes')})",
    )
    check(
        len(bundle.perts) == manifest.get("n_constructs", N_PERTS),
        f"{len(bundle.perts)} perturbations (manifest: {manifest.get('n_constructs')})",
    )
    expected = manifest.get("contexts", bundle.contexts)
    check(bundle.contexts == expected, f"contexts {bundle.contexts} (manifest: {expected})")

    per_context = manifest.get("per_context", {})
    for context in bundle.contexts:
        adata = bundle.load_controls(context)
        x = adata.X.data if hasattr(adata.X, "data") else np.asarray(adata.X)
        n_guides = adata.obs["ntc_id"].nunique()
        n_control = per_context.get(context, {}).get("control_cells", N_CONTROL_CELLS)
        print(f"context_{context}: {adata.shape[0]} x {adata.shape[1]}, {n_guides} NTC guides")
        check(adata.shape == (n_control, len(bundle.genes)), f"shape ({n_control} controls)")
        check((adata.obs["target_gene"] == "non-targeting").all(), "all cells non-targeting")
        check(x.min() >= 0 and np.array_equal(x, np.round(x)), "raw non-negative integer counts")

    print(f"\n{len(failures)} check(s) failed" if failures else "\nAll checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
