"""Pipeline invariants — the checks that must hold before any submission goes out.

Run: `make test` (or `uv run tests/test_pipeline.py`). Builds a tiny synthetic bundle,
so it needs no downloaded data and runs in CI.
"""

import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from vcc26.baselines import BASELINES, KNOCKDOWN_RESIDUAL
from vcc26.bundle import Bundle
from vcc26.predict import blocks, write_prediction
from vcc26.sampling import SampledSets
from vcc26.state import gene_columns, merge_counts

GENES = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
PERTS = {"BBB": 5, "DDD": 4, "ZZZ": 3}  # ZZZ is off the gene axis on purpose
CONTEXTS = ["A", "B"]
N_CONTROL = 20
SEED = 0


def make_bundle(root: Path) -> Bundle:
    """A miniature stand-in for a challenge controls bundle."""
    rng = np.random.default_rng(7)
    pd.DataFrame({"gene": GENES}).to_csv(root / "gene_names.csv", index=False)
    pd.DataFrame({"target_gene": list(PERTS), "n_cells": list(PERTS.values())}).to_csv(
        root / "pert_counts.csv", index=False
    )
    for context in CONTEXTS:
        counts = rng.integers(0, 30, size=(N_CONTROL, len(GENES))).astype(np.float32)
        obs = pd.DataFrame(
            {
                "target_gene": "non-targeting",
                "ntc_id": [f"ntc{i % 4}" for i in range(N_CONTROL)],
            },
            index=[f"{context}_ctrl_{i:03d}" for i in range(N_CONTROL)],
        )
        var = pd.DataFrame(index=pd.Index(GENES, name="gene"))
        adata = ad.AnnData(X=sp.csr_matrix(counts), obs=obs, var=var)
        adata.write_h5ad(root / f"context_{context}.h5ad")
    return Bundle.load(root)


def predict(bundle: Bundle, baseline: str, tmp: Path) -> ad.AnnData:
    """Run a baseline through the real path — streamed to an .h5ad and read back."""
    path = tmp / f"{baseline}.h5ad"
    stream = blocks(bundle, BASELINES[baseline], seed=SEED)
    n_cells, nnz = write_prediction(path, bundle.genes, stream)
    pred = ad.read_h5ad(path)
    assert (n_cells, nnz) == (pred.n_obs, pred.X.nnz), "reported cells/nnz do not match the file"
    assert pred.obs.index.is_unique, "obs index has duplicates"
    return pred


def blocks_of(pred: ad.AnnData, sets: SampledSets):
    """Walk the prediction alongside the control cells each block was built from."""
    row = 0
    for context in sets.bundle.contexts:
        for task, rows in sets.items(context):
            yield task, pred[row : row + task.n_cells], sets.controls[context][rows]
            row += task.n_cells
    assert row == pred.n_obs, f"{pred.n_obs} rows, expected {row}"


def check_control_is_identity(bundle: Bundle, tmp: Path) -> None:
    """The control baseline must hand back the sampled cells untouched — it is the floor."""
    sets = SampledSets(bundle, seed=SEED)
    pred = predict(bundle, "control", tmp)

    assert list(pred.var_names) == bundle.genes, "gene axis reordered"
    for task, block, controls in blocks_of(pred, sets):
        where = f"{task.context}/{task.target_gene}"
        assert abs(block.X - controls).nnz == 0, f"control altered counts for {where}"
        assert (block.obs["target_gene"] == task.target_gene).all(), f"obs target_gene at {where}"
        assert (block.obs["context"] == task.context).all(), f"obs context at {where}"


def check_knockdown_touches_only_the_target(bundle: Bundle, tmp: Path) -> None:
    """Knockdown must change the target gene's column and nothing else."""
    sets = SampledSets(bundle, seed=SEED)
    pred = predict(bundle, "knockdown", tmp)
    gene_index = {g: i for i, g in enumerate(bundle.genes)}

    for task, block, controls in blocks_of(pred, sets):
        where = f"{task.context}/{task.target_gene}"
        target = gene_index.get(task.target_gene)
        diff = abs(block.X - controls).tocoo()
        changed = set(np.unique(diff.col[diff.data != 0]).tolist())
        assert changed <= ({target} if target is not None else set()), (
            f"knockdown touched columns {sorted(changed)} at {where}, target is {target}"
        )
        if target is not None:
            expected = np.rint(controls[:, [target]].toarray() * KNOCKDOWN_RESIDUAL)
            assert np.array_equal(block.X[:, [target]].toarray(), expected), f"residual at {where}"


def check_merge_counts_places_columns(bundle: Bundle, tmp: Path) -> None:
    """Merging a control's own counts back over its own columns must reproduce it."""
    controls = sp.csr_matrix(bundle.load_controls(bundle.contexts[0]).X)[:8]
    model_genes = [GENES[4], GENES[0], GENES[2], "NOT_ON_THE_AXIS"]  # permuted, one missing
    cols = gene_columns(model_genes, bundle.genes)

    assert cols.tolist() == [4, 0, 2, -1], f"gene_columns mapped to {cols.tolist()}"
    present = cols[cols >= 0]
    merged = merge_counts(controls, controls[:, present].toarray(), present)
    assert abs(merged - controls).nnz == 0, "merge_counts scattered columns to the wrong place"


CHECKS = (
    check_control_is_identity,
    check_knockdown_touches_only_the_target,
    check_merge_counts_places_columns,
)


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        bundle = make_bundle(root)
        for check in CHECKS:
            check(bundle, root)
            print(f"  ok: {check.__name__}")
    print(f"\n{len(CHECKS)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
