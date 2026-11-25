"""Pipeline invariants — the checks that must hold before any submission goes out.

Run: `make test` (or `uv run tests/test_pipeline.py`). Builds a tiny synthetic bundle,
so it needs no downloaded data and runs in CI.
"""

import importlib.util
import sys
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from scipy.stats import false_discovery_control, mannwhitneyu

from vcc26.augment import response_classes
from vcc26.baselines import BASELINES, KNOCKDOWN_RESIDUAL, transfer
from vcc26.bundle import Bundle
from vcc26.counts import MAX_ABS_LFC, rates, resample
from vcc26.data import PseudobulkDataModule
from vcc26.evaluate import (
    fold_of,
    folds,
    predict_generic,
    predict_ridge,
    predict_signature,
    residual_pearson,
)
from vcc26.features import (
    perturbation_features,
    response_basis,
    response_signatures,
    table_features,
    target_signatures,
)
from vcc26.gnn import DeltaRGAT
from vcc26.graph import Graph, concat, edges, knn_edges, string_edges
from vcc26.holdout import HoldoutSpec, build, thin_to_depth
from vcc26.model import DeltaMLP, masked_pearson
from vcc26.predict import blocks, write_prediction
from vcc26.predictor import Predictor, predictor
from vcc26.pseudobulk import (
    Pseudobulk,
    PseudobulkTable,
    agreement,
    from_h5,
    from_replogle_bulk,
    from_singlecell,
)
from vcc26.review import METRICS, RAW, load, markdown, scale_maps, summarize
from vcc26.sampling import SampledSets
from vcc26.scoring import with_controls
from vcc26.signatures import Signatures, combine, file_means
from vcc26.state import (
    from_model_space,
    gene_columns,
    library_size,
    merge_counts,
    read_predict_toml,
    to_counts,
    to_model_space,
    write_predict_toml,
)
from vcc26.training import fit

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


def check_prep_is_told_the_rounds_contexts(bundle: Bundle, tmp: Path) -> None:
    """`vcc prep` hears the contexts and gene count the prediction carries, not validation's."""
    pred = predict(bundle, "control", tmp)
    args = bundle.prep_args()
    contexts = args[args.index("--contexts") + 1].split(",")
    assert contexts == list(dict.fromkeys(pred.obs["context"])), f"prep told {contexts}"
    assert int(args[args.index("--expected-gene-dim") + 1]) == pred.n_vars, "gene dimension"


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
            # thinned, not rounded, so assert the rate rather than each cell's count
            before = controls[:, [target]].toarray()
            after = block.X[:, [target]].toarray()
            assert (after <= before + 1e-9).all(), f"a cell gained counts at {where}"
            if before.sum() >= 200:  # enough counts for the mean to be meaningful
                got = after.sum() / before.sum()
                assert abs(got - KNOCKDOWN_RESIDUAL) < 0.05, f"residual {got:.3f} at {where}"


def check_knockdown_residual_matches_the_measured_one(bundle: Bundle, tmp: Path) -> None:
    """The target gene's residual is a measurement, not the selection threshold.

    `>80% on-target knockdown` is what a target had to clear to be included; the screens
    achieved far more. Measured per cell on the H1 reference -- the target gene's mean cp10k in
    its perturbed cells over the control cells, which is what the scorer reads -- the median
    residual is ~0.05. This plants that ratio and asserts the constant recovers it, so the
    value cannot drift back to a threshold without the check failing.
    """
    rng = np.random.default_rng(13)
    n_genes, n_cells = 40, 600
    planted = 0.05
    control_rate = 8.0
    control = rng.poisson(control_rate, (n_cells, n_genes)).astype(np.float32)
    perturbed = control.copy()
    perturbed[:, 3] = rng.poisson(control_rate * planted, n_cells)

    ratio = perturbed[:, 3].mean() / control[:, 3].mean()
    assert abs(ratio - planted) < 0.02, f"the fixture does not plant {planted}: {ratio}"
    assert abs(KNOCKDOWN_RESIDUAL - ratio) < 0.02, (
        f"KNOCKDOWN_RESIDUAL is {KNOCKDOWN_RESIDUAL}, the measured residual is {ratio:.3f}"
    )

    # and it must reach the cells, unbiased: `rint` would send a gene at 2 counts per cell to
    # exactly zero at this residual, which is a 100% loss instead of 95%
    x = sp.csr_matrix(control)
    out = BASELINES["knockdown"](x, 3)
    got = out[:, 3].toarray().mean() / x[:, 3].toarray().mean()
    assert abs(got - KNOCKDOWN_RESIDUAL) < 0.01, f"baseline left {got:.3f} of the transcript"
    assert abs(out[:, 4].toarray() - x[:, 4].toarray()).sum() == 0, "a bystander gene moved"

    sparse = sp.csr_matrix(rng.poisson(2.0, (4000, 8)).astype(np.float32))
    thinned = BASELINES["knockdown"](sparse, 1)
    low = thinned[:, 1].toarray().mean() / sparse[:, 1].toarray().mean()
    assert abs(low - KNOCKDOWN_RESIDUAL) < 0.02, (
        f"a sparsely expressed gene left {low:.4f}, not {KNOCKDOWN_RESIDUAL} -- rounding bias"
    )


def check_merge_counts_places_columns(bundle: Bundle, tmp: Path) -> None:
    """Merging a control's own counts back over its own columns must reproduce it."""
    controls = sp.csr_matrix(bundle.load_controls(bundle.contexts[0]).X)[:8]
    model_genes = [GENES[4], GENES[0], GENES[2], "NOT_ON_THE_AXIS"]  # permuted, one missing
    cols = gene_columns(model_genes, bundle.genes)

    assert cols.tolist() == [4, 0, 2, -1], f"gene_columns mapped to {cols.tolist()}"
    present = cols[cols >= 0]
    merged = merge_counts(controls, controls[:, present].toarray(), present)
    assert abs(merged - controls).nnz == 0, "merge_counts scattered columns to the wrong place"


def check_holdout_splits_a_context(bundle: Bundle, tmp: Path) -> None:
    """A support-set context becomes a bundle of its controls plus a reference of the rest."""
    rng = np.random.default_rng(11)
    labels = ["non-targeting"] * 30 + ["BBB"] * 12 + ["DDD"] * 8 + ["EEE"] * 2
    counts = rng.integers(0, 30, size=(len(labels), len(GENES))).astype(np.float32)
    source = ad.AnnData(
        X=sp.csr_matrix(np.log1p(counts)),  # the support set is log1p of raw counts
        obs=pd.DataFrame({"target_gene": labels}, index=[f"c{i}" for i in range(len(labels))]),
        var=pd.DataFrame(index=pd.Index(GENES, name="gene")),
    )
    source.uns["log1p"] = {}
    src = tmp / "ctx.h5"
    source.write_h5ad(src)

    out = tmp / "holdout-ctx"
    spec = HoldoutSpec(n_targets=5, n_cells=10, min_cells=5, n_controls=20, seed=SEED)
    summary = build(src, out, "ctx", spec)
    assert summary == {"targets": 2, "reference_cells": 18, "controls": 20, "genes": 6}, summary

    held = Bundle.load(out)
    assert held.contexts == ["ctx"] and held.genes == GENES, "bundle layout"
    assert held.perts == {"BBB": 10, "DDD": 8}, f"pert_counts {held.perts}"
    controls = held.load_controls("ctx")
    assert controls.n_obs == 20 and (controls.obs["target_gene"] == "non-targeting").all()
    x = controls.X.toarray()
    assert x.min() >= 0 and np.array_equal(x, np.rint(x)), "controls are not integer counts"

    real = ad.read_h5ad(out / "real.h5ad")
    assert real.obs["target_gene"].value_counts().to_dict() == {
        "non-targeting": 20,
        "BBB": 10,
        "DDD": 8,
    }, real.obs["target_gene"].value_counts().to_dict()
    assert set(real.obs_names) >= set(controls.obs_names), "reference lost the control cells"
    assert np.array_equal(real[controls.obs_names].X.toarray(), x), "controls differ in reference"
    matched = real.obs_names.map(lambda n: int(n[1:]))
    assert np.array_equal(real.X.toarray(), counts[matched]), "expm1 round trip"

    pred = predict(held, "control", tmp)
    scored = ad.read_h5ad(with_controls(tmp / "control.h5ad", held, tmp / "scored.h5ad"))
    assert scored.n_obs == pred.n_obs + 20 and scored.obs_names.is_unique, "controls appended"
    assert scored.obs["target_gene"].value_counts()["non-targeting"] == 20, "control label"
    assert list(scored.var_names) == GENES, "gene axis kept"


def check_model_space_round_trip(bundle: Bundle, tmp: Path) -> None:
    """Counts -> model space -> counts is the identity in both spaces, and predict.toml holds."""
    controls = sp.csr_matrix(bundle.load_controls(bundle.contexts[0]).X)[:8]
    cols = gene_columns([GENES[4], GENES[0], GENES[2], "NOT_ON_THE_AXIS"], bundle.genes)
    present = cols[cols >= 0]
    for space in ("counts", "log1p"):
        x = to_model_space(controls, cols, 0, space)
        assert x.shape == (8, 4) and (x[:, 3] == 0).all(), f"model-space shape in {space}"
        back = to_counts(from_model_space(x, space)[:, cols >= 0], library_size(controls, cols))
        assert np.array_equal(back, controls[:, present].toarray()), f"round trip in {space}"
    scaled = to_model_space(controls, cols, 100, "counts")
    assert np.allclose(scaled.sum(1), 100), "target_sum rescaling"
    assert from_model_space(np.array([[20.0, -1.0]]), "log1p").tolist() == [
        [float(np.expm1(14.0)), 0.0]
    ], "log1p output is clipped to [0, 14] before expm1"

    run = tmp / "run"
    run.mkdir()
    assert read_predict_toml(run) == ("counts", 1300.0), "released-checkpoint defaults"
    write_predict_toml(run, "log1p", 0)
    assert read_predict_toml(run) == ("log1p", 0.0), "predict.toml round trip"


N_PLANTED = 60  # cells per planted context, half of them controls


def planted_contexts(tmp: Path) -> list[Path]:
    """Two support-set-like files; in both, BBB knocks itself down 5x and doubles EEE.

    The perturbed cells are the control cells with only that change, so nothing else moves.
    """
    rng = np.random.default_rng(3)
    n = N_PLANTED
    half = rng.integers(5, 40, size=(n // 2, len(GENES))).astype(np.float64)
    paths = []
    for k, ctx in enumerate(("k562", "rpe1")):
        counts = np.vstack([half, half]) * (1 + k)  # a different depth per context
        counts[n // 2 :, 1] /= 5
        counts[n // 2 :, 4] *= 2
        labels = ["non-targeting"] * (n // 2) + ["BBB"] * (n // 2)
        adata = ad.AnnData(
            X=sp.csr_matrix(np.log1p(np.rint(counts))),  # the support set is log1p of raw counts
            obs=pd.DataFrame({"target_gene": labels}, index=[f"{ctx}{i}" for i in range(n)]),
            var=pd.DataFrame(index=pd.Index(GENES, name="gene")),
        )
        adata.write_h5ad(tmp / f"{ctx}.h5")
        paths.append(tmp / f"{ctx}.h5")
    return paths


def check_pseudobulk_table_holds_fold_changes(bundle: Bundle, tmp: Path) -> None:
    """The training table recovers a planted fold change exactly, in every context."""
    table = PseudobulkTable.concat([from_h5(p, chunk=7) for p in planted_contexts(tmp)])
    assert table.contexts == ["k562", "rpe1"] and table.target.tolist() == ["BBB", "BBB"]
    assert table.n_cells.tolist() == [N_PLANTED // 2] * 2 and table.mask().all()
    assert np.allclose(table.mean.sum(1), 1e4) and np.allclose(table.control.sum(1), 1e4)
    # Counts per 10k are compositional: /5 and x2 on two of six genes shift the rest a little.
    lfc = table.lfc()
    shift = lfc[:, [0, 2, 3, 5]].mean()
    assert abs(shift) < 0.1 and abs(lfc[:, [0, 2, 3, 5]] - shift).max() < 0.02, f"untouched: {lfc}"
    assert np.allclose(lfc[:, 1] - shift, np.log(1 / 5), atol=0.05), f"knockdown: {lfc[:, 1]}"
    assert np.allclose(lfc[:, 4] - shift, np.log(2), atol=0.05), f"doubling: {lfc[:, 4]}"

    assert len(table.without({"BBB"})) == 0 and len(table.without({"ZZZ"})) == 2, "without"
    kept = table.exclude({"k562"})
    assert len(kept) == 1 and kept.contexts[kept.context[0]] == "rpe1", "exclude"
    table.save(tmp / "table.npz")
    loaded = PseudobulkTable.load(tmp / "table.npz")
    assert loaded.genes == GENES and loaded.target.tolist() == ["BBB", "BBB"], "npz round trip"
    assert np.allclose(loaded.lfc(), lfc) and loaded.mask().all(), "npz round trip"


def planted_table(n_targets: int = 60, genes: list[str] | None = None, n_features: int = 4):
    """A table whose responses are a shared generic plus a residual linear in the features.

    Returns (table, esm names, esm features); two contexts see every target, with
    different generics and control levels, so the residual is the only target-specific part.
    """
    rng = np.random.default_rng(9)
    genes = genes or [f"G{i}" for i in range(40)]
    n_genes = len(genes)
    # The first (up to) ten targets are genes on the axis: their own column must be masked out.
    on_axis = genes[:10]
    targets = on_axis + [f"T{i}" for i in range(len(on_axis), n_targets)]
    esm = rng.normal(size=(n_targets, n_features)).astype(np.float32)
    residual = esm @ rng.normal(0, 0.3, size=(n_features, n_genes))
    parts = []
    for c, ctx in enumerate(("ctxA", "ctxB")):
        control = rng.uniform(50, 500, n_genes)
        lfc = rng.normal(0, 0.2, n_genes)[None, :] + residual + rng.normal(0, 0.02, residual.shape)
        mean = (control[None, :] + 1) * np.exp(lfc) - 1  # so that table.lfc() is exactly `lfc`
        parts.append(
            Pseudobulk(
                ctx,
                genes,
                targets,
                mean,
                np.full(n_targets, 50 + c),
                control,
                np.ones(n_genes, bool),
            )
        )
    return PseudobulkTable.concat(parts), targets, esm


def check_residual_pearson_ranks_predictors(bundle: Bundle, tmp: Path) -> None:
    """Unseen-target folds: the mean response scores 0, the right features score 1."""
    table, names, esm = planted_table()
    features, known = table_features(table, names, esm)
    assert known.all() and features.shape == (len(table), esm.shape[1] + 1), "feature table"
    assert not table_features(table.rows(np.arange(len(table)) < 2), ["T1"], esm[:1])[1][0]

    fold = folds(table)
    assert fold_of("T13") == fold_of("T13") and len(set(fold)) == 5, "folds"
    for t in set(table.target):
        assert len(set(fold[table.target == t])) == 1, f"target {t} is split across folds"

    val, fit = fold == 0, fold != 0
    rows, train = np.flatnonzero(val), table.rows(fit)
    assert not set(train.target) & set(table.target[rows]), "validation targets leak into training"
    targets = table.target[rows]
    flat = residual_pearson(predict_generic(train, targets), table, rows)[0]
    unseen = residual_pearson(predict_signature(train, targets), table, rows)[0]
    ridge = residual_pearson(predict_ridge(train, features[fit], features[rows], 1.0), table, rows)[
        0
    ]
    assert abs(flat) < 0.25 and np.isclose(unseen, flat), f"generic {flat}, signature {unseen}"
    assert ridge > 0.9, f"ridge on the planting features scores {ridge}"

    # A target seen in another context: its signature there is the answer here, up to the
    # difference between the two contexts' mean responses, which the metric charges for.
    other = table.exclude({"ctxA"})
    rows_a = np.flatnonzero(table.context == 0)
    seen = residual_pearson(predict_signature(other, table.target[rows_a]), table, rows_a)[0]
    assert seen > 0.8, f"signature of a seen target scores {seen}"


def planted_files(tmp: Path, genes: list[str] | None = None) -> tuple[Path, Path]:
    """The planted table and its target features, on disk as training reads them."""
    table, names, esm = planted_table(genes=genes)
    table.save(tmp / "planted.npz")
    torch.save({n: torch.from_numpy(v) for n, v in zip(names, esm, strict=True)}, tmp / "esm.pt")
    return tmp / "planted.npz", tmp / "esm.pt"


def check_datamodule_serves_unseen_target_folds(bundle: Bundle, tmp: Path) -> None:
    """Training batches carry residuals and masks; validation targets never train."""
    table_path, esm_path = planted_files(tmp)
    table = PseudobulkTable.load(table_path)
    dm = PseudobulkDataModule(table_path, esm_path, fold=1, batch_size=16)
    dm.setup()
    assert len(dm.train) + len(dm.val) == len(table) and len(dm.val) > 0, "rows lost"
    fit = folds(dm.table) != 1
    assert not set(dm.table.target[fit]) & set(dm.table.target[~fit]), (
        "targets leak across the fold"
    )

    batch = next(iter(dm.train_dataloader()))
    n_genes = len(table.genes)
    shapes = {k: tuple(v.shape[1:]) for k, v in batch.items()}
    assert shapes == {
        "pert_feat": (dm.n_features,),
        "target_expr": (1,),
        "pert_idx": (),
        "ctx": (),
        "y": (n_genes,),
        "mask": (n_genes,),
        "w": (),
        "offset": (n_genes,),
    }, shapes
    assert batch["y"].dtype == torch.float32 and batch["mask"].dtype == torch.bool, "dtypes"
    everything = dm.train.tensors
    on_axis = everything["pert_idx"] >= 0
    assert on_axis.any(), "some targets sit on the gene axis"
    rows = torch.nonzero(on_axis).ravel()
    assert not everything["mask"][rows, everything["pert_idx"][rows]].any(), (
        "target gene not masked"
    )
    assert everything["mask"].sum() == everything["mask"].numel() - on_axis.sum(), "mask elsewhere"
    lfc = dm.table.lfc()[fit]
    assert np.allclose(everything["y"].numpy() + dm.generic[None, :], lfc, atol=1e-5), "residual"

    held = PseudobulkDataModule(
        table_path, esm_path, fold=None, exclude=("ctxA",), drop_targets=("T20",)
    )
    held.setup()
    assert len(held.val) == 0 and len(held.train) == len(table) // 2 - 1, "exclude / drop_targets"


def check_response_features_never_see_the_row(bundle: Bundle, tmp: Path) -> None:
    """A gene's knockdown signature at a context's node comes from the *other* contexts'
    training rows: a validation target has none anywhere, a row's own context contributes
    nothing to its target's feature, the own gene is zeroed, and the per-context knockdown
    edges only link genes with a signature there."""
    table_path, esm_path = planted_files(tmp)
    table = PseudobulkTable.load(table_path)
    on_axis = np.isin(table.genes, table.target)
    dm = PseudobulkDataModule(table_path, esm_path, fold=1, response_k=8)
    dm.setup()
    r = dm.node_response
    assert r.shape == (len(table.contexts) + 1, len(table.genes), 9), r.shape
    fit = folds(dm.table) != 1
    trained = np.isin(table.genes, dm.table.target[fit])
    held = on_axis & ~trained
    assert held.any() and not r[:, held].any(), "validation targets carry a signature"
    assert (r[:, trained, -1] == 1).all() and (np.abs(r[:, trained, :-1]).sum(2) > 0).all()
    assert (r[:, ~on_axis] == 0).all(), "genes no row targets"
    # Every target sits in both contexts, so ctxA's table is built from ctxB's rows alone and
    # differs from ctxB's (built from ctxA's) and from the all-rows table.
    assert not np.allclose(r[0], r[1]) and not np.allclose(r[0], r[2]), "leave-context-out"
    uniq, from_b = response_signatures(dm.table, fit & (dm.table.context == 1))
    lfc = dm.table.lfc()
    for i, g in enumerate(uniq):  # the signature is ctxB's row for that gene, own gene zeroed
        row = np.flatnonzero((dm.table.context == 1) & (dm.table.target == table.genes[g]))[0]
        expect = lfc[row].copy()
        expect[g] = 0.0
        assert np.allclose(from_b[i], expect, atol=1e-5), f"signature of {table.genes[g]}"

    kd = [knn_edges(table.genes, x[:, :-1] * x[:, -1:], 3, "knockdown") for x in r]
    for g in kd:
        assert len(g) > 0 and trained[g.src].all() and trained[g.dst].all(), "edges off signature"
    model = DeltaRGAT(dm.n_features, len(table.genes), None, dm.node_esm, dm.control_expr, r, kd,
                      node_features=("esm", "expr", "response"), hidden=16, layers=1, heads=2,
                      n_edges=0, n_relations=0)  # fmt: skip
    expr = torch.zeros(len(table.genes))
    h_new, h_a, h_b = model.encode(expr), model.encode(expr, 0), model.encode(expr, 1)
    assert h_new.shape == (len(table.genes), 16) and not torch.allclose(h_a, h_b), "per context"


def check_validation_can_be_restricted_to_contexts(bundle: Bundle, tmp: Path) -> None:
    """`val_contexts` narrows validation without narrowing training, and rejects a typo."""
    table_path, esm_path = planted_files(tmp)
    dm = PseudobulkDataModule(table_path, esm_path, fold=1, val_contexts=("ctxB",))
    dm.setup()
    wide = PseudobulkDataModule(table_path, esm_path, fold=1)
    wide.setup()
    assert len(dm.train) == len(wide.train), "training rows were dropped"
    assert 0 < len(dm.val) < len(wide.val), (len(dm.val), len(wide.val))
    assert (dm.val.tensors["ctx"] == dm.table.contexts.index("ctxB")).all(), "other contexts"
    try:
        PseudobulkDataModule(table_path, esm_path, val_contexts=("nope",)).setup()
    except ValueError as e:
        assert "nope" in str(e)
    else:
        raise AssertionError("an unknown validation context was accepted")


def check_perturbation_features_never_see_the_row(bundle: Bundle, tmp: Path) -> None:
    """A target is described by its own measured effect in the *other* contexts: present for a
    validation target too — that is what prediction has — but never taken from its own row."""
    table_path, esm_path = planted_files(tmp)
    dm = PseudobulkDataModule(table_path, esm_path, fold=1, response_k=8, pert_signature=True)
    dm.setup()
    base = PseudobulkDataModule(table_path, esm_path, fold=1, response_k=8)
    base.setup()
    assert dm.n_features - base.n_features == 9, "the signature adds k + 1 columns"
    assert dm.n_esm == base.n_features, "the gene-side ESM width moved"

    train_rows = folds(dm.table) != 1
    feat = torch.cat([dm.train.tensors["pert_feat"], dm.val.tensors["pert_feat"]]).numpy()
    target = np.concatenate([dm.table.target[train_rows], dm.table.target[~train_rows]])
    ctx = np.concatenate([dm.table.context[train_rows], dm.table.context[~train_rows]])
    sig = feat[:, dm.n_esm :]
    on_axis = np.isin(target, dm.table.genes)
    held = np.isin(target, dm.table.target[~train_rows])

    # The feature must exist where it is judged: a held-out target is measured in both planted
    # contexts, so its row in one sees the other. Only targets no context perturbed get zeros.
    assert sig[held & on_axis].any(), "validation rows have no signature to learn from"
    # A target the screens measured gets a signature whether or not they read out its own gene:
    # the feature is keyed by symbol (`target_signatures`), which covers 272 of the round's 300
    # targets where axis keying covered 229. Only a target measured nowhere gets zeros.
    assert sig[~on_axis].any(), "a measured target off the readout axis was given zeros"

    # It is the *other* context's row: the two contexts of one target disagree, and the
    # signature of a target measured in one context only is zero there.
    pairs: dict[str, dict[int, np.ndarray]] = {}
    for i in np.flatnonzero(on_axis):
        pairs.setdefault(target[i], {})[int(ctx[i])] = sig[i]
    both = [v for v in pairs.values() if len(v) == 2]
    assert both and not np.allclose(both[0][0], both[0][1]), "the same signature in both contexts"
    only = PseudobulkDataModule(table_path, esm_path, fold=None, response_k=8,
                                pert_signature=True, exclude=("ctxB",))  # fmt: skip
    only.setup()
    assert not only.train.tensors["pert_feat"].numpy()[:, only.n_esm :].any(), (
        "one context, no source"
    )

    # The gene-side ESM table keeps its own width, so a graph model still builds and runs.
    assert dm.node_esm.shape[1] == dm.n_esm + 1 < dm.n_features, "node table followed pert_feat"
    model = DeltaRGAT(dm.n_features, len(dm.genes), None, dm.node_esm, dm.control_expr,
                      hidden=16, layers=1, heads=2, n_edges=0, n_relations=1)  # fmt: skip
    batch = {k: v[:4] for k, v in dm.train.tensors.items()}
    assert model(batch).shape == (4, len(dm.genes)), "a widened pert_feat broke the model"

    # The run carries the signature, so prediction reads the same row the model was trained on.
    fit(DeltaMLP(dm.n_features, len(dm.genes), hidden=16, rank=4), dm, tmp / "runs", "sig",
        max_steps=5, settings={"model": "mlp"})  # fmt: skip
    pred = predictor(tmp / "runs" / "sig", dm.genes, seed=SEED)
    measured_target = next(t for t in dm.table.target if t in dm.genes)
    row = pred.features(measured_target)
    assert len(row) == dm.n_features, f"prediction row is {len(row)}, model wants {dm.n_features}"
    assert row[dm.n_esm :].any(), "prediction fed zeros where training had a signature"
    assert not pred.features("NOT_A_GENE_XYZ").any() if "NOT_A_GENE_XYZ" in pred.esm else True


def check_mlp_learns_a_planted_residual(bundle: Bundle, tmp: Path) -> None:
    """A short fit on the planted table generalises to unseen targets and reloads intact."""
    a, b = torch.tensor([[1.0, 2.0, 3.0, 9.0]]), torch.tensor([[2.0, 4.0, 6.0, -5.0]])
    keep = torch.tensor([[True, True, True, False]])
    assert torch.allclose(masked_pearson(a, b, keep), torch.ones(1)), "masked_pearson"

    table_path, esm_path = planted_files(tmp)
    torch.manual_seed(123)
    data = PseudobulkDataModule(table_path, esm_path, fold=1, batch_size=32)
    data.setup()
    assert torch.random.initial_seed() == 123, "loading features reset the training seed"
    torch.manual_seed(SEED)
    model = DeltaMLP(data.n_features, len(data.genes), hidden=64, rank=8, dropout=0.0, lr=3e-3)
    trainer = fit(model, data, tmp / "runs", "planted", max_steps=300, settings={"seed": SEED})
    pearson = float(trainer.callback_metrics["val_pearson"])
    assert pearson > 0.8, f"val_pearson {pearson} on unseen targets of a learnable table"

    run = tmp / "runs" / "planted"
    artifacts = ("genes.txt", "generic.npy", "features.npz", "run.toml")
    for name in (*artifacts, "checkpoints/best.ckpt", "checkpoints/final.ckpt"):
        assert (run / name).exists(), f"run directory lacks {name}"
    assert (run / "genes.txt").read_text().split() == data.genes, "gene axis"
    metrics = pd.read_csv(run / "version_0" / "metrics.csv")
    losses = metrics["train_loss"].dropna().to_numpy()
    assert losses[-1] < 0.2 * losses[0], f"training loss {losses[0]} -> {losses[-1]}"

    deep = DeltaMLP(data.n_features, len(data.genes), hidden=16, rank=4, layers=3)
    assert sum(isinstance(m, torch.nn.Linear) for m in deep.net) == 5, "layers=3: 3 hidden + head"
    two = DeltaMLP(data.n_features, len(data.genes), hidden=16, rank=4)
    assert [type(m) for m in two.net] == [
        torch.nn.Linear, torch.nn.GELU, torch.nn.Dropout,
        torch.nn.Linear, torch.nn.GELU, torch.nn.Dropout,
        torch.nn.Linear, torch.nn.Linear,
    ], "the default net must keep its module order, or old checkpoints stop loading"  # fmt: skip

    reloaded = DeltaMLP.load_from_checkpoint(run / "checkpoints" / "best.ckpt", map_location="cpu")
    reloaded.eval()
    batch = next(iter(data.val_dataloader()))
    with torch.no_grad():
        score = masked_pearson(
            reloaded(batch) + batch["offset"], batch["y"] + batch["offset"], batch["mask"]
        ).mean()
    assert score > 0.8, f"reloaded checkpoint scores {float(score)}"


def check_prototype_augmentation_stays_inside_classes(bundle: Bundle, tmp: Path) -> None:
    """Classes nest in contexts, representatives are members, synthetic rows interpolate a class."""
    rng = np.random.default_rng(4)
    centres = rng.normal(0, 3, size=(3, 30))
    y = np.concatenate([centres[i % 3] + rng.normal(0, 0.1, 30) for i in range(36)])
    y = y.reshape(36, 30).astype(np.float32)
    ctx = np.repeat([0, 1], 18)
    mask = np.ones_like(y, dtype=bool)
    labels, reps = response_classes(y, mask, ctx, cluster_size=6, n_components=4)
    assert len(reps) == 6, f"{len(reps)} classes, expected 3 per context"
    for j, rep in enumerate(reps):
        members = np.flatnonzero(labels == j)
        assert rep in members and len(set(ctx[members])) == 1, "class spans contexts"
        assert len({i % 3 for i in members}) == 1, "a class mixes planted groups"

    table_path, esm_path = planted_files(tmp)
    plain = PseudobulkDataModule(table_path, esm_path, fold=1)
    plain.setup()
    dm = PseudobulkDataModule(table_path, esm_path, fold=1, augment=1.0, augment_cluster=8)
    dm.setup()
    real = {**plain.train.tensors, "offset": plain.context_offset[plain.train.tensors["ctx"]]}
    assert len(dm.train) == 2 * len(plain.train) and dm.n_classes >= 4, "synthetic row count"
    assert all(torch.equal(dm.val.tensors[k], plain.val.tensors[k]) for k in plain.val.tensors), (
        "val changed"
    )
    labels = dm.train.labels
    for i in range(len(plain.train), len(dm.train), 7):
        row = dm.train[i]
        assert row["pert_idx"] == -1, "a synthetic target claims a gene"
        found = False
        for a in range(len(labels)):
            for b in np.flatnonzero(labels == labels[a]):
                d = real["y"][b] - real["y"][a]
                if a == b or d.norm() == 0:
                    continue
                lam = float((row["y"] - real["y"][a]) @ d / (d @ d))
                fits = all(
                    torch.allclose(row[k], (1 - lam) * real[k][a] + lam * real[k][b], atol=1e-4)
                    for k in ("y", "pert_feat", "target_expr", "offset")
                )
                if fits and -1e-4 <= lam <= 0.5 + 1e-4:
                    assert row["ctx"] == real["ctx"][a], "synthetic row left its context"
                    assert not (row["mask"] & ~(real["mask"][a] & real["mask"][b])).any(), "mask"
                    found = True
                    break
            if found:
                break
        assert found, f"synthetic row {i} is not between two members of one class"

    torch.manual_seed(SEED)
    model = DeltaMLP(dm.n_features, len(dm.genes), hidden=64, rank=8, dropout=0.0, lr=3e-3)
    trainer = fit(model, dm, tmp / "runs", "planted-aug", max_steps=300, settings={"seed": SEED})
    pearson = float(trainer.callback_metrics["val_pearson"])
    assert pearson > 0.8, f"val_pearson {pearson} with prototype augmentation"


def check_blank_signature_rows_look_unmeasured(bundle: Bundle, tmp: Path) -> None:
    """With p_blank=1 every synthetic row's signature is zero; real rows keep theirs."""
    table_path, esm_path = planted_files(tmp)
    dm = PseudobulkDataModule(
        table_path,
        esm_path,
        fold=1,
        response_k=8,
        pert_signature=True,
        augment=1.0,
        augment_cluster=8,
        augment_blank_signature=1.0,
    )
    dm.setup()
    real = dm.train.tensors["pert_feat"]
    assert real[:, dm.n_esm :].abs().sum() > 0, "the planted rows carry signatures"
    for i in range(len(dm.train)):
        row = dm.train[i]["pert_feat"]
        if i < dm.train.n_real:
            assert torch.equal(row, real[i]), "a real row was blanked"
        else:
            assert not row[dm.n_esm :].any(), "a synthetic row kept its signature"
            assert row[: dm.n_esm].abs().sum() > 0, "the ESM-2 part was blanked too"
    copies = PseudobulkDataModule(
        table_path,
        esm_path,
        fold=1,
        response_k=8,
        pert_signature=True,
        augment=1.0,
        augment_cluster=8,
        augment_blank_signature=1.0,
        augment_max_lambda=0.0,
    )
    copies.setup()
    real_y = copies.train.tensors["y"]
    for i in range(copies.train.n_real, len(copies.train), 5):
        row = copies.train[i]
        assert (real_y == row["y"]).all(1).any(), "max_lambda=0 must copy a real row's label"
    try:
        PseudobulkDataModule(table_path, esm_path, augment=1.0, augment_blank_signature=0.5)
    except ValueError:
        pass
    else:
        raise AssertionError("blanking a signature the run does not have must fail")


def check_sequence_bodies_learn_and_reload(bundle: Bundle, tmp: Path) -> None:
    """Conv, GRU and transformer bodies learn the planted residual and reload by run.toml name."""
    from vcc26.predictor import model_class
    from vcc26.sequence import ARCHITECTURES

    table_path, esm_path = planted_files(tmp)
    data = PseudobulkDataModule(table_path, esm_path, fold=1, batch_size=32)
    data.setup()
    for name, cls in ARCHITECTURES.items():
        torch.manual_seed(SEED)
        model = cls(data.n_features, len(data.genes), hidden=64, rank=8, dropout=0.0, lr=3e-3)
        trainer = fit(model, data, tmp / "runs", f"planted-{name}", max_steps=300,
                      settings={"model": name, "seed": SEED})  # fmt: skip
        pearson = float(trainer.callback_metrics["val_pearson"])
        assert pearson > 0.6, (
            f"{name}: val_pearson {pearson} on unseen targets of a learnable table"
        )
        run = tmp / "runs" / f"planted-{name}"
        assert model_class(run) is cls, f"run.toml does not route back to {cls.__name__}"
        reloaded = cls.load_from_checkpoint(run / "checkpoints" / "final.ckpt", map_location="cpu")
        reloaded.eval()
        model.eval()
        batch = next(iter(data.val_dataloader()))
        with torch.no_grad():
            assert torch.allclose(reloaded(batch), model.cpu()(batch), atol=1e-5), f"{name} reload"


def check_mlp_predictor_moves_only_what_it_predicts(bundle: Bundle, tmp: Path) -> None:
    """A run directory becomes a `Perturb`: counts out, seeded, and silent when the model is."""
    table_path, esm_path = planted_files(tmp, genes=bundle.genes)
    data = PseudobulkDataModule(table_path, esm_path, fold=None, batch_size=32)
    model = DeltaMLP(4, len(bundle.genes), hidden=16, rank=4, dropout=0.0)
    fit(model, data, tmp / "runs", "axis", max_steps=20)
    run = tmp / "runs" / "axis"
    controls = sp.csr_matrix(bundle.load_controls("A").X)

    out = predictor(run, bundle.genes, seed=SEED)(controls, 1)
    y = out.toarray()
    assert y.shape == controls.shape and np.array_equal(y, np.rint(y)) and y.min() >= 0, "counts"
    again = predictor(run, bundle.genes, seed=SEED)(controls, 1)
    assert abs(out - again).nnz == 0, "same seed, different cells"
    knocked = y[:, 1].sum() / controls[:, 1].sum()
    assert 0.01 < knocked < 0.15, f"target gene at {knocked:.2f} of control, expected ~0.05"
    measured = predictor(run, bundle.genes, measured=PseudobulkTable.load(table_path), seed=SEED)
    assert measured(controls, 1).shape == controls.shape, "measured responses"

    # A model that predicts nothing, over a zero generic: only the target's own gene moves.
    assert not (run / "checkpoints" / "best.ckpt").exists(), "best.ckpt without validation"
    ckpt = torch.load(run / "checkpoints" / "final.ckpt", weights_only=False)
    ckpt["state_dict"] = {k: torch.zeros_like(v) for k, v in ckpt["state_dict"].items()}
    torch.save(ckpt, run / "checkpoints" / "zero.ckpt")
    np.save(run / "generic.npy", np.zeros(len(bundle.genes), dtype=np.float32))
    silent = predictor(run, bundle.genes, checkpoint="zero.ckpt", seed=SEED)
    diff = abs(silent(controls, 1) - controls).tocoo()
    assert set(diff.col[diff.data != 0].tolist()) == {1}, "a silent model moved other genes"
    assert abs(silent(controls, None) - controls).nnz == 0, "a target off the axis moved cells"


def check_holdout_can_match_the_round_depth(bundle: Bundle, tmp: Path) -> None:
    """A holdout must be able to carry the round's library size, not the support set's.

    The round's cells sit near 20.1k UMI and the support set's near 54.6k, and a Wilcoxon DE
    test's power depends on depth, so tuning the response scale on undepleted cells tunes it
    for cells we are not scored on. Thinning must keep counts integral, preserve the relative
    depth of cells, and leave a bundle that is already shallow untouched.
    """
    rng = np.random.default_rng(7)
    x = synthetic_controls(rng, 400, 300)
    depth = np.asarray(x.sum(1)).ravel()
    target = float(np.median(depth)) / 3

    out = thin_to_depth(x, target, np.random.default_rng(0))
    got = np.asarray(out.sum(1)).ravel()
    assert abs(np.median(got) / target - 1) < 0.1, f"median {np.median(got)} != {target}"
    assert np.array_equal(out.data, np.rint(out.data)), "thinning left fractional counts"
    assert (out.data > 0).all(), "explicit zeros were not dropped"
    assert (got <= depth + 1e-9).all(), "a cell gained counts"
    # deep cells must stay the deep ones: thinning is a scaling, not a reshuffle
    assert np.corrcoef(depth, got)[0, 1] > 0.9, "thinning destroyed the depth ordering"
    same = thin_to_depth(x, target, np.random.default_rng(0))
    assert abs(out - same).nnz == 0, "same seed, different result"

    # asking for a depth the data does not have is a no-op, not an upsample
    assert thin_to_depth(x, 10 * float(np.median(depth)), rng) is x, "a deeper target thinned"
    assert thin_to_depth(x, 0, rng) is x, "0 should keep the source depth"

    # and it reaches the bundle, through the script's flag (a flag parsed but not passed on
    # thins nothing, silently)
    assert HoldoutSpec().umi_per_cell == 0, "thinning is not off by default"
    labels = ["non-targeting"] * 360 + ["G0001"] * 40
    obs = pd.DataFrame({"target_gene": labels}, index=[f"cell{i}" for i in range(len(labels))])
    var = pd.DataFrame(index=pd.Index([f"G{i:04d}" for i in range(x.shape[1])], name="gene"))
    ad.AnnData(X=x, obs=obs, var=var).write_h5ad(tmp / "deep.h5ad")
    sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
    import make_holdout

    argv = sys.argv
    sys.argv = ["make_holdout.py", str(tmp / "deep.h5ad"), "-o", str(tmp / "holdout-deep")]
    try:
        make_holdout.main()
        full = np.median(np.asarray(ad.read_h5ad(tmp / "holdout-deep/real.h5ad").X.sum(1)))
        sys.argv += ["--umi-per-cell", str(int(target))]
        make_holdout.main()
    finally:
        sys.argv = argv
    thin = np.median(np.asarray(ad.read_h5ad(tmp / "holdout-deep/real.h5ad").X.sum(1)))
    assert np.isclose(full, np.median(depth)), "0 changed the source depth"
    assert abs(thin / target - 1) < 0.1, f"--umi-per-cell did not reach the bundle: {thin}"


def check_fallback_sends_an_unmeasured_target_to_the_generic(bundle: Bundle, tmp: Path) -> None:
    """A target the measured table does not hold takes the model or the generic, by policy.

    On the depth-matched H1 holdout the model alone scored -0.049, the generic -0.034 and the
    untouched controls -0.045, so the generic is the better fallback for a round with unmeasured
    targets. `"model"` stays the default so every recorded run reproduces byte for byte.
    """
    table_path, esm_path = planted_files(tmp, genes=bundle.genes)
    data = PseudobulkDataModule(table_path, esm_path, fold=None, batch_size=32)
    model = DeltaMLP(4, len(bundle.genes), hidden=16, rank=4, dropout=0.0)
    fit(model, data, tmp / "runs", "fb-axis", max_steps=20)
    run = tmp / "runs" / "fb-axis"
    full = PseudobulkTable.load(table_path)
    controls = sp.csr_matrix(bundle.load_controls("A").X)
    # drop one target from the measured table, so it is embeddable but unmeasured -- exactly the
    # final round's situation for the handful of targets no source screen covers
    unseen = full.target[1]
    table = full.without({unseen})
    measured_target = table.target[0]
    assert unseen in set(data.esm_names) and unseen not in set(table.target), "fixture"

    kw = dict(measured=table, seed=SEED)
    m = Predictor(run, bundle.genes, **kw)
    g = Predictor(run, bundle.genes, fallback="generic", **kw)
    assert m.fallback == "model", "the default fallback changed"

    # the default must be today's behaviour, raw response and emitted cells alike
    assert not np.allclose(m.response(unseen, 1.0), m.generic), (
        "fixture is useless: the model already predicts the generic"
    )
    plain = predictor(run, bundle.genes, **kw)(controls, 1)
    assert abs(Predictor(run, bundle.genes, **kw)(controls, 1) - plain).nnz == 0, (
        "the default fallback is not byte-identical to today"
    )

    # the policy diverts an unmeasured target, and only that
    assert np.array_equal(g.response(unseen, 1.0), g.generic), "generic policy did not divert"
    assert np.array_equal(g.response(measured_target, 1.0), m.response(measured_target, 1.0)), (
        "the policy changed a measured response"
    )
    assert abs(g(controls, 1) - plain).nnz > 0, "the policy changed nothing observable"

    # a target with no embedding was always on the generic, under either policy
    assert np.array_equal(m.response("ZZZ", 1.0), m.generic), "an unembeddable target used a model"
    assert np.array_equal(g.response("ZZZ", 1.0), g.generic)

    try:
        Predictor(run, bundle.genes, fallback="mlp", **kw)
        raise AssertionError("an invalid fallback was accepted")
    except ValueError:
        pass


def check_audit_counts_branches_and_the_gene_axis(bundle: Bundle, tmp: Path) -> None:
    """The audit must count what the prediction is really made of: every target's branch, and
    the bundle genes no model gene maps onto (they keep their control value, silently)."""
    sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
    import audit_round

    axis = GENES[:4] + ["XTRA1", "XTRA2"]  # EEE/FFF are bundle genes the model axis lacks
    table_path, esm_path = planted_files(tmp, genes=axis)
    data = PseudobulkDataModule(table_path, esm_path, fold=None, batch_size=32)
    fit(DeltaMLP(4, len(axis), hidden=16, rank=4, dropout=0.0), data, tmp / "runs", "au", 20)
    run = tmp / "runs" / "au"
    table = PseudobulkTable.load(table_path)
    targets = [t for t in bundle.perts if t != "non-targeting"]

    report = Predictor(run, bundle.genes, measured=table, seed=SEED).audit(targets)
    counted = sum(len(report[k]) for k in ("measured", "model", "generic"))
    assert counted == len(targets), f"branches do not cover the panel: {counted}/{len(targets)}"
    assert not set(report["measured"]) & set(report["generic"]), "branches overlap"
    assert set(report["off_axis"]) == {"EEE", "FFF"}, report["off_axis"]
    assert report["on_axis"] == 4, f"gene mapping miscounted: {report['on_axis']}"
    assert "ZZZ" in report["generic"], "a target off the gene and ESM axes left the generic"

    generic_only = Predictor(run, bundle.genes, measured=table, fallback="generic", seed=SEED)
    assert generic_only.audit(targets)["model"] == [], "the generic policy still routes to a model"

    mass, heaviest = audit_round.expression_mass(bundle, ["EEE", "FFF"])
    assert 0.0 < mass < 1.0 and heaviest[0][0] in ("EEE", "FFF"), (mass, heaviest)
    assert audit_round.expression_mass(bundle, [])[0] == 0.0, "no off-axis gene must cost no mass"


def check_audit_blocks_a_silent_zero_prediction(bundle: Bundle, tmp: Path) -> None:
    """The audit stands in for the leaderboard: the final round gives no feedback, so it must
    exit non-zero on the failures a score would never reveal, and zero on a healthy run."""
    sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
    import audit_round

    assert MAX_ABS_LFC == 3.0, "the clip rail moved; the scale-4 recipe needs re-checking"
    table_path, esm_path = planted_files(tmp, genes=bundle.genes)
    data = PseudobulkDataModule(table_path, esm_path, fold=None, batch_size=32)
    fit(
        DeltaMLP(4, len(bundle.genes), hidden=16, rank=4, dropout=0.0), data, tmp / "runs", "az", 20
    )
    run = tmp / "runs" / "az"
    # one of the synthetic bundle's three targets is off the gene axis on purpose, so its
    # coverage is 2/3; a real round's threshold is 80% (K562 GWPS alone covers 272/300)
    base = [
        "--data",
        str(bundle.root),
        "--run",
        str(run),
        "--measured",
        str(table_path),
        "--min-measured",
        "0.6",
    ]

    assert audit_round.main([*base, "--scale", "1"]) == 0, "the audit failed a healthy run"
    assert audit_round.main([*base, "--mass-limit", "-1"]) == 1, "a lost gene axis passed"
    assert audit_round.main([*base, "--min-measured", "0.9"]) == 1, "thin coverage passed"
    assert audit_round.main([*base, "--scale", "500", "--clip-limit", "0.0"]) == 1, (
        "a railing response passed"
    )

    # a silent model over a zero generic: every response is all zeros, which no score would show
    ckpt = torch.load(run / "checkpoints" / "final.ckpt", weights_only=False)
    ckpt["state_dict"] = {k: torch.zeros_like(v) for k, v in ckpt["state_dict"].items()}
    torch.save(ckpt, run / "checkpoints" / "zero.ckpt")
    np.save(run / "generic.npy", np.zeros(len(bundle.genes), dtype=np.float32))
    assert (
        audit_round.main(
            [
                "--data",
                str(bundle.root),
                "--run",
                str(run),
                "--checkpoint",
                "zero.ckpt",
                "--fallback",
                "generic",
                "--min-measured",
                "0.0",
            ]
        )
        == 1
    ), "an all-zero prediction passed"


def check_matched_emission_removes_draw_noise_not_cell_noise(bundle: Bundle, tmp: Path) -> None:
    """Steering a block onto the population profile removes the sampling error of its random
    draw, without touching the per-cell spread the rank test relies on.

    Lowering per-cell variance is a known trap: it makes unmoved genes significant (see
    `check_resample_keeps_the_noise`). This is the other kind of noise — the block *mean*
    differing from the population mean because 400 cells were drawn at random — and it must go
    while per-cell variance and the null call rate stay where they were.
    """
    rng = np.random.default_rng(41)
    n_genes = 300
    gene_mean = np.geomspace(0.05, 40, n_genes)
    pop_rates = rng.gamma(2.0, 1 / 2.0, size=(6000, n_genes)) * gene_mean[None, :]  # phi 0.5
    pop = sp.csr_matrix(rng.poisson(pop_rates).astype(np.float32))
    target = np.asarray(pop.sum(0)).ravel()
    share = target / target.sum()

    def deviation(block):
        got = np.asarray(block.sum(0)).ravel()
        return float(np.abs(np.log1p(5e4 * got / got.sum()) - np.log1p(5e4 * share)).mean())

    raw_dev, matched_dev, raw_var, matched_var = [], [], [], []
    ones = np.ones(n_genes)
    for _ in range(20):
        block = pop[rng.integers(pop.shape[0], size=400)]
        matched = resample(block, ones, np.random.default_rng(1), target=target)
        raw_dev.append(deviation(block))
        matched_dev.append(deviation(matched))
        raw_var.append(block.toarray().var(0).mean())
        matched_var.append(matched.toarray().var(0).mean())
    assert np.mean(matched_dev) < np.mean(raw_dev) / 3, (
        f"draw noise not removed: {np.mean(raw_dev):.4f} -> {np.mean(matched_dev):.4f}"
    )
    ratio = np.mean(matched_var) / np.mean(raw_var)
    assert 0.85 < ratio < 1.15, f"per-cell variance moved by {ratio:.2f}x"

    # integer counts, library kept, and unmoved genes are not made significant
    assert np.array_equal(matched.data, np.rint(matched.data)), "fractional counts"
    assert abs(matched.sum() / block.sum() - 1) < 0.02, "the library drifted"
    ref = pop[rng.integers(pop.shape[0], size=2000)].toarray()
    assert called(matched.toarray(), ref) <= 0.01 * n_genes, "matching manufactured DE calls"

    # a planted shift lands closer to its rate than the raw draw lets it
    rate = np.ones(n_genes)
    rate[100:200] = 1.15
    hits = {False: [], True: []}
    for seed in range(10):
        block = pop[np.random.default_rng(seed).integers(pop.shape[0], size=400)]
        for use in (False, True):
            out = resample(block, rate, np.random.default_rng(seed), target=target if use else None)
            got = np.asarray(out.sum(0)).ravel()
            realised = (got / got.sum()) / share
            hits[use].append(
                np.abs(np.log(realised[100:200] / realised[200:].mean()) - np.log(1.15)).mean()
            )
    assert np.mean(hits[True]) < np.mean(hits[False]), "matching did not sharpen a planted shift"

    # off is byte-identical
    block = pop[:400]
    a = resample(block, rate, np.random.default_rng(3))
    b = resample(block, rate, np.random.default_rng(3), target=None)
    assert abs(a - b).nnz == 0, "target=None is not the old path"


def check_decoupled_emission_moves_ranks_not_the_mean(bundle: Bundle, tmp: Path) -> None:
    """`rank_rate` earns the rank test's calls of a large shift while the block's mean, which
    every other metric reads, stays at the small one.

    Compensating in a fixed set of cells fails: pushed to the extreme ranks, they cancel the
    small rank shift of the rest, and the test calls nothing. Each gene's own top cells
    already outrank the rest, so moving their counts leaves the ranks where they were.
    """
    rng = np.random.default_rng(41)
    n_genes = 300
    gene_mean = np.geomspace(0.05, 40, n_genes)
    pop_rates = rng.gamma(2.0, 1 / 2.0, size=(6000, n_genes)) * gene_mean[None, :]
    pop = sp.csr_matrix(rng.poisson(pop_rates).astype(np.float32))
    target = np.asarray(pop.sum(0)).ravel()
    share = target / target.sum()
    lfc = np.zeros(n_genes)
    lfc[200:250], lfc[250:] = 0.03, -0.03
    ref = pop[rng.integers(pop.shape[0], size=2000)].toarray()

    def emit(seed, scale, rank_scale=None):
        block = pop[np.random.default_rng(seed).integers(pop.shape[0], size=400)]
        rank = rates(lfc, rank_scale) if rank_scale is not None else None
        out = resample(
            block, rates(lfc, scale), np.random.default_rng(seed), target=target, rank_rate=rank
        )
        got = np.asarray(out.sum(0)).ravel()
        shift = np.log((got / got.sum()) / share)
        return out, block, shift[200:250].mean() - shift[:200].mean(), shift[250:].mean()

    small, large, both = [], [], []
    for seed in range(4):
        small.append(called(emit(seed, 1.0)[0].toarray()[:, 200:], ref[:, 200:]))
        large.append(called(emit(seed, 4.0)[0].toarray()[:, 200:], ref[:, 200:]))
        out, block, up, down = emit(seed, 1.0, rank_scale=4.0)
        both.append(called(out.toarray()[:, 200:], ref[:, 200:]))
        assert 0 < up < 0.06 and -0.06 < down < 0, f"mean not at the small shift: {up}, {down}"
    assert np.mean(both) > 0.7 * np.mean(large), (
        f"calls: small {np.mean(small)}, large {np.mean(large)}, decoupled {np.mean(both)}"
    )
    assert np.mean(both) > np.mean(small) + 10, "decoupling did not earn the large shift's calls"

    # integer counts, library kept, unmoved genes not made significant
    assert np.array_equal(out.data, np.rint(out.data)), "fractional counts"
    assert abs(out.sum() / block.sum() - 1) < 0.02, "the library drifted"
    assert called(out.toarray()[:, :200], ref[:, :200]) <= 2, "decoupling manufactured calls"

    # without rank_rate it is the matched path, byte for byte; without target it refuses
    block = pop[:400]
    a = resample(block, rates(lfc, 2.0), np.random.default_rng(3), target=target)
    b = resample(block, rates(lfc, 2.0), np.random.default_rng(3), target=target, rank_rate=None)
    assert abs(a - b).nnz == 0, "rank_rate=None is not the matched path"
    try:
        resample(block, rates(lfc, 1.0), np.random.default_rng(3), rank_rate=rates(lfc, 4.0))
    except ValueError:
        pass
    else:
        raise AssertionError("rank_rate without target must refuse")


def check_a_signature_survives_a_target_off_the_readout_axis(bundle: Bundle, tmp: Path) -> None:
    """A target a screen measured but does not read out must still get a signature.

    `response_signatures` keys by the target's position on the readout axis, which a graph needs
    because it hangs signatures on gene nodes. A *perturbation* feature has no such constraint,
    and the distinction is worth 43 of the round's 300 targets: 272 are measured by K562 GWPS
    while only 229 are also on its readout axis, so axis keying hands the other 43 zeros.
    """
    table, names, _ = planted_table(genes=bundle.genes)
    off_axis = next(t for t in table.target if t not in set(table.genes))
    on_axis = next(t for t in table.target if t in set(table.genes))
    keep = np.ones(len(table), dtype=bool)

    axis_keyed, _ = response_signatures(table, keep)
    symbols, signature = target_signatures(table, keep)
    assert off_axis in symbols, "the symbol-keyed form lost a target off the readout axis"
    assert len(symbols) > len(axis_keyed), (
        f"symbol keying covers no more than axis keying: {len(symbols)} vs {len(axis_keyed)}"
    )
    assert on_axis in symbols, "the symbol-keyed form lost a target that is on the axis"
    own = table.genes.index(on_axis)
    assert signature[symbols.index(on_axis), own] == 0.0, "the target's own gene was not zeroed"

    # and the feature itself: non-zero for the off-axis target, zeros for one measured nowhere
    basis = response_basis(signature, 4)
    feat = perturbation_features(table, keep, basis, [off_axis, on_axis, "NEVER_MEASURED"])
    assert np.any(feat[0]), f"{off_axis} is measured but got an all-zero feature"
    assert np.any(feat[1]), f"{on_axis} got an all-zero feature"
    assert not np.any(feat[2]), "a target measured nowhere got a signature"
    assert feat[0, -1] > 0, "the cells-behind-the-signature column is empty for a measured target"


def check_replogle_bulk_lands_on_the_model_axis(bundle: Bundle, tmp: Path) -> None:
    """A published pseudobulk file: guides merged by cells, symbols mapped, gaps flagged."""
    # Mean UMI per cell; the file measures four of the six genes, one symbol twice (summed),
    # plus one the model axis lacks. BBB has two guide rows; CCC has too few cells to keep.
    symbols = ["AAA", "BBB", "BBB", "DDD", "EEE", "OTHER"]
    control = np.array([4.0, 5.0, 5.0, 8.0, 2.0, 1.0])
    knocked = control * np.array([1.0, 0.1, 0.1, 1.0, 2.0, 1.0])  # BBB /10, EEE x2
    x = np.vstack([control, control, knocked, knocked * 1.5, control, np.full(6, np.nan)])
    obs = pd.DataFrame(
        {"num_cells_filtered": [30.0, 10.0, 40.0, 20.0, 5.0, np.nan]},
        index=[
            "1_non-targeting_non-targeting_non-targeting",
            "2_non-targeting_non-targeting_non-targeting",
            "3_BBB_P1_ENSG01",
            "4_BBB_P2_ENSG01",
            "5_CCC_P1P2_ENSG02",
            "6_FFF_P1P2_ENSG03",
        ],
    )
    var = pd.DataFrame({"gene_name": symbols}, index=[f"ENSG{i:02d}" for i in range(6)])
    path = tmp / "K562_gwps_raw_bulk_01.h5ad"
    ad.AnnData(X=x.astype(np.float32), obs=obs, var=var).write_h5ad(path)

    bulk = from_replogle_bulk(path, GENES, min_cells=20)
    assert bulk.context == "K562_gwps_raw_bulk_01" and bulk.targets == ["BBB"], bulk.targets
    assert bulk.n_cells.tolist() == [60], "guide rows were not merged by cells"
    assert bulk.measured.tolist() == [True, True, False, True, True, False], bulk.measured
    assert np.isclose(bulk.control.sum(), 1e4) and np.isclose(bulk.mean.sum(), 1e4), "cp10k"
    lfc = PseudobulkTable.concat([bulk]).lfc()[0]
    shift = lfc[[0, 3]].mean()  # the untouched genes carry the compositional shift
    assert abs(lfc[0] - lfc[3]) < 0.01, f"untouched genes disagree: {lfc}"
    assert np.isclose(lfc[1] - shift, np.log(0.1), atol=0.05), f"BBB (two symbols summed): {lfc}"
    assert np.isclose(lfc[4] - shift, np.log(2), atol=0.05), f"EEE: {lfc}"
    assert lfc[2] == 0 and lfc[5] == 0, "unmeasured genes carry a response"
    shared, r = agreement(bulk, bulk, min_cells=1)
    assert shared == 1 and np.isclose(r, 1.0), "a pseudobulk does not agree with itself"


def check_singlecell_screen_lands_on_the_model_axis(bundle: Bundle, tmp: Path) -> None:
    """A published raw single-cell screen: cells summed per target in chunks, symbols mapped,
    thin targets dropped — and the same fold changes as the bulk reader gives."""
    rng = np.random.default_rng(3)
    symbols = ["AAA", "BBB", "BBB", "DDD", "EEE", "OTHER"]
    rate = np.array([40.0, 50.0, 50.0, 80.0, 20.0, 10.0])
    knocked = rate * np.array([1.0, 0.1, 0.1, 1.0, 2.0, 1.0])  # BBB /10, EEE x2
    labels = ["non-targeting"] * 300 + ["BBB"] * 200 + ["CCC"] * 5
    lam = np.vstack([rate] * 300 + [knocked] * 200 + [rate] * 5)
    x = sp.csr_matrix(rng.poisson(lam).astype(np.float32))
    obs = pd.DataFrame({"gene": labels}, index=[f"cell{i}" for i in range(len(labels))])
    var = pd.DataFrame({"gene_name": symbols}, index=[f"ENSG{i:02d}" for i in range(6)])
    path = tmp / "screen_raw_singlecell_01.h5ad"
    ad.AnnData(X=x, obs=obs, var=var).write_h5ad(path)

    screen = from_singlecell(path, GENES, "screen", min_cells=20, chunk=128)
    assert screen.context == "screen" and screen.targets == ["BBB"], screen.targets
    assert screen.n_cells.tolist() == [200], screen.n_cells
    assert screen.measured.tolist() == [True, True, False, True, True, False], screen.measured
    assert np.isclose(screen.control.sum(), 1e4) and np.isclose(screen.mean.sum(), 1e4), "cp10k"
    lfc = PseudobulkTable.concat([screen]).lfc()[0]
    shift = lfc[[0, 3]].mean()
    assert np.isclose(lfc[1] - shift, np.log(0.1), atol=0.05), f"BBB (two symbols summed): {lfc}"
    assert np.isclose(lfc[4] - shift, np.log(2), atol=0.05), f"EEE: {lfc}"
    assert lfc[2] == 0 and lfc[5] == 0, "unmeasured genes carry a response"


def check_orion_shards_sum_into_a_bulk_file(bundle: Bundle, tmp: Path) -> None:
    """An X-Atlas/Orion shard (sparse token/count lists per cell) sums per target onto the
    model's genes, cells failing the guide filter left out. Needs pyarrow (the `state` extra)."""
    if not importlib.util.find_spec("pyarrow"):
        return
    import pyarrow as pa
    import pyarrow.parquet as pq

    sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
    from build_orion_bulk import shard_sums

    # tokens 0..3 -> AAA, BBB, (off the axis), BBB again; four cells, the last fails the filter
    columns = np.array([0, 1, -1, 1])
    table = pa.table(
        {
            "gene_token_id": [[0, 1], [1, 3], [0, 2], [0]],
            "gene_expression": [[5.0, 2.0], [1.0, 4.0], [3.0, 9.0], [100.0]],
            "gene_target": ["Non-Targeting", "BBB", "BBB", "BBB"],
            "pass_guide_filter": [1, 1, 1, 0],
        }
    )
    pq.write_table(table, tmp / "LINE_Batch1.parquet")
    names, sums, cells = shard_sums(tmp / "LINE_Batch1.parquet", columns, len(GENES))
    assert names == ["BBB", "Non-Targeting"] and cells.tolist() == [2, 1], (names, cells)
    assert sums[0, :2].tolist() == [3.0, 5.0], f"BBB tokens summed, filtered cell out: {sums[0]}"
    assert sums[1, :2].tolist() == [5.0, 2.0] and sums[:, 2:].sum() == 0, sums


def check_review_recovers_the_scale_and_pairs_targets(bundle: Bundle, tmp: Path) -> None:
    """Scored files -> leaderboard-scale intervals and paired gains, from the files alone."""
    rng = np.random.default_rng(21)
    targets = [f"T{i}" for i in range(40)]
    slope = {m: (rng.uniform(1, 3), rng.uniform(-2, 0)) for m in METRICS}
    for name, shift in (("worse", 0.0), ("better", 0.5)):
        root = tmp / "round" / f"{name}.scores" / "run"
        root.mkdir(parents=True, exist_ok=True)
        rows, scaled = [], {}
        for m in METRICS:
            raw = rng.normal(0.5 + shift, 0.2, len(targets))
            rows += [
                {"perturbation": t, "metric": RAW.get(m, m), "value": v}
                for t, v in zip(targets, raw, strict=True)
            ]
            a, b = slope[m]
            scaled[m] = a * raw.mean() + b
        pd.DataFrame(rows).to_csv(root / "results.csv", index=False)
        scaled["avg_score"] = float(np.mean(list(scaled.values())))
        pd.DataFrame({"metric": list(scaled), "from_replicate": list(scaled.values())}).to_csv(
            root.parent / "scored.csv", index=False
        )
    candidates = [load(tmp / "round", n) for n in ("worse", "better")]
    maps = scale_maps(candidates)
    for m, (a, b) in slope.items():
        assert np.allclose(maps[m], (a, b)), f"scale map of {m}: {maps[m]} vs {(a, b)}"
    summary = summarize(candidates, "worse")
    better = summary[(summary.candidate == "better") & (summary.metric != "overall")]
    assert (better.delta > 0).all() and (better.delta_lo > 0).all(), "paired gain not detected"
    assert (better.wins > 0.8).all() and (better.n == 40).all(), "wins / n"
    for _, r in better.iterrows():
        assert r.lo <= r.score <= r.hi, f"score outside its own interval: {r.to_dict()}"
    entry = {"model_name": "x", "score_avg": 0.1, "rank": 5}
    entry.update({f"score_{short}": 0.0 for short in METRICS.values()})
    text = markdown(summary, "worse", entry)
    assert "| better |" in text and "rank 5" in text and "bootstrap" in text, text[:300]


def check_graph_builds_typed_relations(bundle: Bundle, tmp: Path) -> None:
    """STRING channels become relations on the gene axis; kNN edges are k per gene, no self."""
    import gzip

    # proteins P1..P4 map to AAA, BBB, CCC and a gene off the axis; scores per channel
    with gzip.open(tmp / "info.txt.gz", "wt") as f:
        f.write("#string_protein_id\tpreferred_name\tprotein_size\tannotation\n")
        for p, g in (
            ("9606.P1", "AAA"),
            ("9606.P2", "BBB"),
            ("9606.P3", "CCC"),
            ("9606.P4", "OFF"),
        ):
            f.write(f"{p}\t{g}\t100\t-\n")
    with gzip.open(tmp / "links.txt.gz", "wt") as f:
        f.write(
            "protein1 protein2 neighborhood fusion cooccurence coexpression experimental "
            "database textmining combined_score\n"
        )
        pairs = [
            ("P1", "P2", 0, 900, 0, 300),
            ("P2", "P1", 0, 900, 0, 300),
            ("P2", "P3", 750, 0, 800, 0),
            ("P3", "P2", 750, 0, 800, 0),
            ("P1", "P4", 0, 999, 999, 999),
            ("P1", "P1", 0, 999, 0, 0),
        ]
        for a, b, co, ex, db, tm in pairs:
            f.write(f"9606.{a} 9606.{b} 0 0 0 {co} {ex} {db} {tm} 999\n")
    graph = string_edges(tmp / "links.txt.gz", tmp / "info.txt.gz", GENES)
    assert graph.relations == ["experimental", "database", "coexpression", "textmining"]
    assert graph.counts() == {
        "experimental": 2,
        "database": 2,
        "coexpression": 2,
        "textmining": 0,
    }, graph.counts()  # P1-P4 (off axis) and the self-loop are dropped; textmining 300 is below 700
    ex = graph.select(["experimental"])
    assert sorted(zip(ex.src.tolist(), ex.dst.tolist(), strict=True)) == [(0, 1), (1, 0)]
    assert ex.rel.max() == 0
    assert np.allclose(ex.weight, 0.9), "weight is score / 1000"
    both = graph.select(["database", "coexpression"])
    assert both.relations == ["database", "coexpression"] and both.rel.tolist() == [0, 0, 1, 1]

    vectors = np.array([[1, 0], [0.9, 0.1], [0, 1], [np.nan, np.nan], [-1, 0], [0.1, 0.9]])
    knn = knn_edges(GENES, vectors, 2, "similar")
    per_node = np.bincount(knn.src, minlength=len(GENES)).tolist()
    assert per_node == [2, 2, 2, 0, 2, 2] and (knn.src != knn.dst).all(), per_node
    assert 1 in knn.dst[knn.src == 0] and 3 not in knn.dst, "nearest / NaN handling"
    whole = concat([graph, knn])
    assert whole.relations == graph.relations + ["similar"] and len(whole) == len(graph) + len(knn)
    whole.save(tmp / "graph.npz")
    loaded = Graph.load(tmp / "graph.npz")
    assert loaded.relations == whole.relations and np.array_equal(loaded.src, whole.src), "npz"
    assert np.array_equal(loaded.rel, whole.rel) and np.allclose(loaded.weight, whole.weight)


def planted_graph(n_genes: int = 80, n_contexts: int = 2, neighbours: int = 3, seed: int = 13):
    """A table whose residuals are readable only off the graph: a gene's knockdown response is
    the mean ESM-2 vector of its graph *neighbours* times a gene basis — its own ESM-2 vector
    says nothing about it. Returns (table, esm names, esm, graph, rng)."""
    rng = np.random.default_rng(seed)
    genes = [f"G{i}" for i in range(n_genes)]
    u = rng.normal(size=(n_genes, 4))
    basis = rng.normal(0, 0.3, size=(4, n_genes))
    rows = []
    for i in range(n_genes):
        for j in rng.choice([k for k in range(n_genes) if k != i], neighbours, replace=False):
            rows += [(i, j, 0, 1.0), (j, i, 0, 1.0)]
    graph = edges(genes, ["experimental"], rows)
    adjacency = np.zeros((n_genes, n_genes))
    adjacency[graph.src, graph.dst] = 1
    residual = (adjacency / adjacency.sum(1, keepdims=True)) @ u @ basis
    esm = u.astype(np.float32)
    parts = []
    for c in range(n_contexts):
        control = rng.uniform(50, 500, n_genes)
        lfc = rng.normal(0, 0.2, n_genes)[None, :] + residual + rng.normal(0, 0.02, residual.shape)
        mean = (control[None, :] + 1) * np.exp(lfc) - 1
        parts.append(
            Pseudobulk(
                f"ctx{c}", genes, genes, mean, np.full(n_genes, 50), control, np.ones(n_genes, bool)
            )
        )
    return PseudobulkTable.concat(parts), genes, esm, graph, rng


def fit_rgat(
    tmp: Path, name: str, table_path: Path, esm_path: Path, graph: Graph, **kwargs
) -> float:
    steps = kwargs.pop("steps", 600)
    data = PseudobulkDataModule(table_path, esm_path, fold=1, batch_size=64, context_batches=True)
    data.setup()
    model = DeltaRGAT(
        data.n_features, len(data.genes), graph, data.node_esm, data.control_expr, **kwargs
    )
    trainer = fit(model, data, tmp / "runs", name, max_steps=steps)
    return float(trainer.callback_metrics["val_pearson"])


def check_rgat_reads_responses_off_the_graph(bundle: Bundle, tmp: Path) -> None:
    """Message passing recovers a neighbourhood-defined response; without a graph it cannot."""
    table, names, esm, graph, rng = planted_graph()
    table.save(tmp / "graph_table.npz")
    torch.save(
        {n: torch.from_numpy(v) for n, v in zip(names, esm, strict=True)}, tmp / "graph_esm.pt"
    )
    args = (tmp / "graph_table.npz", tmp / "graph_esm.pt")
    # CPU scatter sums are not bit-reproducible, so 600-step fits land anywhere in 0.72-0.85;
    # 900 steps converge to ~0.88 and the thresholds keep a wide margin either side.
    common = dict(
        node_features=("esm", "expr"), hidden=32, heads=2, dropout=0.0, lr=3e-3, steps=900
    )
    torch.manual_seed(SEED)
    with_graph = fit_rgat(tmp, "rgat-l1", *args, graph, layers=1, **common)
    torch.manual_seed(SEED)
    without = fit_rgat(tmp, "rgat-l0", *args, graph, layers=0, **common)
    shuffled = Graph(
        graph.genes, graph.relations, graph.src, rng.permutation(graph.dst), graph.rel, graph.weight
    )
    torch.manual_seed(SEED)
    permuted = fit_rgat(tmp, "rgat-perm", *args, shuffled, layers=1, **common)
    # The reference layer lives in the optional `gnn` extra; compare against it when installed.
    reference = None
    if importlib.util.find_spec("torch_geometric"):
        torch.manual_seed(SEED)
        reference = fit_rgat(tmp, "rgat-pyg", *args, graph, layers=1, layer="pyg", **common)
    assert with_graph > 0.75, f"val_pearson with the planted graph {with_graph:.3f}"
    assert without < 0.3 and permuted < 0.3, (
        f"no graph {without:.3f}, shuffled edges {permuted:.3f}"
    )
    assert reference is None or reference > 0.75, f"PyG's RGATConv scores {reference:.3f}"

    # A response that is linear in ESM-2 (the MLP's planted table) through the same readout
    # without message passing must reach the MLP's quality.
    table_path, esm_path = planted_files(tmp)
    torch.manual_seed(SEED)
    plain = fit_rgat(tmp, "rgat-mlp", table_path, esm_path, graph=None, layers=0,
                     node_features=("esm", "expr"), hidden=64, dropout=0.0, lr=3e-3, steps=300,
                     n_edges=0, n_relations=1)  # fmt: skip
    assert plain > 0.8, f"layers=0 on the ESM-linear table scores {plain:.3f}"


def check_rgat_predictor_enters_each_context(bundle: Bundle, tmp: Path) -> None:
    """A graph run drives the same predictor; the context is encoded once, then blocks stream."""
    table_path, esm_path = planted_files(tmp, genes=bundle.genes)
    rows = [(i, (i + 1) % len(GENES), 0, 1.0) for i in range(len(GENES))]
    graph = edges(bundle.genes, ["experimental"], rows)
    data = PseudobulkDataModule(
        table_path, esm_path, fold=None, batch_size=32, context_batches=True
    )
    data.setup()
    # With the response features and the knockdown edges, as a trial trains it: the checkpoint
    # must reload into a model built from its hyperparameters alone.
    kd = [
        knn_edges(bundle.genes, r[:, :-1] * r[:, -1:], 2, "knockdown") for r in data.node_response
    ]
    model = DeltaRGAT(data.n_features, len(bundle.genes), graph, data.node_esm, data.control_expr,
                      data.node_response, kd, node_features=("esm", "expr", "response"),
                      hidden=16, layers=1, heads=2)  # fmt: skip
    settings = {
        "model": "rgat",
        "gene_vectors": True,
        "relations": ["experimental"],
        "fold": "none",
    }
    fit(model, data, tmp / "runs", "rgat-axis", max_steps=20, settings=settings)
    run = tmp / "runs" / "rgat-axis"
    pred = predictor(run, bundle.genes, seed=SEED)
    assert pred.nodes is None, "encoded before any context"
    stream = list(blocks(bundle, pred, seed=SEED))
    assert pred.nodes is not None and pred.nodes.shape == (len(GENES), 16), "enter() did not run"
    assert len(stream) == len(PERTS) * len(CONTEXTS) and stream[0][1].shape[1] == len(GENES)

    ckpt = torch.load(run / "checkpoints" / "final.ckpt", weights_only=False)
    buffers = ("edge_", "node_esm", "control_expr", "node_response", "kd_")
    zero = {
        k: torch.zeros_like(v) if v.dtype.is_floating_point and not k.startswith(buffers) else v
        for k, v in ckpt["state_dict"].items()
    }
    ckpt["state_dict"] = zero
    torch.save(ckpt, run / "checkpoints" / "zero.ckpt")
    np.save(run / "generic.npy", np.zeros(len(bundle.genes), dtype=np.float32))
    silent = predictor(run, bundle.genes, checkpoint="zero.ckpt", seed=SEED)
    controls = sp.csr_matrix(bundle.load_controls("A").X)
    silent.enter("A", controls)
    diff = abs(silent(controls, 1) - controls).tocoo()
    assert set(diff.col[diff.data != 0].tolist()) == {1}, "a silent graph model moved other genes"

    # A run from before the response features: no such buffers or hyperparameters in its file.
    plain = DeltaRGAT(data.n_features, len(bundle.genes), graph, data.node_esm, data.control_expr,
                      hidden=16, layers=1, heads=2)  # fmt: skip
    fit(plain, data, tmp / "runs", "rgat-old", max_steps=5, settings={"model": "rgat"})
    old = tmp / "runs" / "rgat-old" / "checkpoints" / "final.ckpt"
    ckpt = torch.load(old, weights_only=False)
    for name in ("node_response", "kd_index", "kd_attr", "kd_ctx"):
        del ckpt["state_dict"][name]
    for name in ("n_response", "n_knockdown"):
        del ckpt["hyper_parameters"][name]
    torch.save(ckpt, old)
    reloaded = predictor(tmp / "runs" / "rgat-old", bundle.genes, seed=SEED)
    reloaded.enter("A", controls)
    assert reloaded.nodes.shape == (len(GENES), 16), "an older run no longer loads"


def check_transfer_moves_cells_by_the_signature(bundle: Bundle, tmp: Path) -> None:
    """Signatures recover a planted response, and transfer applies it through the count model."""
    n = N_PLANTED
    sig = combine([file_means(p, chunk=7) for p in planted_contexts(tmp)])
    assert sig.targets == ["BBB"] and sig.n_contexts.tolist() == [2], "targets/contexts"
    assert sig.n_cells.tolist() == [n], "cells behind the mean"
    d = sig.delta[0]
    assert d[1] < -np.log(4) and d[4] > np.log(1.7), f"planted response not recovered: {d}"
    assert abs(d[[0, 2, 3, 5]]).max() < 0.15, f"untouched genes moved: {d}"
    assert np.allclose(sig.generic, d), "one target: generic equals its delta"
    path = tmp / "sig.npz"
    sig.save(path)
    loaded = Signatures.load(path)
    assert loaded.targets == sig.targets and np.allclose(loaded.delta, sig.delta), "npz round trip"
    assert np.allclose(loaded.delta_for("BBB"), d) and np.allclose(loaded.delta_for("ZZZ"), d)

    perturb = transfer(loaded, bundle.genes)
    controls = sp.csr_matrix(bundle.load_controls("A").X)
    out = perturb(controls, 1)
    x, y = controls.toarray(), out.toarray()
    assert (y >= 0).all() and np.array_equal(y, np.rint(y)), "not integer counts"
    lfc = np.log2((y.mean(0) + 1e-9) / (x.mean(0) + 1e-9))
    assert lfc[1] < -1.5 and lfc[4] > 0.7, f"transfer did not apply the signature: {lfc}"
    assert abs(lfc[[0, 2, 3, 5]]).max() < 0.3, f"transfer moved untouched genes: {lfc}"
    # Six genes, two of them moved: the library moves with them, but not out of range.
    assert np.allclose(y.sum(1), x.sum(1), rtol=0.6), "library sizes drifted"
    assert abs(transfer(loaded, bundle.genes, scale=0.0)(controls, 1) - controls).nnz == 0, (
        "scale 0 is not the identity"
    )


def synthetic_controls(rng: np.random.Generator, n_cells: int, n_genes: int) -> sp.csr_matrix:
    """Poisson counts with gene means from 0.02 to 50 per cell and a spread of cell depths."""
    gene_mean = np.geomspace(0.02, 50, n_genes)
    depth = rng.lognormal(0, 0.3, size=n_cells)
    return sp.csr_matrix(rng.poisson(depth[:, None] * gene_mean[None, :]).astype(np.float32))


def called(a: np.ndarray, b: np.ndarray, alpha: float = 0.05) -> int:
    """Genes a rank test calls different between two cell groups, after BH — the scorer's view."""
    keep = (a.std(0) > 0) | (b.std(0) > 0)
    p = mannwhitneyu(a[:, keep], b[:, keep], axis=0).pvalue
    return int((false_discovery_control(p) < alpha).sum())


def check_resample_keeps_the_noise(bundle: Bundle, tmp: Path) -> None:
    """The count model is unbiased at every expression level and adds no false DE genes."""
    rng = np.random.default_rng(5)
    n_genes = 400
    x = synthetic_controls(rng, 600, n_genes)
    assert abs(resample(x, np.ones(n_genes), rng) - x).nnz == 0, "rate 1 is not the identity"

    planted = np.tile([0.25, 0.6, 1.22, 3.0], n_genes // 4)
    y = resample(x, planted, np.random.default_rng(SEED), keep_library=False)
    again = resample(x, planted, np.random.default_rng(SEED), keep_library=False)
    assert abs(y - again).nnz == 0, "same seed, different cells"
    assert np.array_equal(y.data, np.rint(y.data)) and y.data.min() > 0, "not integer counts"
    before, after = np.asarray(x.sum(0)).ravel(), np.asarray(y.sum(0)).ravel()
    for f in np.unique(planted):
        for lo, hi in ((0, 100), (100, 250), (250, 400)):  # ~0.02-0.14, 0.14-2.7, 2.7-50 per cell
            genes = np.flatnonzero(planted == f)
            genes = genes[(genes >= lo) & (genes < hi)]
            total = before[genes].sum()
            se = np.sqrt((f * (1 - f) if f < 1 else f - 1) / total)
            realized = after[genes].sum() / total
            assert abs(realized - f) < 4 * se, f"rate {f} on genes {lo}-{hi}: realized {realized}"

    kept = resample(x, planted, np.random.default_rng(SEED))
    assert abs(kept.sum() / x.sum() - 1) < 0.02, "keep_library let the library drift"

    # A null effect (there and back) must look like controls to the scorer's rank test, where
    # rounding a smooth profile — what the STATE path did — calls a large share of the genes.
    held, ref = x[:300], x[300:].toarray()
    null = resample(resample(held, planted, rng, False), 1 / planted, rng, False).toarray()
    assert called(null, ref) <= 0.01 * n_genes, f"null effect called {called(null, ref)} genes"
    depth = np.asarray(held.sum(1))
    smooth = np.rint(depth * (ref.sum(0) / ref.sum())[None, :])
    assert called(smooth, ref) > 0.2 * n_genes, "the rounding artifact this guards against is gone"

    # Real cells are overdispersed; the added counts must be too, or a there-and-back null on
    # such cells would come back tighter than it went in and get called.
    gene_mean = np.geomspace(0.05, 50, n_genes)
    rates_ = rng.gamma(2.0, 1 / 2.0, size=(600, n_genes)) * gene_mean[None, :]  # phi = 0.5
    od = sp.csr_matrix(rng.poisson(rates_).astype(np.float32))
    held, ref = od[:300], od[300:].toarray()
    nulls = {}
    for od_flag in (False, True):
        r = np.random.default_rng(1)
        back = resample(held, planted, r, False, overdispersed=od_flag)
        nulls[od_flag] = called(
            resample(back, 1 / planted, r, False, overdispersed=od_flag).toarray(), ref
        )
    assert nulls[True] <= 0.08 * n_genes and 3 * nulls[True] < nulls[False], f"null calls {nulls}"
    assert abs(resample(od, planted, rng, False).sum(0) / od.sum(0) - planted).mean() < 0.05


CHECKS = (
    check_resample_keeps_the_noise,
    check_matched_emission_removes_draw_noise_not_cell_noise,
    check_decoupled_emission_moves_ranks_not_the_mean,
    check_control_is_identity,
    check_prep_is_told_the_rounds_contexts,
    check_knockdown_touches_only_the_target,
    check_knockdown_residual_matches_the_measured_one,
    check_merge_counts_places_columns,
    check_holdout_splits_a_context,
    check_model_space_round_trip,
    check_pseudobulk_table_holds_fold_changes,
    check_replogle_bulk_lands_on_the_model_axis,
    check_singlecell_screen_lands_on_the_model_axis,
    check_orion_shards_sum_into_a_bulk_file,
    check_residual_pearson_ranks_predictors,
    check_datamodule_serves_unseen_target_folds,
    check_response_features_never_see_the_row,
    check_validation_can_be_restricted_to_contexts,
    check_perturbation_features_never_see_the_row,
    check_mlp_learns_a_planted_residual,
    check_prototype_augmentation_stays_inside_classes,
    check_blank_signature_rows_look_unmeasured,
    check_sequence_bodies_learn_and_reload,
    check_mlp_predictor_moves_only_what_it_predicts,
    check_a_signature_survives_a_target_off_the_readout_axis,
    check_fallback_sends_an_unmeasured_target_to_the_generic,
    check_audit_counts_branches_and_the_gene_axis,
    check_audit_blocks_a_silent_zero_prediction,
    check_holdout_can_match_the_round_depth,
    check_review_recovers_the_scale_and_pairs_targets,
    check_graph_builds_typed_relations,
    check_rgat_reads_responses_off_the_graph,
    check_rgat_predictor_enters_each_context,
    check_transfer_moves_cells_by_the_signature,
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
