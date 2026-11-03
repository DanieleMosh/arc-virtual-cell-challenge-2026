"""Model inputs: what a target gene is (ESM-2), how much of it the context expresses, and — for
genes some training context knocked down — what its knockdown did (`response_features`)."""

from pathlib import Path

import numpy as np
import torch


def esm_features(path: Path | str, k: int = 256, seed: int = 0) -> tuple[list[str], np.ndarray]:
    """ESM-2 protein embeddings per gene symbol, standardised and PCA-reduced to [genes, k].

    `path` is the support set's `ESM2_pert_features.pt` (symbol -> 5120-d tensor). The PCA
    is unsupervised and fit on every gene in the file, so nothing about a holdout leaks.
    """
    embeddings = torch.load(path, weights_only=False)
    names = sorted(embeddings)
    x = torch.stack([embeddings[g].float().reshape(-1) for g in names])
    x = (x - x.mean(0)) / x.std(0).clamp_min(1e-6)
    with torch.random.fork_rng():  # deterministic PCA without resetting the caller's seed
        torch.manual_seed(seed)
        _, _, v = torch.pca_lowrank(x, q=min(k, *x.shape), center=False, niter=4)
    z = x @ v
    return names, (z / z.std()).numpy().astype(np.float32)


def target_expression(control: np.ndarray, genes: list[str], targets: list[str]) -> np.ndarray:
    """log1p of each target's counts per 10k in the controls it is knocked down in.

    `control` is [genes] (one context for all targets) or [targets, genes]. A target off
    the gene axis gets 0 — as far as the data can tell it is not expressed.
    """
    index = {g: i for i, g in enumerate(genes)}
    control = np.broadcast_to(control, (len(targets), len(genes)))
    cols = np.array([index.get(t, -1) for t in targets])
    values = control[np.arange(len(targets)), np.maximum(cols, 0)]
    return np.log1p(np.where(cols >= 0, values, 0.0)).astype(np.float32)


CHUNK_ROWS = 4096  # rows of fold changes held at once when averaging signatures


def grouped_signature(table, rows: np.ndarray, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(sorted unique keys, [keys, genes] mean fold change of each key's rows over measured genes).

    Rows are sorted by key (stably) and summed group by group in blocks of whole groups, so the
    full [rows, genes] fold-change matrix never exists at once; each group's sum runs over the
    same rows in the same order as a single `np.add.reduceat` would, so the result is identical.
    """
    order = np.argsort(keys, kind="stable")
    sorted_rows, sorted_keys = rows[order], keys[order]
    uniq, starts = np.unique(sorted_keys, return_index=True)
    ends = np.append(starts[1:], len(sorted_rows))
    total = np.zeros((len(uniq), len(table.genes)), dtype=np.float32)
    count = np.zeros((len(uniq), len(table.genes)), dtype=np.int64)
    g = 0
    while g < len(uniq):
        h = g + 1  # extend the block by whole groups up to CHUNK_ROWS rows (at least one group)
        while h < len(uniq) and ends[h] - starts[g] <= CHUNK_ROWS:
            h += 1
        block = sorted_rows[starts[g] : ends[h - 1]]
        mask = table.measured[table.context[block]]
        local = starts[g:h] - starts[g]
        total[g:h] = np.add.reduceat(table.lfc_rows(block) * mask, local, axis=0)
        count[g:h] = np.add.reduceat(mask.astype(np.int64), local, axis=0)
        g = h
    count = count.astype(float)
    signature = np.where(count > 0, total / np.maximum(count, 1), 0.0).astype(np.float32)
    return uniq, signature


def target_signatures(table, keep: np.ndarray) -> tuple[list[str], np.ndarray]:
    """([target symbols with a row], [those, genes]) mean fold change of the rows `keep` selects.

    Like `response_signatures`, but keyed by the target's **symbol** rather than its position on
    the readout axis, so a target measured by a screen that does not read out its own gene still
    gets a signature. That distinction is worth 43 of the round's 300 targets: 272 are measured
    by K562 GWPS but only 229 are also on its readout axis, and the axis-keyed form hands the
    other 43 zeros. `response_signatures` keeps the axis keying because a graph hangs its
    signatures on gene nodes; a perturbation feature has no such constraint.

    The target's own gene is zeroed where it is on the axis — the knockdown is the cause, not
    part of the response.
    """
    rows = np.flatnonzero(keep)
    if len(rows) == 0:
        return [], np.zeros((0, len(table.genes)), dtype=np.float32)
    uniq, signature = grouped_signature(table, rows, np.asarray(table.target)[rows])
    index = {g: i for i, g in enumerate(table.genes)}
    for i, t in enumerate(uniq):
        own = index.get(str(t), -1)
        if own >= 0:
            signature[i, own] = 0.0
    return [str(t) for t in uniq], signature


def perturbation_features(table, keep: np.ndarray, basis: np.ndarray, targets) -> np.ndarray:
    """[rows, k + 1] what knocking each row's target down did *elsewhere*, plus how well measured.

    The representation every top team of the 2025 round converged on: a perturbation is described
    by its own measured effect, transferred from the other cell lines that have it (Turbine's
    write-up averages such signatures over seven lines and reduces them with PCA; the third-place
    entry aggregates them with a cell-line similarity weight). Unlike `response_features`, which
    hangs a signature on every *gene* of the graph and so has nothing to say about a target no
    context perturbed, this is a feature of the perturbation being predicted — the round's targets
    all have one. The last column is `log1p` of the cells behind the signature, which bounds how
    much of it is real: apparent response strength tracks depth closely (Turbine include the same
    feature; on our own table the correlation is -0.97 on the log scale).

    `keep` selects the rows the signature may be built from — pass the rows of the *other*
    contexts, as `PseudobulkDataModule` does, so a row's own label never reaches its feature.
    Targets with no signature anywhere get zeros, which is also what a new target would get.
    Keyed by target symbol (`target_signatures`), so a target a screen measured but does not read
    out still gets one: on the round's panel that is 272 of 300 rather than 229.
    """
    uniq, signature = target_signatures(table, keep)
    at = {t: i for i, t in enumerate(uniq)}
    cells: dict[str, float] = {}
    for t, n in zip(np.asarray(table.target)[keep], np.asarray(table.n_cells)[keep], strict=True):
        cells[str(t)] = cells.get(str(t), 0.0) + float(n)
    out = np.zeros((len(targets), basis.shape[1] + 1), dtype=np.float32)
    if len(uniq):
        scores = (signature - signature.mean(0)) @ basis
        for i, t in enumerate(targets):
            j = at.get(str(t), -1)
            if j >= 0:
                out[i, :-1] = scores[j]
                out[i, -1] = np.log1p(cells.get(str(t), 0.0))
    return out


def table_features(table, esm_names: list[str], esm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """([rows, k + 1] features, [rows] has-embedding) for a PseudobulkTable's rows.

    Columns: the target's ESM-2 components, then its expression in the row's controls.
    Rows whose target has no embedding get zeros and `False`; drop them before training.
    """
    index = {g: i for i, g in enumerate(esm_names)}
    rows = np.array([index.get(t, -1) for t in table.target])
    known = rows >= 0
    embedding = np.where(known[:, None], esm[np.maximum(rows, 0)], 0.0)
    # Each row's own control value only: `table.control[table.context]` would be [rows, genes].
    gene = {g: i for i, g in enumerate(table.genes)}
    cols = np.array([gene.get(t, -1) for t in table.target])
    values = table.control[table.context, np.maximum(cols, 0)]
    expression = np.log1p(np.where(cols >= 0, values, 0.0)).astype(np.float32)
    return np.hstack([embedding, expression[:, None]]).astype(np.float32), known


def response_signatures(table, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """([genes on the axis with a row], [those, genes]) mean fold change of the rows selected by
    `keep` that target each gene, over the genes each row's context measures, own gene zeroed —
    the knockdown is the cause, not part of the response."""
    index = {g: i for i, g in enumerate(table.genes)}
    rows = np.flatnonzero(keep & np.isin(table.target, table.genes))
    if len(rows) == 0:
        return np.zeros(0, dtype=int), np.zeros((0, len(table.genes)), dtype=np.float32)
    targets = np.array([index[t] for t in table.target[rows]])
    uniq, signature = grouped_signature(table, rows, targets)
    signature[np.arange(len(uniq)), uniq] = 0.0
    return uniq, signature


def response_basis(signature: np.ndarray, k: int = 64, seed: int = 0) -> np.ndarray:
    """[genes, k] PCA basis of a signature matrix (unsupervised; fit on all rows)."""
    x = torch.as_tensor(signature) - torch.as_tensor(signature).mean(0)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        _, _, v = torch.pca_lowrank(x, q=min(k, *x.shape), center=False, niter=4)
    scale = (x @ v).std().clamp_min(1e-8)
    return (v / scale).numpy().astype(np.float32)


def response_features(table, keep: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """[genes, k + 1] per-gene knockdown signature from the rows selected by `keep` projected
    on `basis`, the last column flagging the genes that have one (the others are zero).

    A batch's rows must never see their own label here: pass the rows of the *other* contexts
    as `keep` (see `PseudobulkDataModule`), which is also all a new context can have.
    """
    uniq, signature = response_signatures(table, keep)
    out = np.zeros((len(table.genes), basis.shape[1] + 1), dtype=np.float32)
    if len(uniq):
        out[uniq, :-1] = (signature - signature.mean(0)) @ basis
        out[uniq, -1] = 1.0
    return out
