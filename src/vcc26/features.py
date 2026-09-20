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


def table_features(table, esm_names: list[str], esm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """([rows, k + 1] features, [rows] has-embedding) for a PseudobulkTable's rows.

    Columns: the target's ESM-2 components, then its expression in the row's controls.
    Rows whose target has no embedding get zeros and `False`; drop them before training.
    """
    index = {g: i for i, g in enumerate(esm_names)}
    rows = np.array([index.get(t, -1) for t in table.target])
    known = rows >= 0
    embedding = np.where(known[:, None], esm[np.maximum(rows, 0)], 0.0)
    expression = target_expression(table.control[table.context], table.genes, list(table.target))
    return np.hstack([embedding, expression[:, None]]).astype(np.float32), known


def response_features(table, keep: np.ndarray, k: int = 64, seed: int = 0) -> np.ndarray:
    """[genes, k + 1] per-gene knockdown signature from the rows selected by `keep`, PCA-reduced.

    A gene's signature is its mean fold change over the selected rows that target it (over the
    genes each row's context measures), its own gene zeroed — the knockdown is the cause, not
    part of the response. The PCA is fit on those signatures; the last column flags the genes
    that have one, the others are zero. Pass the *training* rows as `keep`: a validation
    target then has no signature, exactly like a target no context ever perturbed.
    """
    n_genes = len(table.genes)
    out = np.zeros((n_genes, k + 1), dtype=np.float32)
    index = {g: i for i, g in enumerate(table.genes)}
    rows = np.flatnonzero(keep & np.isin(table.target, table.genes))
    if len(rows) == 0:
        return out
    lfc, mask = table.lfc()[rows], table.mask()[rows]
    targets = np.array([index[t] for t in table.target[rows]])
    order = np.argsort(targets, kind="stable")
    uniq, starts = np.unique(targets[order], return_index=True)
    total = np.add.reduceat(lfc[order] * mask[order], starts, axis=0)
    count = np.add.reduceat(mask[order].astype(float), starts, axis=0)
    signature = np.where(count > 0, total / np.maximum(count, 1), 0.0)
    signature[np.arange(len(uniq)), uniq] = 0.0
    x = torch.as_tensor(signature, dtype=torch.float32)
    x = x - x.mean(0)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        _, _, v = torch.pca_lowrank(x, q=min(k, *x.shape), center=False, niter=4)
    z = x @ v
    out[uniq, : z.shape[1]] = (z / z.std().clamp_min(1e-8)).numpy()
    out[uniq, -1] = 1.0
    return out
