"""Prototype augmentation: synthetic training rows anchored on response-class representatives.

A context holds a few hundred measured targets at most, so the model sees few examples of each
kind of response. Each context's training rows are grouped into classes by their response
(k-means on a low-rank projection of the residual fold change), each class gets a representative
(its medoid: the real row nearest the class centroid), and a synthetic row interpolates a real
row toward its representative or toward another member of its class — inputs and label alike,
with the same coefficient (class-conditional mixup, SMOTE's construction).

Only training rows go in, so no validation target reaches a synthetic row. Classes never span
contexts: a row's mask, offset and control expression belong to its context, so a synthetic row
stays inside one. A synthetic target is not a gene on the axis, so its `pert_idx` is -1 and its
mask drops both parents' own genes.

A target no source measured reaches the model with an all-zero signature (what the final
round's fallback serves), while most training rows carry one. `p_blank` zeroes the signature
columns of that share of synthetic rows, so the model also learns that regime from them.
"""

import numpy as np
import torch
from torch.utils.data import Dataset


def project(y: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Rows of `y` on its top-`k` principal directions (randomized range finder, one power step)."""
    y = y - y.mean(0, keepdims=True)
    k = min(k, *y.shape)
    q, _ = np.linalg.qr(y @ rng.normal(size=(y.shape[1], k)).astype(y.dtype))
    q, _ = np.linalg.qr(y @ (y.T @ q))
    return y @ (y.T @ q)


def kmeans(x: np.ndarray, k: int, rng: np.random.Generator, iters: int = 50) -> np.ndarray:
    """Cluster labels of the rows of `x` (k-means++ seeding, Lloyd iterations)."""
    n = len(x)
    k = max(1, min(k, n))
    centres = [x[rng.integers(n)]]
    for _ in range(1, k):
        d = np.min([((x - c) ** 2).sum(1) for c in centres], axis=0)
        p = d / d.sum() if d.sum() > 0 else np.full(n, 1 / n)
        centres.append(x[rng.choice(n, p=p)])
    centres = np.stack(centres)
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(iters):
        new = ((x[:, None, :] - centres[None]) ** 2).sum(-1).argmin(1)
        if (new == labels).all() and _ > 0:
            break
        labels = new
        for j in range(k):
            if (labels == j).any():
                centres[j] = x[labels == j].mean(0)
    return labels


def response_classes(
    y: np.ndarray,
    mask: np.ndarray,
    ctx: np.ndarray,
    cluster_size: int = 25,
    n_components: int = 32,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """(class of each row, representative row of each class), classes nested in contexts.

    A context's rows are compared on the genes most of them measure; k is the context's row
    count over `cluster_size`. The representative is the member nearest its class centroid.
    """
    rng = np.random.default_rng(seed)
    labels = np.full(len(y), -1, dtype=np.int64)
    representatives: list[int] = []
    for c in np.unique(ctx):
        rows = np.flatnonzero(ctx == c)
        genes = mask[rows].mean(0) >= 0.9
        z = project(np.where(mask[rows][:, genes], y[rows][:, genes], 0.0), n_components, rng)
        local = kmeans(z, round(len(rows) / cluster_size), rng)
        for j in np.unique(local):
            members = rows[local == j]
            centre = z[local == j].mean(0)
            labels[members] = len(representatives)
            representatives.append(int(members[((z[local == j] - centre) ** 2).sum(1).argmin()]))
    return labels, np.array(representatives, dtype=np.int64)


class PrototypeAugmented(Dataset):
    """The real training rows, then `ratio` times as many synthetic ones drawn afresh per access.

    A synthetic row takes a real anchor from a class of two or more rows and a partner: the
    class representative with probability `p_representative` (another member if the anchor is
    the representative), else a random other member of the class. With `lam ~ U(0, max_lambda)`
    every float field is `(1 - lam) * anchor + lam * partner`; the mask is both parents' mask,
    and the row weight is scaled by `weight`, so synthetic rows count for less than measured ones.
    With `p_blank`, that share of synthetic rows has its signature (`pert_feat[blank_from:]`)
    zeroed.
    """

    def __init__(
        self,
        tensors: dict[str, torch.Tensor],
        labels: np.ndarray,
        representatives: np.ndarray,
        ratio: float = 1.0,
        p_representative: float = 0.5,
        max_lambda: float = 0.5,
        weight: float = 0.5,
        seed: int = 0,
        blank_from: int | None = None,
        p_blank: float = 0.0,
        per_context: dict[str, torch.Tensor] | None = None,
    ):
        self.tensors, self.labels, self.representatives = tensors, labels, representatives
        self.members = [np.flatnonzero(labels == j) for j in range(len(representatives))]
        self.anchors = np.flatnonzero([len(self.members[j]) > 1 for j in labels])
        self.n_real = len(labels)
        self.n_synthetic = round(ratio * self.n_real) if len(self.anchors) else 0
        self.p_representative, self.max_lambda, self.weight = p_representative, max_lambda, weight
        self.rng = np.random.default_rng(seed)
        if p_blank and blank_from is None:
            raise ValueError("p_blank needs the column where the signature starts")
        self.blank_from, self.p_blank = blank_from, p_blank
        self.per_context = per_context or {}  # [contexts, ...] fields looked up by `ctx`

    def __len__(self) -> int:
        return self.n_real + self.n_synthetic

    def partner(self, anchor: int) -> int:
        j = self.labels[anchor]
        rep = self.representatives[j]
        if anchor != rep and self.rng.random() < self.p_representative:
            return int(rep)
        others = self.members[j][self.members[j] != anchor]
        return int(self.rng.choice(others))

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        row = self.real_row(i) if i < self.n_real else self.synthetic_row()
        return row | {k: t[row["ctx"]] for k, t in self.per_context.items()}

    def real_row(self, i: int) -> dict[str, torch.Tensor]:
        return {k: v[i] for k, v in self.tensors.items()}

    def synthetic_row(self) -> dict[str, torch.Tensor]:
        a = int(self.anchors[self.rng.integers(len(self.anchors))])
        b = self.partner(a) if self.max_lambda > 0 else a  # 0: a plain copy of the anchor
        lam = float(self.rng.uniform(0, self.max_lambda))
        out = {}
        for k, v in self.tensors.items():
            if k == "mask":
                out[k] = v[a] & v[b]
            elif k == "pert_idx":
                out[k] = torch.full_like(v[a], -1)
            elif k == "ctx":
                out[k] = v[a]
            else:
                out[k] = (1 - lam) * v[a] + lam * v[b]
        out["w"] = out["w"] * self.weight
        if self.p_blank and self.rng.random() < self.p_blank:
            out["pert_feat"] = out["pert_feat"].clone()
            out["pert_feat"][self.blank_from :] = 0
        return out
