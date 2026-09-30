"""Cheap model selection on the pseudobulk table, before the scorer is worth running.

The leaderboard's zero is a context's mean perturbation response, and the target's own gene
is excluded, so what counts is the target-specific part of a response. `residual_pearson`
measures exactly that on held-out rows: the correlation between predicted and true fold
changes after the context's true mean response is removed from both. Folds group rows by
target symbol, so a validation target is unseen in every context — the round's situation.
The reference predictors are the yardsticks a model has to beat on the same folds.
"""

import hashlib

import numpy as np

from vcc26.pseudobulk import PseudobulkTable


def fold_of(target: str, k: int = 5) -> int:
    """Deterministic fold of a target symbol, the same for every model and context."""
    return int(hashlib.sha1(target.encode()).hexdigest(), 16) % k


def folds(table: PseudobulkTable, k: int = 5) -> np.ndarray:
    return np.array([fold_of(t, k) for t in table.target])


def context_generic(table: PseudobulkTable) -> np.ndarray:
    """[contexts, genes] mean fold change over a context's rows (0 where it has none)."""
    lfc = table.lfc()
    out = np.zeros((len(table.contexts), len(table.genes)))
    for c in range(len(table.contexts)):
        if (table.context == c).any():
            out[c] = lfc[table.context == c].mean(0)
    return out


def generic(train: PseudobulkTable) -> np.ndarray:
    """[genes] the response every knockdown shares: contexts weigh equally, over measured genes."""
    per_context = context_generic(train)
    seen = np.isin(np.arange(len(train.contexts)), train.context)
    weight = (train.measured & seen[:, None]).astype(float)
    return (per_context * weight).sum(0) / np.maximum(weight.sum(0), 1)


def residual_pearson(
    pred: np.ndarray, table: PseudobulkTable, rows: np.ndarray
) -> tuple[float, np.ndarray]:
    """Mean and per-row Pearson of predicted vs true fold change, beyond the mean response.

    `pred` is [len(rows), genes]. The context's true mean response (over all its rows in
    `table`) is subtracted from both sides; unmeasured genes and the target's own gene are
    left out. A predictor that outputs any constant profile scores 0.
    """
    lfc, mask, base = table.lfc()[rows], table.mask()[rows], context_generic(table)
    index = {g: i for i, g in enumerate(table.genes)}
    scores = np.zeros(len(rows))
    for i, row in enumerate(rows):
        keep = mask[i].copy()
        if table.target[row] in index:
            keep[index[table.target[row]]] = False
        b = base[table.context[row]][keep]
        x, y = pred[i][keep] - b, lfc[i][keep] - b
        if x.std() > 0 and y.std() > 0:
            scores[i] = np.corrcoef(x, y)[0, 1]
    return float(scores.mean()), scores


def predict_generic(train: PseudobulkTable, targets: np.ndarray) -> np.ndarray:
    return np.tile(generic(train), (len(targets), 1))


class Measured:
    """Per-target measured responses of a table: the mean fold change across its contexts.

    With `coherence`, a target measured in two or more contexts has each gene's mean shrunk
    by how well those contexts agree on it (`shrink_by_agreement`).

    Computed once (the fold-change table is rows x genes); `get` is then a lookup. With
    `residual`, each response has its source context's mean response removed, leaving only
    what is specific to the target — for a context whose common response is unlike the
    source's, the shared part is what would be transferred wrongly for every target.
    """

    def __init__(self, train: PseudobulkTable, residual: bool = False, coherence: float = 0.0):
        self.generic = generic(train)
        self.targets = set(train.target)
        self.coherence = coherence
        self._lfc, self._mask, self._target = train.lfc(), train.mask(), train.target
        if residual:
            self._lfc = self._lfc - context_generic(train)[train.context]
            self.generic = np.zeros_like(self.generic)

    def get(self, target: str) -> np.ndarray:
        """The target's mean measured fold change, the generic where no context measures a gene."""
        seen = self._target == target
        if not seen.any():
            return self.generic
        weight = self._mask[seen].astype(float)
        n = weight.sum(0)
        mean = (self._lfc[seen] * weight).sum(0) / np.maximum(n, 1)
        if self.coherence > 0:
            mean = shrink_by_agreement(self._lfc[seen], weight, mean, self.coherence)
        return np.where(n > 0, mean, self.generic)


def shrink_by_agreement(
    rows: np.ndarray, weight: np.ndarray, mean: np.ndarray, strength: float
) -> np.ndarray:
    """Per gene, shrink the mean of several measurements toward 0 by how much they disagree.

    A transferred response is weak-but-coherent signal under large-but-incoherent noise, and
    magnitude cannot tell the two apart (keeping only the largest fold changes made every
    metric worse). Disagreement between independent measurements of the same knockdown can:
    with `m` the mean across `k >= 2` sources and `se2` the variance of that mean estimated
    from their spread, the weight `m^2 / (m^2 + strength * se2)` keeps a gene the sources
    agree on and sends one they contradict toward 0. `strength` 1 is the standard
    inverse-variance form; genes measured by a single source are left as they are.
    """
    n = weight.sum(0)
    two = n >= 2
    if not two.any():
        return mean
    dev = (rows - mean[None, :]) * weight
    var = (dev**2).sum(0) / np.maximum(n - 1, 1)  # unbiased across-source variance
    se2 = var / np.maximum(n, 1)
    w = mean**2 / np.maximum(mean**2 + strength * se2, 1e-30)
    return np.where(two, mean * w, mean)


def predict_signature(train: PseudobulkTable, targets: np.ndarray) -> np.ndarray:
    """The target's mean fold change across the training contexts that had it, else the generic."""
    measured = Measured(train)
    return np.stack([measured.get(t) for t in targets])


def predict_ridge(
    train: PseudobulkTable,
    x_train: np.ndarray,
    x_test: np.ndarray,
    alpha: float = 100.0,
) -> np.ndarray:
    """Closed-form ridge from target features to the residual fold change (unmeasured = 0)."""
    base = generic(train)
    residual = (train.lfc() - base) * train.mask()
    x = np.hstack([x_train, np.ones((len(x_train), 1))])
    gram = x.T @ x + alpha * np.eye(x.shape[1])
    weights = np.linalg.solve(gram, x.T @ residual)
    return base + np.hstack([x_test, np.ones((len(x_test), 1))]) @ weights
