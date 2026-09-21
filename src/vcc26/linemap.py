"""A known cell line's response, mapped from the responses other lines measured.

A round's context can be recognised from its control cells (A of the 2026 validation round is
Jurkat), and for some lines a published screen exists whose targets are *also* measured in the
genome-wide screens every round target has (K562, HCT116, HEK293T). That is supervision for
exactly the step a transfer skips: on the screen's targets, regress the line's response on the
sources',

    y_t  ~  a * mean_s x_{s,t}  +  B' V' [x_{1,t}; ...; x_{S,t}]

— the measured mean, rescaled, plus a ridge correction on the leading principal components of
the concatenated source responses (all centred over targets; the target's own gene zeroed). The
mean keeps what is specific to a target, which is what perturbation discrimination pays for; the
low-rank term alone scores a better correlation and a worse discrimination. The map is
line-specific: fit on HepG2 it does nothing for Jurkat. Apply it to targets the screen does
not have, and hand the result to the predictor as that context's measured table.
"""

from dataclasses import dataclass

import numpy as np

from vcc26.pseudobulk import EPS, Pseudobulk, PseudobulkTable


@dataclass(frozen=True)
class LineMap:
    genes: np.ndarray  # [model genes] bool — measured by the screen and by every source
    weight: float  # a
    components: np.ndarray  # V [k, sources * genes]
    coef: np.ndarray  # B [k, genes]
    source_means: np.ndarray  # [sources, genes] the sources' mean responses over the fit targets
    line_mean: np.ndarray  # [genes] the line's mean response over the fit targets

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Source responses [sources, targets, genes] -> the line's responses [targets, genes]."""
        x = x - self.source_means[:, None, :]
        flat = np.concatenate(list(x), axis=1)
        return self.line_mean + self.weight * x.mean(0) + (flat @ self.components.T) @ self.coef


def source_rows(table: PseudobulkTable, sources: list[str], min_cells: int = 20) -> list[dict]:
    """Per source context: {target: row of `table`} for the targets it measured well enough."""
    out = []
    for name in sources:
        k = table.contexts.index(name)
        rows = np.flatnonzero((table.context == k) & (table.n_cells >= min_cells))
        out.append({table.target[j]: j for j in rows})
    return out


def responses(table: PseudobulkTable, rows: list[dict], targets: list[str], genes: np.ndarray):
    """[sources, targets, genes] fold changes of `targets`, each target's own gene zeroed."""
    lfc = np.log((table.mean + EPS) / (table.control[table.context] + EPS))
    x = np.stack([np.stack([lfc[r[t]][genes] for t in targets]) for r in rows])
    zero_own(x, targets, table.genes, genes)
    return x


def zero_own(x: np.ndarray, targets: list[str], axis: list[str], genes: np.ndarray) -> None:
    index = {g: i for i, g in enumerate(np.array(axis)[genes])}
    for i, t in enumerate(targets):
        if t in index:
            x[..., i, index[t]] = 0.0


def fit(x: np.ndarray, y: np.ndarray, genes: np.ndarray, k: int = 50, ridge: float = 1e-3):
    """Fit on source responses x [sources, targets, genes] and the line's y [targets, genes]."""
    source_means, line_mean = x.mean(1), y.mean(0)
    x, y = x - source_means[:, None, :], y - line_mean
    mean = x.mean(0)
    weight = float((mean * y).sum() / (mean * mean).sum())
    flat = np.concatenate(list(x), axis=1)
    components = np.linalg.svd(flat, full_matrices=False)[2][: min(k, len(flat) - 1)]
    z = flat @ components.T
    penalty = ridge * np.trace(z.T @ z) / len(components) * np.eye(len(components))
    coef = np.linalg.solve(z.T @ z + penalty, z.T @ (y - weight * mean))
    return LineMap(genes, weight, components, coef, source_means, line_mean)


def mapped_context(
    table: PseudobulkTable,
    screen: PseudobulkTable,
    sources: list[str],
    targets: list[str],
    name: str,
    k: int = 50,
    min_cells: int = 30,
) -> tuple[Pseudobulk, LineMap]:
    """`targets` as the line would respond, fit on the screen's other targets.

    `screen` is the line's own published screen as a one-context table on `table`'s genes.
    Targets a source lacks are left out; the result is a context whose fold changes are the
    mapped responses, against the screen's controls, on the genes the map covers.
    """
    if screen.genes != table.genes or len(screen.contexts) != 1:
        raise ValueError("the screen must be one context on the table's gene axis")
    genes = screen.measured[0].copy()
    for s in sources:
        genes &= table.measured[table.contexts.index(s)]
    rows = source_rows(table, sources)
    covered = set.intersection(*(set(r) for r in rows))
    wanted = [t for t in targets if t in covered]
    held = set(targets)
    train = [
        t
        for t, n in zip(screen.target, screen.n_cells, strict=True)
        if n >= min_cells and t in covered and t not in held
    ]
    at = {t: i for i, t in enumerate(screen.target)}
    y = screen.lfc()[[at[t] for t in train]][:, genes]
    zero_own(y, train, table.genes, genes)
    model = fit(responses(table, rows, train, genes), y, genes, k)
    lfc = np.zeros((len(wanted), len(table.genes)))
    lfc[:, genes] = model(responses(table, rows, wanted, genes))
    control = screen.control[0]
    mean = np.maximum((control + EPS) * np.exp(lfc) - EPS, 0.0)
    cells = np.min([[table.n_cells[r[t]] for t in wanted] for r in rows], axis=0)
    return Pseudobulk(
        name, table.genes, wanted, mean.astype(np.float32), cells, control, genes
    ), model
