"""Sampled control cell sets: one per (context, target gene) to predict. Torch-free."""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from vcc26.bundle import Bundle


@dataclass(frozen=True)
class Task:
    context: str
    target_gene: str
    n_cells: int


def tasks(bundle: Bundle) -> list[Task]:
    return [Task(c, g, n) for c in bundle.contexts for g, n in bundle.perts.items()]


def sample_rows(rng: np.random.Generator, n_available: int, n_cells: int) -> np.ndarray:
    return rng.integers(n_available, size=n_cells)


class SampledSets:
    """Control cells sampled with replacement for every task, fixed by seed.

    The single sampling path: baselines, the Lightning dataset, and model pipelines
    must all draw their cells from here so they see the same cells for a given seed.
    """

    def __init__(self, bundle: Bundle, seed: int = 0):
        self.bundle = bundle
        self.tasks = tasks(bundle)
        self.controls = {c: sp.csr_matrix(bundle.load_controls(c).X) for c in bundle.contexts}
        rng = np.random.default_rng(seed)
        self.rows = [
            sample_rows(rng, self.controls[t.context].shape[0], t.n_cells) for t in self.tasks
        ]

    def items(self, context: str) -> list[tuple[Task, np.ndarray]]:
        return [(t, r) for t, r in zip(self.tasks, self.rows, strict=True) if t.context == context]
