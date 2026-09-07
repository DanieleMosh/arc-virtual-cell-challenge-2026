"""Run Arc's STATE transition model on sampled control cells."""

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

CONTROL = "non-targeting"


@dataclass(frozen=True, eq=False)
class StateModel:
    model_dir: Path
    genes: list[str]  # the model's gene axis, in order
    net: torch.nn.Module = field(repr=False)
    pert_map: dict[str, torch.Tensor] = field(repr=False)

    @classmethod
    def load(cls, model_dir: Path | str, device: str | None = None) -> "StateModel":
        """Load a run directory (layout of `state tx train`); default device: CUDA if available."""
        from state.tx.models.state_transition import StateTransitionPerturbationModel

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model_dir = Path(model_dir)
        with open(model_dir / "var_dims.pkl", "rb") as f:
            genes = [str(g) for g in pickle.load(f)["gene_names"]]
        net = StateTransitionPerturbationModel.load_from_checkpoint(
            model_dir / "checkpoints" / "final.ckpt", map_location=device
        )
        net.to(device).eval()
        pert_map = torch.load(model_dir / "pert_onehot_map.pt", weights_only=False)
        return cls(model_dir, genes, net, pert_map)

    @property
    def device(self) -> torch.device:
        return next(self.net.parameters()).device

    def knows(self, target_gene: str) -> bool:
        """Whether the model's perturbation vocabulary covers this target."""
        return target_gene in self.pert_map

    def predict(self, x: np.ndarray, target_gene: str) -> np.ndarray:
        """Predict expression for cells `x` (model space), all under one perturbation.

        A target outside the model's vocabulary gets the control one-hot, the same
        fallback as `state tx infer`. That silently returns an unperturbed prediction, so
        a caller that must not write one over real control counts checks `knows` first —
        while `--mode delta`, which subtracts `predict(CONTROL)`, wants exactly this
        behaviour and cancels itself out. The batch index is fixed to 0: the challenge
        contexts are not in the model's batch vocabulary (Replogle gem groups).
        """
        device = self.device
        vec = self.pert_map.get(target_gene, self.pert_map[CONTROL]).float().to(device)
        window = int(self.net.cell_sentence_len)
        out = []
        with torch.no_grad():
            for start in range(0, len(x), window):
                chunk = torch.from_numpy(x[start : start + window]).to(device)
                batch = {
                    "ctrl_cell_emb": chunk,
                    "pert_emb": vec.repeat(len(chunk), 1),
                    "pert_name": [target_gene] * len(chunk),
                    "batch": torch.zeros(len(chunk), dtype=torch.long, device=device),
                }
                step = self.net.predict_step(batch, batch_idx=0, padded=False)
                out.append(step["preds"].cpu().numpy())
        return np.vstack(out)


def gene_columns(model_genes: list[str], genes: list[str]) -> np.ndarray:
    """Column of each model gene in `genes`, -1 where absent."""
    index = {g: i for i, g in enumerate(genes)}
    return np.array([index.get(g, -1) for g in model_genes])


def library_size(counts: sp.csr_matrix, cols: np.ndarray) -> np.ndarray:
    """Per-cell total counts over the model genes present on the bundle axis."""
    return np.asarray(counts[:, cols[cols >= 0]].sum(1)).ravel()


def to_model_space(counts: sp.csr_matrix, cols: np.ndarray, target_sum: float) -> np.ndarray:
    """Counts on the bundle axis -> dense counts on the model axis, each cell at target_sum.

    The released checkpoints work in raw-count space at their training depth (see the
    eval AnnData shipped with them), so this is a linear rescale, not a log transform.
    `target_sum=0` keeps each cell's own depth.
    """
    present = cols >= 0
    library = np.maximum(library_size(counts, cols), 1.0)
    scale = target_sum / library if target_sum else np.ones_like(library)
    x = np.zeros((counts.shape[0], len(cols)), dtype=np.float32)
    x[:, present] = counts[:, cols[present]].multiply(scale[:, None]).toarray()
    return x


def to_counts(model_out: np.ndarray, library: np.ndarray) -> np.ndarray:
    """Model output -> integer counts, each row rescaled to its library size."""
    scale = library[:, None] / model_out.sum(1, keepdims=True).clip(1e-6)
    return np.rint(model_out * scale).clip(0)


def merge_counts(control: sp.csr_matrix, block: np.ndarray, cols: np.ndarray) -> sp.csr_matrix:
    """Overwrite columns `cols` of `control` with `block`; other genes keep control counts."""
    if cols.size and (cols.min() < 0 or np.unique(cols).size != cols.size):
        raise ValueError("cols must be unique, non-negative bundle column indices")
    keep = np.ones(control.shape[1], dtype=np.float32)
    keep[cols] = 0
    base = control.multiply(keep).tocsr()
    sparse_block = sp.csr_matrix(block)
    placed = sp.csr_matrix(
        (sparse_block.data, cols[sparse_block.indices], sparse_block.indptr), shape=base.shape
    )
    merged = (base + placed).tocsr()
    merged.eliminate_zeros()
    merged.sort_indices()
    return merged
