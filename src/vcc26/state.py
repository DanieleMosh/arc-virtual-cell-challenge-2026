"""Run Arc's STATE transition model on sampled control cells."""

import pickle
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

CONTROL = "non-targeting"

# Expression space a run directory expects, when it does not say (`predict.toml`): the
# released checkpoints work in raw counts at their Replogle training depth.
DEFAULT_SPACE = "counts"
DEFAULT_TARGET_SUM = 1300.0
LOG1P_MAX = 14.0  # `state tx infer` clips gene-space output to [0, 14]


def write_predict_toml(model_dir: Path | str, space: str, target_sum: float) -> Path:
    """Record, next to a trained run, the space its inputs must be in."""
    path = Path(model_dir) / "predict.toml"
    path.write_text(f'space = "{space}"\ntarget_sum = {float(target_sum)}\n')
    return path


def read_predict_toml(model_dir: Path | str) -> tuple[str, float]:
    """(space, target_sum) a run directory declares, or the released-checkpoint defaults."""
    path = Path(model_dir) / "predict.toml"
    if not path.exists():
        return DEFAULT_SPACE, DEFAULT_TARGET_SUM
    cfg = tomllib.loads(path.read_text())
    return str(cfg["space"]), float(cfg["target_sum"])


@dataclass(frozen=True, eq=False)
class StateModel:
    model_dir: Path
    genes: list[str]  # the model's gene axis, in order
    net: torch.nn.Module = field(repr=False)
    pert_map: dict[str, torch.Tensor] = field(repr=False)
    space: str = DEFAULT_SPACE
    target_sum: float = DEFAULT_TARGET_SUM

    @classmethod
    def load(
        cls, model_dir: Path | str, device: str | None = None, checkpoint: str = "final.ckpt"
    ) -> "StateModel":
        """Load a run directory (layout of `state tx train`); default device: CUDA if available."""
        from state.tx.models.state_transition import StateTransitionPerturbationModel

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model_dir = Path(model_dir)
        with open(model_dir / "var_dims.pkl", "rb") as f:
            genes = [str(g) for g in pickle.load(f)["gene_names"]]
        net = StateTransitionPerturbationModel.load_from_checkpoint(
            model_dir / "checkpoints" / checkpoint, map_location=device
        )
        net.to(device).eval()
        pert_map = torch.load(model_dir / "pert_onehot_map.pt", weights_only=False)
        space, target_sum = read_predict_toml(model_dir)
        return cls(model_dir, genes, net, pert_map, space, target_sum)

    @property
    def device(self) -> torch.device:
        return next(self.net.parameters()).device

    @property
    def window(self) -> int:
        """Cells per forward pass: the set size the model was trained with."""
        return int(self.net.cell_sentence_len)

    def knows(self, target_gene: str) -> bool:
        """Whether the model's perturbation vocabulary covers this target."""
        return target_gene in self.pert_map

    def missing(self, targets) -> list[str]:
        """Targets outside the model's perturbation vocabulary."""
        return [g for g in targets if not self.knows(g)]

    def _batch(self, x: np.ndarray, target_gene: str) -> dict:
        device = self.device
        vec = self.pert_map.get(target_gene, self.pert_map[CONTROL]).float().to(device)
        return {
            "ctrl_cell_emb": torch.from_numpy(np.ascontiguousarray(x)).to(device),
            "pert_emb": vec.repeat(len(x), 1),
            "pert_name": [target_gene] * len(x),
            # No batch encoder in the challenge recipe; the contexts are not training batches.
            "batch": torch.zeros(len(x), dtype=torch.long, device=device),
        }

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
        behaviour and cancels itself out.
        """
        out = []
        with torch.no_grad():
            for start in range(0, len(x), self.window):
                batch = self._batch(x[start : start + self.window], target_gene)
                step = self.net.predict_step(batch, batch_idx=0, padded=False)
                out.append(step["preds"].cpu().numpy())
        return np.vstack(out)

    def snapshot(self) -> dict:
        """The weights, to `restore` after a context-specific fine-tune."""
        return {k: v.detach().clone() for k, v in self.net.state_dict().items()}

    def restore(self, weights: dict) -> None:
        self.net.load_state_dict(weights)
        self.net.eval()

    def finetune_on_controls(
        self, controls: np.ndarray, epochs: int, lr: float = 1e-5, seed: int = 0
    ) -> list[float]:
        """Test-time fine-tuning on one context's control cells (model space).

        The same trick as `state tx predict --test-time-finetune`: with the control
        embedding as the perturbation, a set of controls must map onto a set of controls of
        the same context. On a context the model never saw, that teaches the decoder to
        reconstruct it, so that `predict` no longer carries a reconstruction offset on top
        of the perturbation effect. Returns the mean set loss per epoch.
        """
        rng = np.random.default_rng(seed)
        optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        losses = []
        self.net.train()
        for _ in range(epochs):
            order = rng.permutation(len(controls))
            epoch = []
            for start in range(0, len(controls), self.window):
                rows = order[start : start + self.window]
                if len(rows) < 2:
                    continue
                targets = controls[rng.choice(len(controls), len(rows), replace=True)]
                batch = self._batch(controls[rows], CONTROL)
                pred = self.net(batch, padded=False)
                target = torch.from_numpy(np.ascontiguousarray(targets)).to(self.device)
                loss = self.net.loss_fn(
                    pred.reshape(1, -1, pred.shape[-1]), target.reshape(1, -1, pred.shape[-1])
                ).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch.append(float(loss))
            losses.append(float(np.mean(epoch)))
        self.net.eval()
        return losses


def gene_columns(model_genes: list[str], genes: list[str]) -> np.ndarray:
    """Column of each model gene in `genes`, -1 where absent."""
    index = {g: i for i, g in enumerate(genes)}
    return np.array([index.get(g, -1) for g in model_genes])


def library_size(counts: sp.csr_matrix, cols: np.ndarray) -> np.ndarray:
    """Per-cell total counts over the model genes present on the bundle axis."""
    return np.asarray(counts[:, cols[cols >= 0]].sum(1)).ravel()


def to_model_space(
    counts: sp.csr_matrix, cols: np.ndarray, target_sum: float, space: str = "counts"
) -> np.ndarray:
    """Counts on the bundle axis -> dense values on the model axis, in the model's space.

    Each cell is linearly rescaled to `target_sum` counts (0 keeps its own depth); `space`
    "log1p" then applies log1p, as the support-set-trained runs expect.
    """
    present = cols >= 0
    library = np.maximum(library_size(counts, cols), 1.0)
    scale = target_sum / library if target_sum else np.ones_like(library)
    x = np.zeros((counts.shape[0], len(cols)), dtype=np.float32)
    x[:, present] = counts[:, cols[present]].multiply(scale[:, None]).toarray()
    return np.log1p(x) if space == "log1p" else x


def from_model_space(x: np.ndarray, space: str = "counts") -> np.ndarray:
    """Model output -> non-negative count-scale values (log1p output is clipped to [0, 14])."""
    if space == "log1p":
        return np.expm1(x.clip(0, LOG1P_MAX))
    return x.clip(0)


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
