"""A trained run directory as a perturbation function for `vcc26.predict.blocks`.

For a block of sampled control cells and a target: the model predicts the target's residual
fold change from its ESM-2 features and its expression in those very cells; the run's
generic response is added; the result is applied to the cells as rate factors through the
count model, library preserved; last, the target's own gene is thinned to the CRISPRi
residual (the models do not learn it — the loss masks it out). Where `measured` holds the
target (another context perturbed it), that measured response is used instead of the model's
(`residual`: without its source context's mean response). Genes off the model's axis, and
targets the run cannot featurise, keep the generic response.

`run.toml` names the model (`mlp` by default, `rgat`). A graph model needs the context before
its first block — `enter(context, controls)` encodes the gene graph once per context — and
`blocks` calls it when present.
"""

import tomllib
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from vcc26.baselines import KNOCKDOWN_RESIDUAL
from vcc26.counts import rates, resample
from vcc26.evaluate import Measured
from vcc26.model import DeltaMLP
from vcc26.pseudobulk import TARGET_SUM, PseudobulkTable
from vcc26.state import gene_columns


def model_class(run_dir: Path):
    """The Lightning class a run directory was trained with."""
    settings = tomllib.loads((run_dir / "run.toml").read_text())
    name = settings.get("model", "mlp")
    if name == "rgat":
        from vcc26.gnn import DeltaRGAT

        return DeltaRGAT
    if name == "mlp":
        return DeltaMLP
    raise ValueError(f"{run_dir}: unknown model {name!r}")


class Predictor:
    """Callable `(x, gene_idx) -> counts`; `enter(context, controls)` before a context's blocks."""

    def __init__(
        self,
        run_dir: Path | str,
        genes: list[str],
        scale: float = 1.0,
        measured: PseudobulkTable | None = None,
        checkpoint: str | None = None,
        seed: int = 0,
        device: str | None = None,
        residual: bool = False,
        blend_max: float = 0.0,
        blend_cells: float = 600.0,
    ):
        run_dir = Path(run_dir)
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if checkpoint is None:  # the validated one if the run had a validation fold
            checkpoint = (
                "best.ckpt" if (run_dir / "checkpoints" / "best.ckpt").exists() else "final.ckpt"
            )
        self.model = model_class(run_dir).load_from_checkpoint(
            run_dir / "checkpoints" / checkpoint, map_location=device
        )
        self.model.to(device).eval()
        self.device = device
        self.model_genes = (run_dir / "genes.txt").read_text().split()
        self.generic = np.load(run_dir / "generic.npy")
        features = np.load(run_dir / "features.npz", allow_pickle=False)
        self.esm = dict(zip(features["names"].astype(str), features["esm"], strict=True))
        if measured is not None and measured.genes != self.model_genes:
            raise ValueError("the measured table is not on the run's gene axis")
        self.responses = Measured(measured, residual) if measured is not None else None
        self.known = self.responses.targets if self.responses is not None else set()

        self.blend_max, self.blend_cells = blend_max, blend_cells
        self.genes, self.scale = genes, scale
        self.cols = gene_columns(self.model_genes, genes)
        self.present = self.cols >= 0
        self.model_index = {g: i for i, g in enumerate(self.model_genes)}
        self.rng = np.random.default_rng(seed)
        self.nodes = self.expr = None  # a graph model's context encoding

    def enter(self, context: str, controls: sp.csr_matrix) -> None:
        """Encode the context for a graph model: its control expression on the model's genes."""
        if not hasattr(self.model, "encode"):
            return
        pseudobulk = np.asarray(controls.sum(0)).ravel()
        expr = np.zeros(len(self.model_genes), dtype=np.float32)
        expr[self.present] = pseudobulk[self.cols[self.present]] / max(pseudobulk.sum(), 1.0) * 1e4
        self.expr = torch.from_numpy(np.log1p(expr)).to(self.device)
        with torch.no_grad():
            self.nodes = self.model.encode(self.expr)

    def weight(self, target: str) -> float:
        """How much of the model to mix into a measured response, from how thin it is.

        `blend_max / (1 + cells / blend_cells)`: a target nothing measured takes the model
        outright, one measured deeply keeps its measurement. 0 (the default) never blends.
        """
        if self.blend_max <= 0 or self.responses is None:
            return 0.0
        return self.blend_max / (1 + self.responses.cells.get(target, 0) / self.blend_cells)

    def response(self, target: str | None, expression: float) -> np.ndarray:
        """Natural-log fold change per model gene.

        A measured response is used as it is, unless `blend_max` asks for the model to be
        mixed in where the measurement is thin (see `weight`).
        """
        if target in self.known:
            w = self.weight(target) if target in self.esm else 0.0
            measured = self.responses.get(target)
            if w <= 0:
                return measured
            return (1 - w) * measured + w * self.model_response(target, expression)
        if target not in self.esm:
            return self.generic
        return self.model_response(target, expression)

    def model_response(self, target: str, expression: float) -> np.ndarray:
        """What the model alone predicts for a target, on the same scale as `generic`."""
        batch = {
            "pert_feat": torch.from_numpy(self.esm[target][None, :]).to(self.device),
            "target_expr": torch.tensor([[expression]], dtype=torch.float32, device=self.device),
        }
        with torch.no_grad():
            if self.nodes is not None:
                index = self.model_index.get(target, -1)
                batch["pert_idx"] = torch.tensor([index], device=self.device)
                out = self.model.score(self.nodes, self.expr, batch)
            else:
                out = self.model(batch)
        return self.generic + out[0].cpu().numpy()

    def __call__(self, x: sp.csr_matrix, gene_idx: int | None) -> sp.csr_matrix:
        target = self.genes[gene_idx] if gene_idx is not None else None
        total = max(float(x.sum()), 1.0)
        on_target = float(x[:, gene_idx].sum()) if gene_idx is not None else 0.0
        lfc = np.zeros(len(self.genes))
        response = self.response(target, np.log1p(TARGET_SUM * on_target / total))
        lfc[self.cols[self.present]] = response[self.present]
        if gene_idx is not None:
            lfc[gene_idx] = 0.0
        out = resample(x, rates(lfc, self.scale), self.rng)
        if gene_idx is None:
            return out
        knockdown = np.ones(len(self.genes))
        knockdown[gene_idx] = KNOCKDOWN_RESIDUAL
        return resample(out, knockdown, self.rng, keep_library=False)


def predictor(run_dir: Path | str, genes: list[str], *args, **kwargs) -> Predictor:
    """See `Predictor`; kept as the function the scripts and checks call."""
    return Predictor(run_dir, genes, *args, **kwargs)
