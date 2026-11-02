"""A trained run directory as a perturbation function for `vcc26.predict.blocks`.

For a block of sampled control cells and a target: the model predicts the target's residual
fold change from its ESM-2 features and its expression in those very cells; the run's
generic response is added; the result is applied to the cells as rate factors through the
count model, library preserved; last, the target's own gene is thinned to the CRISPRi
residual (the models do not learn it — the loss masks it out). Where `measured` holds the
target (another context perturbed it), that measured response is used instead of the model's
(`residual`: without its source context's mean response). Genes off the model's axis, and
targets the run cannot featurise, keep the generic response.
`match` steers each emitted block onto the context's control profile, so a block's mean
carries the predicted shift without the sampling error of its own random draw.
`rank_scale` (with `match`) moves most cells by that scale while an `absorb` fraction holds the
block's mean at `scale`: the rank test sees the one, every mean-based metric the other.
`fallback` chooses what serves a target the measured table lacks; `audit` counts which
branch every target takes and what the bundle's gene axis costs.

`run.toml` names the model (`mlp` by default, `rgat`). A graph model needs the context before
its first block — `enter(context, controls)` encodes the gene graph once per context — and
`blocks` calls it when present.
"""

import tomllib
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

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
        fallback: Literal["model", "generic"] = "model",
        match: bool = False,
        rank_scale: float | None = None,
        absorb: float = 0.1,
        aggregate: str = "mean",
        cell_weight: float | None = None,
        rank_top_k: int | None = None,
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
        self.signature = {}
        if "signature" in features:  # the run described a target by its effect elsewhere
            self.signature = dict(
                zip(features["signature_names"].astype(str), features["signature"], strict=True)
            )
            self.no_signature = np.zeros(features["signature"].shape[1], dtype=np.float32)
        if measured is not None and measured.genes != self.model_genes:
            raise ValueError("the measured table is not on the run's gene axis")
        self.responses = (
            Measured(measured, residual, aggregate=aggregate, cell_weight=cell_weight)
            if measured is not None
            else None
        )
        self.known = self.responses.targets if self.responses is not None else set()

        if fallback not in ("model", "generic"):
            raise ValueError(f"fallback must be 'model' or 'generic', not {fallback!r}")
        self.fallback = fallback
        self.match = match
        if rank_scale is not None and not match:
            raise ValueError("rank_scale needs match: decoupling assumes a matched block")
        self.rank_scale, self.absorb = rank_scale, absorb
        if rank_top_k is not None and rank_scale is None:
            raise ValueError("rank_top_k needs rank_scale: it sparsifies the rank path only")
        self.rank_top_k = rank_top_k
        self.population: np.ndarray | None = None  # [bundle genes], set by `enter`
        self.genes, self.scale = genes, scale
        self.cols = gene_columns(self.model_genes, genes)
        self.present = self.cols >= 0
        self.model_index = {g: i for i, g in enumerate(self.model_genes)}
        self.rng = np.random.default_rng(seed)
        self.nodes = self.expr = None  # a graph model's context encoding

    def enter(self, context: str, controls: sp.csr_matrix) -> None:
        """Take the context's controls: their summed profile, which `match` steers every block
        onto, and for a graph model its encoding of the control expression."""
        pseudobulk = np.asarray(controls.sum(0)).ravel()
        self.population = pseudobulk.astype(np.float64)
        if not hasattr(self.model, "encode"):
            return
        expr = np.zeros(len(self.model_genes), dtype=np.float32)
        expr[self.present] = pseudobulk[self.cols[self.present]] / max(pseudobulk.sum(), 1.0) * 1e4
        self.expr = torch.from_numpy(np.log1p(expr)).to(self.device)
        with torch.no_grad():
            self.nodes = self.model.encode(self.expr)

    def features(self, target: str) -> np.ndarray:
        """The row the model reads: the target's ESM-2 components, and its measured effect in
        the training contexts when the run was trained with one (zeros when none measured it)."""
        esm = self.esm[target]
        if not self.signature:
            return esm
        return np.concatenate([esm, self.signature.get(target, self.no_signature)])

    def response(self, target: str | None, expression: float) -> np.ndarray:
        """Natural-log fold change per model gene.

        Three branches: the measured response (the lookup, which is what scores), the model, or
        the generic — the mean response every knockdown shares. `fallback` chooses which of the
        last two serves a target the measured table does not hold. On the depth-matched H1
        holdout the model alone scored -0.049 against -0.034 for the generic and -0.045 for the
        untouched controls, so `"generic"` is the better choice for a round with unmeasured
        targets; `"model"` is the default so every recorded run reproduces.
        """
        if target in self.known:
            return self.responses.get(target)
        if self.fallback == "generic" or target not in self.esm:
            return self.generic
        batch = {
            "pert_feat": torch.from_numpy(self.features(target)[None, :]).to(self.device),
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

    def audit(self, targets: Iterable[str]) -> dict:
        """Which branch of `response` each target takes, and what the gene axis costs.

        `measured` is the lookup, `model` the network, `generic` the shared response — the three
        are disjoint and cover every target. `off_axis` names the *bundle* genes no model gene
        maps onto: their response is never written (`present` drops them), so they stay at their
        control value, silently. A round gives no feedback, so this is counted rather than hoped.
        """
        measured, model, generic = [], [], []
        for t in targets:
            if t in self.known:
                measured.append(t)
            elif self.fallback == "generic" or t not in self.esm:
                generic.append(t)
            else:
                model.append(t)
        written = set(self.cols[self.present].tolist())
        return {
            "measured": measured,
            "model": model,
            "generic": generic,
            "embeddable": [t for t in generic if t in self.esm],
            "off_axis": [g for i, g in enumerate(self.genes) if i not in written],
            "on_axis": int(self.present.sum()),
        }

    def rank_lfc(self, lfc: np.ndarray) -> np.ndarray:
        """The shift the rank path moves cells by: the full response, or with `rank_top_k` only
        its k largest |lfc| genes (the rest stay at the control, so the test is asked to call
        the genes the sources agree are moved, not the long tail of transferred noise). The
        mean path is untouched either way."""
        if self.rank_top_k is None or self.rank_top_k >= np.count_nonzero(lfc):
            return lfc
        keep = np.argpartition(-np.abs(lfc), self.rank_top_k - 1)[: self.rank_top_k]
        sparse = np.zeros_like(lfc)
        sparse[keep] = lfc[keep]
        return sparse

    def __call__(self, x: sp.csr_matrix, gene_idx: int | None) -> sp.csr_matrix:
        target = self.genes[gene_idx] if gene_idx is not None else None
        total = max(float(x.sum()), 1.0)
        on_target = float(x[:, gene_idx].sum()) if gene_idx is not None else 0.0
        lfc = np.zeros(len(self.genes))
        response = self.response(target, np.log1p(TARGET_SUM * on_target / total))
        lfc[self.cols[self.present]] = response[self.present]
        if gene_idx is not None:
            lfc[gene_idx] = 0.0
        if self.match and self.population is None:
            raise RuntimeError("match needs enter(context, controls) before the first block")
        target = self.population if self.match else None
        rank = rates(self.rank_lfc(lfc), self.rank_scale) if self.rank_scale is not None else None
        out = resample(
            x, rates(lfc, self.scale), self.rng, target=target, rank_rate=rank, absorb=self.absorb
        )
        if gene_idx is None:
            return out
        knockdown = np.ones(len(self.genes))
        knockdown[gene_idx] = KNOCKDOWN_RESIDUAL
        return resample(out, knockdown, self.rng, keep_library=False)


def predictor(run_dir: Path | str, genes: list[str], *args, **kwargs) -> Predictor:
    """See `Predictor`; kept as the function the scripts and checks call."""
    return Predictor(run_dir, genes, *args, **kwargs)
