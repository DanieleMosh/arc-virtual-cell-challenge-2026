"""A trained run directory as a perturbation function for `vcc26.predict.blocks`.

For a block of sampled control cells and a target: the model predicts the target's residual
fold change from its ESM-2 features and its expression in those very cells; the run's
generic response is added; the result is applied to the cells as rate factors through the
count model, library preserved; last, the target's own gene is thinned to the CRISPRi
residual (the models do not learn it — the loss masks it out). Where `measured` holds the
target (another context perturbed it), that measured response is used instead of the model's.
Genes off the model's axis, and targets the run cannot featurise, keep the generic response.
With `neighbours`, a target nobody measured takes the mean measured response of its nearest
genes in ESM-2 space instead of the model's.
"""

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


def predictor(
    run_dir: Path | str,
    genes: list[str],
    scale: float = 1.0,
    measured: PseudobulkTable | None = None,
    checkpoint: str | None = None,
    seed: int = 0,
    device: str | None = None,
    neighbours: int = 0,
):
    run_dir = Path(run_dir)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if checkpoint is None:  # the validated one if the run had a validation fold
        checkpoint = (
            "best.ckpt" if (run_dir / "checkpoints" / "best.ckpt").exists() else "final.ckpt"
        )
    model = DeltaMLP.load_from_checkpoint(run_dir / "checkpoints" / checkpoint, map_location=device)
    model.to(device).eval()
    model_genes = (run_dir / "genes.txt").read_text().split()
    generic = np.load(run_dir / "generic.npy")
    features = np.load(run_dir / "features.npz", allow_pickle=False)
    esm = dict(zip(features["names"].astype(str), features["esm"], strict=True))
    if measured is not None and measured.genes != model_genes:
        raise ValueError("the measured table is not on the run's gene axis")
    responses = Measured(measured) if measured is not None else None
    known = responses.targets if responses is not None else set()

    cols = gene_columns(model_genes, genes)
    present = cols >= 0
    rng = np.random.default_rng(seed)

    if neighbours and responses is not None:  # measured targets with an embedding, unit-normed
        pool = sorted(known & set(esm))
        vectors = np.stack([esm[t] for t in pool])
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True).clip(1e-8)

    def response(target: str | None, expression: float) -> np.ndarray:
        """Natural-log fold change per model gene."""
        if target in known:
            return responses.get(target)
        if target not in esm:
            return generic
        if neighbours and responses is not None:  # the measured responses of the nearest genes
            similarity = vectors @ (esm[target] / np.linalg.norm(esm[target]).clip(1e-8))
            nearest = np.argsort(similarity)[-neighbours:]
            return np.mean([responses.get(pool[i]) for i in nearest], axis=0)
        batch = {
            "pert_feat": torch.from_numpy(esm[target][None, :]).to(device),
            "target_expr": torch.tensor([[expression]], dtype=torch.float32, device=device),
        }
        with torch.no_grad():
            return generic + model(batch)[0].cpu().numpy()

    def perturb(x: sp.csr_matrix, gene_idx: int | None) -> sp.csr_matrix:
        target = genes[gene_idx] if gene_idx is not None else None
        total = max(float(x.sum()), 1.0)
        on_target = float(x[:, gene_idx].sum()) if gene_idx is not None else 0.0
        lfc = np.zeros(len(genes))
        lfc[cols[present]] = response(target, np.log1p(TARGET_SUM * on_target / total))[present]
        if gene_idx is not None:
            lfc[gene_idx] = 0.0
        out = resample(x, rates(lfc, scale), rng)
        if gene_idx is None:
            return out
        knockdown = np.ones(len(genes))
        knockdown[gene_idx] = KNOCKDOWN_RESIDUAL
        return resample(out, knockdown, rng, keep_library=False)

    return perturb
