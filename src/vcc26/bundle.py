"""Load a challenge controls bundle (one round: validation or final)."""

from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import pandas as pd

DEFAULT_CELLS_PER_PERT = 400


@dataclass(frozen=True)
class Bundle:
    root: Path
    genes: list[str]
    perts: dict[str, int]  # target_gene -> cells to predict
    contexts: list[str]

    @classmethod
    def load(cls, root: Path | str) -> "Bundle":
        root = Path(root)
        genes = pd.read_csv(root / "gene_names.csv").iloc[:, 0].tolist()
        perts_df = pd.read_csv(root / "pert_counts.csv")
        n_cells = perts_df.get("n_cells", pd.Series(DEFAULT_CELLS_PER_PERT, index=perts_df.index))
        perts = dict(zip(perts_df["target_gene"], n_cells.astype(int), strict=True))
        contexts = [p.stem.removeprefix("context_") for p in sorted(root.glob("context_*.h5ad"))]
        return cls(root, genes, perts, contexts)

    def prep_args(self) -> list[str]:
        """This round's contexts and gene count, as `vcc prep` must be told them.

        Its defaults are the validation round's (A,B,C; 18,533 genes), and it rejects any other
        context label outright — the final round's D,E,F included.
        """
        return ["--contexts", ",".join(self.contexts), "--expected-gene-dim", str(len(self.genes))]

    def load_controls(self, context: str) -> ad.AnnData:
        adata = ad.read_h5ad(self.root / f"context_{context}.h5ad")
        if list(adata.var_names) != self.genes:
            raise ValueError(f"context {context}: var_names do not match gene_names.csv")
        return adata
