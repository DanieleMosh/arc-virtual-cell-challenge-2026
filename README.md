# Arc Virtual Cell Challenge 2026

Zero-shot prediction of CRISPRi perturbation responses for the
[Arc Institute Virtual Cell Challenge 2026](https://virtualcellchallenge.org).

## The task

Given only the unperturbed (non-targeting control) expression profiles of an anonymized
cell context, predict the post-perturbation single-cell expression profiles for 300
CRISPRi knockdowns. There is no challenge training set — the task is zero-shot across
cell contexts never seen perturbed.

| | |
|---|---|
| Cell contexts | 3 per round (A/B/C validation, D/E/F final) |
| Perturbations | 300 per context, same set in all three |
| Cells per perturbation | 400 |
| Gene axis | 18,533 genes (fixed order from `gene_names.csv`) |
| Controls provided | 18,400 cells per context (46 NTC guides × 400 cells) |
| Full submission | 360,000 cells (300 × 400 × 3) |

**Key dates:** validation controls out Aug 20, 2026 · final-round controls Oct 22, 2026 ·
final entry deadline Nov 5, 2026 (23:59 UTC) · max 2 submissions/day (resets midnight UTC).

## Quickstart

```sh
make setup                     # uv sync + install the vcc CLI
vcc login --token-stdin        # token from your Credentials page
make data                      # download + unpack controls into data/
make verify                    # sanity-check the bundle
```

## Data

`make data` downloads the validation bundle (`controls.zip`, ~630 MB) into
`data/validation/` (gitignored). The final-round bundle (Oct 22) will land in
`data/final/` — each round ships its own gene list and perturbation panel:

| File | Contents |
|---|---|
| `context_{A,B,C}.h5ad` | 18,400 NTC cells × 18,533 genes, raw counts |
| `gene_names.csv` | the 18,533 gene symbols, in required column order |
| `pert_counts.csv` | the 300 target genes to predict |
| `manifest.json` | season, partition, panel id, per-context cell counts |

Control cells are model inputs only — never include them in a prediction.

## Baselines

Every prediction here is built the same way: for each context and each target gene,
sample 400 control cells of that context and apply a perturbation function
(`src/vcc26/baselines.py` — one function per baseline, the only thing a new model
needs to provide). `src/vcc26/predict.py` does the sampling and assembly.

Sampling lives in one place (`src/vcc26/sampling.py`, torch-free): `SampledSets` draws
the same cells for every consumer at a given seed. `src/vcc26/data.py` exposes them to
PyTorch/Lightning models: `ControlsDataModule(data_dir).predict_dataloader()` yields one
item per (context, target gene) — `x` is a `[400, 18533]` float tensor of sampled control
counts plus the `context`/`target_gene` labels. There is no train loader: the challenge
ships no perturbed cells.

| Baseline | What it does | Score |
|---|---|---|
| `control` | resampled controls, unperturbed — the scoring floor by construction | ~0 (not submitted) |
| `knockdown` | `control` + target gene scaled to 20% (the CRISPRi on-target effect) | pending |
| `state` | Arc's released STATE checkpoint applied to the same sampled cells (`make predict BASELINE=state`); the model's genes are overwritten with its output, the rest keep control counts | pending |

```sh
make predict BASELINE=control   # -> predictions/control.h5ad
make prep BASELINE=control      # validate locally + package -> predictions/control.vcc
make submit BASELINE=control    # upload and wait for the score (2 submissions/day)
```

## STATE

STATE's dependencies are an optional extra: `uv sync --extra state` (the `make` targets below
pass `--extra state` themselves). `make state-model` downloads Arc's released transition model
[`arcinstitute/st-x-replogle-full`](https://huggingface.co/arcinstitute/st-x-replogle-full)
(run `k562_0.99`, ~650 MB) into `models/` (gitignored); `MODEL_DIR` selects the run, so a
self-trained run directory drops in the same way. The weights are under Arc's
non-commercial State Model license — fine for personal participation; outputs are unrestricted.

`make predict BASELINE=state` runs the model directly (`src/vcc26/state.py`) on the exact
control cells `SampledSets` draws for every baseline: cells are rescaled to the model's
raw-count training depth, forward-passed in windows of `cell_set_len`, rescaled back to
each cell's library size, and merged over the model's genes. Targets outside the model's
perturbation vocabulary fall back to its control one-hot, and the batch index is fixed
to 0 (the contexts are not Replogle gem groups) — for the released checkpoints that is
all 300 targets, so out of the box this predicts the model's unperturbed profile, which
for an unseen 10x Flex context is close to its K562 training profile. The pipeline is
the point: a self-trained run directory drops into `MODEL_DIR`.

### Training

The released checkpoints cannot represent the challenge targets (one-hot perturbation
vocabulary). Arc's challenge recipe trains `state_sm` with **ESM-2 perturbation features**
on the [support set](https://storage.googleapis.com/vcc_data_prod/datasets/state/competition_support_set.zip)
(2025 H1 challenge data + Replogle K562/RPE1/Jurkat/HepG2; HepG2 is held out as the
zero-shot validation cell type, `configs/support_set.toml`). It needs a CUDA GPU and ~40 GB
of disk; `uv sync --extra state --extra train`.

```sh
make support-set SUPPORT_SET=data/support_set     # 8.7 GB download, ~29 GB unpacked
export MLFLOW_TRACKING_URI=http://127.0.0.1:5002  # optional: Lightning MLflow logging
make train RUN_NAME=state-sm--esm2-40k--s42       # -> models/runs/<RUN_NAME>/ (~hours on one GPU)
make plot RUN_NAME=...                            # -> docs/training/<RUN_NAME>.png
make predict BASELINE=state MODEL_DIR=models/runs/<RUN_NAME> SPACE=<counts|log1p>
```

`scripts/train_state.py` wraps `state tx train` with the recipe's overrides (extra Hydra
overrides pass through, e.g. `TRAIN_ARGS="data.kwargs.num_workers=4"`); the run directory
has the same layout as a released checkpoint, so it drops into `MODEL_DIR`. The support
set is log1p-transformed (`SPACE=log1p`; the H1 file at its own depth, `TARGET_SUM=0`),
and `make support-set` adds the `uns/log1p` marker the Replogle files lack, which
cell-load requires to be consistent across files.

## What a submission looks like

One `.h5ad` covering all three contexts, packaged by `vcc prep` into a `.vcc`:

```
X    360,000 cells x 18,533 genes — sparse, raw non-negative integer counts
var  gene symbols, exactly the order of gene_names.csv
obs  target_gene  context
     ABCD1        A          <- 400 rows per (target_gene, context)
     ABCD1        A
     ...
     ZNF521       C
```

No `non-targeting` rows, gene symbols only (`ADNP`, never `ADNP-1`), every perturbation
in `pert_counts.csv` in every context. `vcc prep` checks all of this locally before any
upload (`--dry-run` to only validate).

## Repository conventions

- Python 3.12, [uv](https://docs.astral.sh/uv/)-managed; minimal dependencies.
- All changes land via PRs, squash-merged into `main`.
- `make lint` (ruff check + format) must pass; CI enforces it on PRs.
- Model code lives in `src/vcc26/`; one-off tooling in `scripts/`.

## Training data candidates

- [2025 VCC dataset](https://virtualcellchallenge.org) — H1 hESC, same 10x Flex chemistry
- [Replogle et al. 2022](https://gwps.wi.mit.edu/) — genome-scale Perturb-seq, K562 + RPE1
- [Nadig et al. 2025](https://doi.org/10.1038/s41588-025-02169-3) — Jurkat + HepG2 essential-gene screens
- [Jiang et al. 2025](https://doi.org/10.1101/2024.12.12.628200) — Perturb-seq in six cancer lines
- [Tahoe-100M](https://github.com/ArcInstitute/arc-virtual-cell-atlas) — 100M cells, drug perturbations
- [scBaseCount](https://github.com/ArcInstitute/arc-virtual-cell-atlas) — 500M+ observational cells

## Links

- [Challenge site](https://virtualcellchallenge.org) · [scoring methodology](https://virtualcellchallenge.org/evaluation)
- [Arc Virtual Cell Atlas](https://github.com/ArcInstitute/arc-virtual-cell-atlas)
