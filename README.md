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

## Start here

New to the problem, or to single-cell data? **[`notebooks/01-the-data-and-the-task.ipynb`](notebooks/01-the-data-and-the-task.ipynb)**
walks from the files Arc ships to the tensor a model consumes and the file it must produce —
no model is trained or called. It renders on GitHub with its figures; to run it yourself,
`make data` (the round's controls) and `make replogle` (a published screen, for the response
sections), then `make notebook`.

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
| `control` | resampled controls, unperturbed | ~-0.30 (inferred, see below) |
| `knockdown` | `control` + target gene scaled to 20% (the CRISPRi on-target effect) | **-0.3026** (entry `rxjggqgi5qLWzslKJphl`) |
| `state` | Arc's released STATE checkpoint applied to the same sampled cells (`make predict BASELINE=state`); the model's genes take its output, the rest keep control counts | identical to `control` by construction — the checkpoint covers none of the 300 targets, see below |
| `transfer` | cross-context signature transfer: each sampled cell is moved by the target's mean log-fold response across the training contexts that perturbed it (`make signatures`), or by the generic CRISPRi response for targets none did | pending |
| `mlp` | the pseudobulk MLP (`make train MODEL=mlp`): ESM-2 features of the target -> its fold change per gene beyond the mean response, applied to the sampled cells through the count model; targets a training context perturbed can take their measured response instead (`MEASURED=`) | pending |

```sh
make predict BASELINE=control   # -> predictions/control.h5ad
make prep BASELINE=control      # validate locally + package -> predictions/control.vcc
make submit BASELINE=control    # upload and wait for the score (2 submissions/day)
```

### Signature transfer

`make signatures` streams the support set (`SUPPORT_SET`) once and stores, per target,
the mean log1p(CP10k) delta between its cells and the file's controls, averaged across
the files (= cell lines) that perturbed it with weights capped at 500 cells, plus the
generic response (mean over all targets): `models/signatures/all.npz`. `EXCLUDE=hepg2`
leaves a context out so that `make score ROUND=holdout-hepg2 BASELINE=transfer
SIGNATURES=models/signatures/not-hepg2.npz` is honest. `SCALE=` shrinks or stretches the
signature. The signature is applied as per-gene rate factors through the count model
(`src/vcc26/counts.py`): the sampled cells keep their own counts, decreases are thinned and
increases added as Poisson counts, so the prediction keeps real count noise — rounding a
shifted profile instead invents or erases DE genes on the sparse majority of the axis. This is the pseudobulk-and-residual recipe the 2025 top three converged on,
and the yardstick every STATE variant has to beat under the 2026 scorer.

### How big a submission is

The controls are ~32% dense, so *every* submission — control, knockdown, a trained model —
is 360,000 x 18,533 at ~2.1e9 nonzeros: **15.5 GiB** as float32 CSR, 16.7 GB on disk.

`make predict` streams that to the .h5ad one 400-cell block at a time
(`vcc26.predict.write_prediction`), so it runs in a couple of GiB. It used to build the
whole matrix in memory via `sp.vstack` + `ad.concat` and was SIGKILLed on an 18 GiB
laptop — exit 137, no traceback.

`vcc prep` does not stream: it reads the whole matrix and needs **~22 GiB** even on its
cheapest no-copy path. So packaging and submitting need a bigger machine than predicting
does, and 20+ GiB of free disk for the .h5ad and the .vcc side by side. The CLI's
`vcc/sizing.py` is the authority on both numbers (and on the 4.75e9-nonzero hard cap,
which we are well under).

## The pseudobulk MLP

A small model built for what the scorer pays for. Its training rows are **pseudobulks** —
one per (cell line, target): the target's summed counts as counts per 10k, against the same
for that line's controls (`make pseudobulk` -> `models/pseudobulk/support.npz`,
`src/vcc26/pseudobulk.py`). The label is the log fold change **minus the mean response** of the
training rows, since the leaderboard's zero is the mean response; the inputs are the target's
ESM-2 embedding (PCA-256, so any gene symbol can be predicted) and its expression in the
context's controls (`src/vcc26/features.py`). `DeltaMLP` (`src/vcc26/model.py`, Lightning) maps
one to the other through a rank-64 head; the loss masks the target's own gene, which the DE
metrics drop and the count model sets by rule.

```sh
make replogle                                         # optional but decisive: Replogle 2022 pseudobulks (~550 MB)
make pseudobulk SUPPORT_SET=...                       # the training table, once
uv run scripts/eval_deltas.py models/pseudobulk/support.npz --esm SUPPORT_SET/ESM2_pert_features.pt
                                                      # yardsticks: generic / signature / ridge
make train MODEL=mlp TRAIN_ARGS="--fold 0"            # validates on unseen targets -> val_pearson
make train MODEL=mlp RUN_NAME=mlp--holdout TRAIN_ARGS="--fold none --exclude hepg2 \
    --drop-targets data/holdout-hepg2/pert_counts.csv"   # honest run for the local scorer
make predict ROUND=holdout-hepg2 BASELINE=mlp MODEL_DIR=models/runs/mlp--holdout
make score   ROUND=holdout-hepg2 BASELINE=mlp
make train MODEL=mlp RUN_NAME=mlp--all TRAIN_ARGS="--fold none"   # everything, for a submission
make predict BASELINE=mlp MODEL_DIR=models/runs/mlp--all MEASURED=models/pseudobulk/support.npz
```

The support set alone perturbs ~250 genes, 17 of them among a round's 300 targets. `make replogle`
adds the published pseudobulks of [Replogle et al. 2022](https://doi.org/10.25452/figshare.plus.20029387)
(CC BY 4.0): the genome-scale K562 screen, RPE1 and K562 essential screens — ~9,800 distinct
targets, a measured response for most of a round's panel (`make pseudobulk` prints the count). They measure
~8k of the axis' genes (`measured` masks the rest out of the loss and the metric) and replace the
support-set contexts cut from the same experiments. `MEASURED=` at predict time uses those measured
responses directly for the targets that have one; the model covers the rest.

Model selection is `val_pearson` (`src/vcc26/evaluate.py`): on validation targets that no
training context saw, the correlation between predicted and true fold change after the
context's true mean response is removed from both. A constant profile scores 0 there, as it
does on the leaderboard; `scripts/eval_deltas.py` prints the references a model must beat on
the same folds. Training uses CUDA when there is one (`accelerator="auto"`), needs no
dataloader workers, and tracks to MLflow when `MLFLOW_TRACKING_URI` is set.

**Training a fallback network for unmeasured targets.** A target no source measured reaches the
network with an all-zero signature, which almost no training row has. `--augment 1.0
--augment-blank-signature 1.0 --augment-max-lambda 0` (`src/vcc26/augment.py`) adds one
half-weight copy of every training row with its signature zeroed, so the network learns that
regime too. Without `--augment-max-lambda 0` the synthetic rows instead interpolate toward a
response-class representative (k-means within each context). That variant scored the same, so
the plain copies are the default recipe. Validation rows are never augmented. Judge any change
here on a holdout whose targets were dropped from the table (`UNSEEN=1`), because otherwise the
fallback never runs.

```sh
make train MODEL=mlp RUN_NAME=mlp--sig--k256--copyblank TRAIN_ARGS="--fold none --pert-signature \
    --response-k 256 --dropout 0.5 --augment 1.0 --augment-blank-signature 1.0 --augment-max-lambda 0"
```

`--arch conv|gru|transformer` (`src/vcc26/sequence.py`) swaps the MLP body for a 1-D
convolution, a bidirectional GRU or a small transformer, which read the input vector as a
sequence and keep the same low-rank head. `--layers` sets the MLP's depth. None of these beat the
two-layer MLP on the holdouts, because the input is a PCA score vector, not a sequence.

Predicted fold changes become counts through `src/vcc26/counts.py`: the sampled control cells
keep their own counts, decreases are binomially thinned, increases added as Poisson counts in
proportion to cell depth, the library size is preserved, and the target's own gene is thinned
to the CRISPRi residual. Rounding a rescaled smooth profile instead — what our STATE path did
— makes a *perfect* mean prediction call ~10,000 false DE genes against real controls.

## STATE

STATE's dependencies are an optional extra: `uv sync --extra state` (the `make` targets below
pass `--extra state` themselves). `make state-model` downloads Arc's released transition model
[`arcinstitute/st-x-replogle-full`](https://huggingface.co/arcinstitute/st-x-replogle-full)
(run `k562_0.99`, ~650 MB) into `models/` (gitignored); `MODEL_DIR` selects the run, so a
self-trained run directory drops in the same way. The weights are under Arc's
non-commercial State Model license — fine for personal participation; outputs are unrestricted.

`make predict BASELINE=state` runs the model directly (`src/vcc26/state.py`) on the exact
control cells `SampledSets` draws for every baseline: cells go to the run's expression
space (`predict.toml` in the run directory, written by `make train`: log1p at each cell's
own depth for the support-set runs; the released checkpoints have none and are raw counts
at 1300 per cell — `SPACE=`/`TARGET_SUM=` override), are forward-passed in windows of
`cell_set_len`, clipped to [0, 14] in log space, rescaled back to each cell's library
size, and merged over the model's genes. `CKPT=` picks the checkpoint (`final.ckpt`,
`step=20000.ckpt`, ...).

Every target must be in the model's perturbation vocabulary; the run prints
`targets covered: N/300` and refuses otherwise (`--allow-missing` falls back to the
control embedding, i.e. an unperturbed prediction — all the released checkpoints can do,
their vocabulary being one-hot over Replogle genes).

Two knobs address the failure a zero-shot context exposes — the decoder cannot reconstruct
a cell line it never saw, so the raw output carries a reconstruction offset (thousands of
spurious DE genes shared by every target) on top of the perturbation effect:

- `TTFT=<epochs>` — Arc's test-time fine-tuning: before predicting a context, tune the
  model on that context's control cells (controls → controls under the control embedding,
  lr 1e-5), then restore the weights for the next context. This teaches the decoder the
  new context; the perturbation effect rides on top.
- `MODE=delta` — keep the control cell and add only `model(x, target) − model(x, control)`
  in model space, so the offset cancels. Without TTFT what survives is close to nothing
  (a silent prediction, see *Scoring*); with it, a second opinion on the direct output.

Score every variant locally first (*Local scoring loop*).

### Training

The released checkpoints cannot represent the challenge targets (one-hot perturbation
vocabulary). Arc's challenge recipe (its training Colab) trains `model=state` — 512-cell
sets, hidden 768, an 8-layer backbone — with **ESM-2 perturbation features**
on the [support set](https://storage.googleapis.com/vcc_data_prod/datasets/state/competition_support_set.zip)
(2025 H1 challenge data + Replogle K562/RPE1/Jurkat/HepG2; HepG2 is held out as the
zero-shot validation cell type, `configs/support_set.toml`). It needs a CUDA GPU and ~40 GB
of disk; `uv sync --extra state --extra train`.

```sh
make support-set SUPPORT_SET=data/support_set     # 8.7 GB download, ~29 GB unpacked
export MLFLOW_TRACKING_URI=http://127.0.0.1:5002  # optional: Lightning MLflow logging
make train MODEL=state                            # -> models/runs/state--esm2-40k--s42/ (~hours on one GPU)
make plot RUN_NAME=...                            # -> docs/training/<RUN_NAME>.png
make predict BASELINE=state MODEL_DIR=models/runs/<RUN_NAME> TTFT=1   # space from predict.toml
```

`scripts/train_state.py` wraps `state tx train` with the recipe's overrides (extra Hydra
overrides pass through, e.g. `TRAIN_ARGS="training.batch_size=8"` if 512-cell sets do not
fit the GPU; `MODEL=state_sm` is the paper's small variant our first run used); the run directory
has the same layout as a released checkpoint, so it drops into `MODEL_DIR`, plus a
`predict.toml` saying the support set is log1p-transformed at each cell's own depth.
`make support-set` adds the `uns/log1p` marker the Replogle files lack, which
cell-load requires to be consistent across files.

## Scoring

Measured, not assumed — from the scorer's own source
([`ArcInstitute/cell-eval2`](https://github.com/ArcInstitute/cell-eval2), public) and from
the `knockdown` submission on 2026-09-06.

The overall score is the **unweighted mean of six metrics**, each normalized as
`(u - b) / (r - b)` (`score.py`): **0 is the baseline, 1 the replicate ceiling.**

Four of the six are differential-expression metrics, and they are scored on the genes the
prediction *calls significant* — **with the target's own gene anti-joined out**
(`metrics/direction.py`: "Scored set = {g : p_adj_pred(g) < alpha} INTERSECT {in_denom},
with the target gene removed"; the on-target-excluded frame is what "ALL ELEVEN
chance-corrected metrics read"). Declining to call a gene is not neutral: a null or zero
predicted log2FC "stays in the denominator and counts as a miss", and at `n_pred = 0` the
scored fidelity-yield form evaluates to **0.0**, deliberately — the source rejects the
alternative because it "rewards an under-calling model for calling less".

So a prediction that perturbs only the on-target gene has its entire signal deleted before
scoring and then calls nothing, which is the worst case rather than a neutral one:

| | |
|---|---|
| `knockdown` overall | **-0.3026**, rank 647 |
| of which DE direction fidelity | **-1.7075** — 94% of the deficit |
| the other five, summed | -0.108 |
| overall with fidelity at baseline | -0.0180 |

Verified locally on the validation controls: a `knockdown` block yields **zero**
significant off-target genes, exactly as a control-vs-control null does, and the target
gene's removal shrinks the library by only 0.002-0.02%. The model calls nothing, and
nothing scores 0 against a baseline that calls something.

**The lever this identifies:** producing a plausible set of off-target DE calls with
better-than-chance direction is worth far more than getting the on-target gene right. The
on-target gene is worth nothing at all in four of the six metrics.

## Local scoring loop

Leaderboard slots are two a day, and `val_loss` (an energy distance on the HepG2 holdout) says
nothing about the competition metric. So every candidate is scored locally first, with the
official scorer, on a support-set context the model never saw: its control cells become a
bundle exactly like a round's, its perturbed cells the reference.

```sh
make holdout HOLDOUT=hepg2 SUPPORT_SET=data/support_set          # -> data/holdout-hepg2/{context_hepg2.h5ad,gene_names.csv,pert_counts.csv,real.h5ad}
make predict ROUND=holdout-hepg2 BASELINE=control                # any predictor, unchanged
make score   ROUND=holdout-hepg2 BASELINE=control                # cell-eval2, vcc2026 scale -> predictions/holdout-hepg2/control.scores/scored.csv
```

`make holdout` samples up to 300 targets with >= 30 perturbed cells (the support-set contexts hold
68 targets each, 40-100 cells apiece), up to 400 cells each, and up to
18,400 controls (the challenge's numbers), converting the support set's log1p values back to
integer counts. `make score` (`scripts/score.py`, cell-eval2 installed by `make setup`) builds
the holdout's "real bundle" once — the scorer's own mean-response baseline and replicate
anchor, `cell-eval2 baseline` + `prep-real-bundle` — then runs the prediction (with the
bundle's controls appended, as the scorer requires) and scores it against that bundle. The
`from_replicate` column is the leaderboard's scale: 0 is the mean-response baseline, 1 a
replicate. (Against a real bundle cell-eval2 nulls `from_baseline`'s `avg_score` on purpose;
`from_replicate` is the enrolled one.) `control` should land well below 0 (it calls no DE
genes); nothing goes to the leaderboard without a positive local aggregate.
HepG2 is the run's zero-shot holdout (`configs/support_set.toml`); use `HOLDOUT=jurkat` for
a second opinion only with a model that did not train on Jurkat.

## The relational GNN

`DeltaRGAT` (`src/vcc26/gnn.py`, PyTorch Geometric's `RGATConv`) is the MLP's successor on the
same table, folds and metric: nodes are the model's genes, edges the typed relations of a
`Graph` (`src/vcc26/graph.py`): STRING v12's evidence channels — `experimental`, `database`,
`coexpression`, `textmining`, score ≥ 700 — and `similar_protein`, an ESM-2 cosine kNN. Node
features are the gene's ESM-2 components and its expression in the batch's context (batches
are drawn within one context, so the graph is encoded once per batch); after message passing
the target's node vector scores every gene bilinearly, with a learned per-gene readout vector,
gain and bias. `--layers 0` is the no-message-passing baseline through the same readout;
`--relations` and `--node-features` are the ablation axes. A trained run drops into
`make predict BASELINE=mlp MODEL_DIR=…` unchanged (`run.toml` names the model; the predictor
encodes each context once before its blocks).

```sh
make relations                                   # STRING v12 human, ~140 MB, sha256-pinned
make graph GENES=models/runs/<mlp run>/genes.txt SUPPORT_SET=...   # -> models/graph/string.npz
make train MODEL=rgat TRAIN_ARGS="--fold 0 --layers 2"              # val_pearson on unseen targets
make train MODEL=rgat TRAIN_ARGS="--fold 0 --layers 0"              # the graph's value = the gap
```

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

## Final round

The final bundle (Oct 22) brings new contexts (D/E/F), its own `gene_names.csv` and its own
panel, and final predictions get **no leaderboard feedback** — a coverage or packaging bug is
invisible from a score, so every safeguard is local and runs before anything is built. Nothing
below assumes validation's shape. Rehearsed end to end on a synthetic stand-in: contexts D/E/F,
a shuffled gene list with genes dropped and added, and a panel mixing measured, unmeasured and
off-axis targets.

```sh
make data   ROUND=final DATASET=<id from `vcc datasets list`>   # -> data/final/
make verify ROUND=final                                  # its own manifest.json; fails on a stale val download
make audit  ROUND=final MODEL_DIR=<run> MEASURED=<table> SCALE=1.5   # <- before anything is built
make predict ROUND=final BASELINE=mlp MODEL_DIR=<run> MEASURED=<table> SCALE=1.5 MATCH=1 RANK_SCALE=5
make prep   ROUND=final BASELINE=mlp                     # passes the round's contexts and gene count
make submit ROUND=final BASELINE=mlp
```

`make audit` is what substitutes for the leaderboard. It loads the actual bundle, run directory
and measured table and reports what the prediction is really made of: which branch of
`Predictor.response` each target takes (the measured lookup, the model, or the shared generic
response), how much of the control-cell expression sits on bundle genes the model's axis lacks,
and whether a sample of targets emits a non-zero, finite, unclipped response. **It exits
non-zero on a violation, and nothing is packaged until it exits 0.**

- `MATCH=1 SCALE=1.5 RANK_SCALE=5` (absorb 0.1) is the known-good recipe: decoupled emission,
  0.1580 on the board against 0.1373 for matched ×3.5 ([docs/submissions.md](docs/submissions.md)).
  `SCALE` is the block mean the expression metrics read; `RANK_SCALE` is the per-cell shift the
  rank test reads. Do not change them on submission day.
- `FALLBACK` chooses what serves a target the measured table does not hold, and the choice
  depends on which run you ship. Measured on the depth-matched holdout with every target on the
  fallback: a **signature-trained** run (`--pert-signature --response-k 256`) scores **+0.019**,
  the shared generic response −0.034, untouched controls −0.045, and a sequence-only run −0.049.
  So ship a signature-trained run (`run.toml` says `pert_signature = true`; its `features.npz`
  carries the signatures, and `Predictor.features` reads them) and keep the default
  `FALLBACK=model`; use `generic` only if no such run is available. Expect a handful of affected targets: K562 GWPS alone covers 272/300
  validation targets, and with the two Orion screens it was 300/300. `make audit` prints the
  policy in force and names the affected symbols.
- **Record every submission in [docs/submissions.md](docs/submissions.md).** The leaderboard
  displays only a team's *latest* entry, and `vcc status` answers only for that one, so the
  file is the history. Never spend a slot re-submitting an old recipe just to change what the
  board displays.
- **Two submissions per UTC day**, final deadline **Nov 5 23:59 UTC** (`vcc whoami` prints it).
  **Only the team's last final entry is judged**, and no score is shown, so submit the known-good
  recipe once and submit nothing after it — a probe or a `vcc sample` would replace it. The final
  phase needs `vcc` ≥ 0.3.0 (`uv tool upgrade vcc-cli`): an older `prep` does not record the
  contexts and the file fails only at scoring.
- **Replacing the recipe without a leaderboard.** The local holdouts are the only feedback, and a
  swap is a one-way bet on the judged entry. A candidate replaces `dec-r5-m1.5` only if, on the
  Jurkat-panel holdout at the round's depth (20k UMI), its paired six-metric gain is above
  **+0.01** with the bootstrap interval clear of zero, and the H1 round-like holdout agrees in
  sign. Change one thing at a time; a tie or a smaller gain keeps the incumbent. The Jurkat
  panel is the proxy to trust: when the two holdouts disagreed, the board sided with it.
- The round's `pert_counts.csv` carries only `target_gene`; `Bundle.load` defaults to 400 cells
  per perturbation, so nothing downstream may assume an `n_cells` column.

### If `make audit` fails

| Failure | Meaning | Action |
|---|---|---|
| off-axis expression mass > 5% | the bundle ships genes the model's axis lacks, so they keep their control value | rebuild the table on the bundle's axis (`make pseudobulk ROUND=final`) |
| a target emits an all-zero response | wrong checkpoint, zeroed generic, or an empty axis intersection | check `MODEL_DIR`/`CKPT` and that `genes.txt` overlaps `gene_names.csv`; **do not submit** |
| measured coverage < 80% | the panel's symbols miss the sources' (symbol drift), not new biology | diff the panel against the table's targets; rebuild with the round's `pert_counts.csv` |
| clipped > 2% | responses rail at `MAX_ABS_LFC` (3.0) at this scale | leave the scales; a railing response is a table bug |
| `make verify` says partition `val` | a stale validation download | `rm -rf data/final && make data ROUND=final` |

### Rehearsing the unmeasured path

On every holdout so far each target was measured, so the fallback never fired. To score it,
build a table that deliberately omits the holdout's panel:

```sh
make holdout HOLDOUT=hepg2 UMI_PER_CELL=20100
make pseudobulk PSEUDOBULK=models/pseudobulk/support-unseen-hepg2.npz ROUND=holdout-hepg2 UNSEEN=1
make predict ROUND=holdout-hepg2 BASELINE=mlp MODEL_DIR=<run> \
     MEASURED=models/pseudobulk/support-unseen-hepg2.npz SCALE=1.5 MATCH=1 RANK_SCALE=5 FALLBACK=generic \
     PRED=predictions/holdout-hepg2/unseen-generic
# ... the same with FALLBACK=model, plus BASELINE=control, then `make score` and `make review`
```

## Repository conventions

- Python 3.12, [uv](https://docs.astral.sh/uv/)-managed; minimal dependencies.
- All changes land via PRs, squash-merged into `main`.
- `make lint` (ruff check + format) and `make test` must pass; CI enforces both on PRs.
- `tests/test_pipeline.py` holds the invariants a submission depends on (the control
  baseline is the sampled cells untouched; a baseline only changes what it claims to).
  It builds its own synthetic bundle, so it needs no downloaded data.
- Model code lives in `src/vcc26/`; one-off tooling in `scripts/`.
- **Every PR that trains a model carries its training curves**: `make plot RUN_NAME=<run>` →
  `docs/training/<run>.png` (train/val loss, every `val_*` metric with its best step) plus the summary
  line it prints. Any architecture: the plot reads the Lightning CSV and picks metrics up by prefix.
- **Every PR that trains, tunes or submits a model carries its results review**: `make review
  ROUND=holdout-<ctx> CANDIDATES="control <yardstick> <model>" [ENTRY=<entry id>]` renders
  `docs/results/<round>--<model>.png` (committed) and prints the two tables the PR template asks
  for. The review is the same for every architecture — it only reads what `make score` wrote —
  so models stay comparable: each score with a 95% bootstrap interval over the scored targets,
  and a *paired* comparison against the baseline on the same targets (mean gain, its interval,
  share of targets won). Leaderboard entries go in the table too, never in tracked files.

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
