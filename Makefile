.PHONY: setup data verify audit predict prep submit state-model support-set train plot holdout signatures pseudobulk replogle relations graph score review test lint fmt

# validation | final | holdout-<context> (see `make holdout`)
ROUND ?= validation
BASELINE ?= control
DATA = data/$(ROUND)
PRED ?= predictions/$(ROUND)/$(BASELINE)
# support-set context to score against locally
HOLDOUT ?= hepg2
# for BASELINE=transfer (see `make signatures`)
SIGNATURES ?= models/signatures/all.npz
# transfer: multiplier on the signature
SCALE ?= 1.0
STATE_REPO ?= arcinstitute/st-x-replogle-full
STATE_RUN ?= k562_0.99
MODEL_DIR ?= models/$(notdir $(STATE_REPO))/$(STATE_RUN)
# checkpoint under $(MODEL_DIR)/checkpoints/ (an mlp run defaults to its best.ckpt if it validated)
CKPT ?= final.ckpt
# mlp: a pseudobulk table whose targets take their measured response instead of the model's
MEASURED ?=
# mlp: RESIDUAL=1 transfers measured responses without their source's mean response
RESIDUAL ?=
# mlp: what serves a target MEASURED does not hold -- model | generic (the shared mean
# response, which beat the model on the depth-matched holdout)
FALLBACK ?= model
# mlp: MATCH=1 steers every emitted block onto the context's control profile, so a block's
# mean carries the predicted shift without the sampling error of its random draw
MATCH ?=
# mlp, with MATCH=1: RANK_SCALE moves most cells by that scale for the rank test while an
# ABSORB fraction of cells holds the block's mean at SCALE
RANK_SCALE ?=
ABSORB ?= 0.1
MLP_ARGS = $(if $(filter mlp,$(BASELINE)),--run $(MODEL_DIR)) \
           $(if $(filter mlp,$(BASELINE)),$(if $(filter file,$(origin CKPT)),,--checkpoint $(CKPT))) \
           $(if $(strip $(MEASURED)),--measured $(strip $(MEASURED))) \
           $(if $(strip $(RESIDUAL)),--residual) \
           $(if $(filter-out model,$(FALLBACK)),--fallback $(FALLBACK)) \
           $(if $(strip $(MATCH)),--match) \
           $(if $(strip $(RANK_SCALE)),--rank-scale $(strip $(RANK_SCALE)) --absorb $(ABSORB))
# direct: model output as-is | delta: control + model(target) - model(control)
MODE ?= direct
# test-time fine-tuning epochs on each context's controls before predicting it
TTFT ?= 0
# override the run's predict.toml: counts | log1p
SPACE ?=
# override the run's predict.toml: counts per cell fed to the model (0 = own depth)
TARGET_SUM ?=

# Training (Arc's support set: H1 2025 challenge data + Replogle K562/RPE1/Jurkat/HepG2)
SUPPORT_SET ?= data/support_set
SUPPORT_SET_URL = https://storage.googleapis.com/vcc_data_prod/datasets/state/competition_support_set.zip
REPLOGLE_FILES = k562_gwps.h5 k562.h5 rpe1.h5 jurkat.h5 hepg2.h5
SUPPORT_SET_FILES = competition_train.h5 $(REPLOGLE_FILES) \
                    ESM2_pert_features.pt starter.toml gene_names.csv
RUN_DIR ?= models/runs
# mlp: the pseudobulk MLP (needs `make pseudobulk`) | rgat: the relational GNN (needs `make graph`
# too) | state: Arc's VCC recipe (512-cell sets, 8-layer backbone) | state_sm: the paper's small variant
MODEL ?= state
ifeq ($(MODEL),mlp)
RUN_NAME ?= mlp--esm2-lfc--s0
MAX_STEPS ?= 3000
else ifeq ($(MODEL),rgat)
RUN_NAME ?= rgat--string--s0
MAX_STEPS ?= 3000
else
RUN_NAME ?= $(subst _,-,$(MODEL))--esm2-40k--s42
MAX_STEPS ?= 40000
endif
# The models' training table: one (context, target) pseudobulk per row, as fold changes.
PSEUDOBULK ?= models/pseudobulk/support.npz

setup: ## Install the environment, the vcc CLI and the cell-eval2 scorer
	uv sync
	uv tool install vcc-cli
	uv tool install cell-eval2

# Rounds keep separate directories: the final bundle (Oct 22) ships its own
# gene_names.csv / pert_counts.csv, which would collide in a flat data/.
# The dataset id, from `vcc datasets list`; the final bundle gets its own when it is released
DATASET ?= controls
data: ## Download and unpack the round's controls bundle (requires `vcc login`)
	mkdir -p $(DATA)
	vcc datasets download $(DATASET) -d $(DATA)
	cd $(DATA) && unzip -o "*.zip"

verify: ## Sanity-check the downloaded bundle
	uv run scripts/verify_data.py $(DATA)

ifeq ($(BASELINE),state)
predict: ## Build $(PRED).h5ad with the STATE model in $(MODEL_DIR)
	uv run --extra state scripts/predict_state.py --data $(DATA) --model-dir $(MODEL_DIR) \
		--checkpoint $(CKPT) --mode $(MODE) --ttft $(TTFT) -o $(PRED).h5ad \
		$(if $(strip $(SPACE)),--space $(strip $(SPACE))) \
		$(if $(strip $(TARGET_SUM)),--target-sum $(strip $(TARGET_SUM)))
else
predict: ## Build $(PRED).h5ad with the chosen BASELINE (control | knockdown | transfer | mlp)
	uv run scripts/predict.py $(BASELINE) --data $(DATA) -o $(PRED).h5ad \
		--signatures $(SIGNATURES) --scale $(SCALE) $(MLP_ARGS)
endif

audit: ## Pre-flight audit of $(DATA) with the entry's run and table; non-zero exit blocks packaging
	uv run scripts/audit_round.py --data $(DATA) --run $(MODEL_DIR) --scale $(SCALE) \
		--fallback $(FALLBACK) $(if $(strip $(MEASURED)),--measured $(strip $(MEASURED)))

prep: ## Validate and package $(PRED).h5ad into $(PRED).vcc, with the round's contexts and gene count
	uv run scripts/prep.py $(PRED).h5ad --data $(DATA) -o $(PRED).vcc

submit: ## Upload $(PRED).vcc to the leaderboard (2 per day)
	vcc submit $(PRED).vcc -m $(BASELINE) --wait

# Local scoring loop: a held-out support-set context becomes a bundle (its controls) plus a
# reference (its perturbed cells); predict on it like any round, then score with the
# official scorer. `make holdout` -> `make predict ROUND=holdout-hepg2 ...` -> `make score ...`.
holdout: ## Build data/holdout-$(HOLDOUT) from $(SUPPORT_SET)/$(HOLDOUT).h5
	uv run scripts/make_holdout.py $(SUPPORT_SET)/$(HOLDOUT).h5 -o data/holdout-$(HOLDOUT)

# Signatures for BASELINE=transfer: every support-set context (all.npz, for a submission),
# or all but the one being scored (`make signatures EXCLUDE=hepg2` -> not-hepg2.npz), or
# additionally without that holdout's targets (UNSEEN=1 -> not-hepg2-unseen.npz), which is
# the round's situation: 17 of the 300 validation targets occur in the support set.
SUPPORT_CONTEXTS = competition_train $(basename $(REPLOGLE_FILES))
EXCLUDE ?=
UNSEEN ?=
signatures: ## Build $(SUPPORT_SET) perturbation signatures into models/signatures/
	uv run scripts/build_signatures.py \
		$(addsuffix .h5,$(addprefix $(SUPPORT_SET)/,$(filter-out $(EXCLUDE),$(SUPPORT_CONTEXTS)))) \
		$(if $(UNSEEN),--drop-targets data/holdout-$(EXCLUDE)/pert_counts.csv) \
		-o models/signatures/$(if $(EXCLUDE),not-$(EXCLUDE)$(if $(UNSEEN),-unseen),all).npz

# Replogle et al. 2022 published pseudobulks (CC BY 4.0, doi:10.25452/figshare.plus.20029387):
# the genome-scale K562 screen, the RPE1 and the K562 essential-gene screens, ~550 MB together.
REPLOGLE ?= data/replogle
REPLOGLE_BULK = K562_gwps_raw_bulk_01 rpe1_raw_bulk_01 K562_essential_raw_bulk_01
replogle: ## Download the Replogle 2022 pseudobulk files into $(REPLOGLE)
	mkdir -p $(REPLOGLE)
	cd $(REPLOGLE) && curl -sSL -C - -o K562_gwps_raw_bulk_01.h5ad https://ndownloader.figshare.com/files/35774443
	cd $(REPLOGLE) && curl -sSL -C - -o rpe1_raw_bulk_01.h5ad https://ndownloader.figshare.com/files/35775581
	cd $(REPLOGLE) && curl -sSL -C - -o K562_essential_raw_bulk_01.h5ad https://ndownloader.figshare.com/files/35773070
	cd $(REPLOGLE) && shasum -a 256 -c $(CURDIR)/configs/replogle.sha256

NADIG ?= data/nadig
NADIG_GEO = https://ftp.ncbi.nlm.nih.gov/geo/series/GSE264nnn/GSE264667/suppl
NADIG_SCREENS = GSE264667_hepg2_raw_singlecell_01 GSE264667_jurkat_raw_singlecell_01
nadig: ## Download the Nadig 2025 HepG2/Jurkat essential-gene screens (14 GB) into $(NADIG)
	mkdir -p $(NADIG)
	cd $(NADIG) && for f in $(NADIG_SCREENS); do curl -sSL -C - -o $$f.h5ad $(NADIG_GEO)/$$f.h5ad; done
	cd $(NADIG) && shasum -a 256 -c $(CURDIR)/configs/nadig.sha256

# X-Atlas/Orion (Huang et al. 2025, CC BY-NC-SA 4.0): genome-wide screens in HCT116 and HEK293T,
# streamed shard by shard from Hugging Face (126 GB pass through, ~1.5 GB stay) — hours, resumable.
ORION ?= data/orion
ORION_BULK = HCT116_orion_bulk_01 HEK293T_orion_bulk_01
orion: ## Pseudobulk X-Atlas/Orion's two genome-wide screens into $(ORION)
	for line in HCT116 HEK293T; do uv run --extra state scripts/build_orion_bulk.py $$line \
		--genes $(SUPPORT_SET)/gene_names.csv -o $(ORION)/$${line}_orion_bulk_01.h5ad; done

# KOLF2.1J iPSC perturbation atlas (Nourreddine et al. 2026, CC BY 4.0): 11,687 expressed genes
# knocked down in 2.66M cells, streamed from Figshare by range requests (93 GB pass through,
# nothing stays but the pseudobulk) — about an hour on a 25 MB/s link, resumable.
KOLF ?= data/kolf
KOLF_BULK = KOLF_ipsc_bulk_01
kolf: ## Pseudobulk the KOLF2.1J iPSC genome-scale screen into $(KOLF)
	uv run scripts/build_kolf_bulk.py --genes $(SUPPORT_SET)/gene_names.csv -o $(KOLF)/$(KOLF_BULK).h5ad

# With the Replogle, X-Atlas, KOLF and Nadig files present, the table includes them (and says how
# many of the round's targets it then measures); without, it is the support set alone.
BULK_FILES = $(wildcard $(addsuffix .h5ad,$(addprefix $(REPLOGLE)/,$(REPLOGLE_BULK)))) \
             $(wildcard $(addsuffix .h5ad,$(addprefix $(ORION)/,$(ORION_BULK)))) \
             $(wildcard $(addsuffix .h5ad,$(addprefix $(KOLF)/,$(KOLF_BULK))))
SCREEN_FILES = $(wildcard $(addsuffix .h5ad,$(addprefix $(NADIG)/,$(NADIG_SCREENS))))
pseudobulk: ## Build the pseudobulk response table into $(PSEUDOBULK)
	uv run scripts/build_pseudobulk.py \
		$(addsuffix .h5,$(addprefix $(SUPPORT_SET)/,$(SUPPORT_CONTEXTS))) -o $(PSEUDOBULK) \
		$(if $(BULK_FILES),--replogle $(BULK_FILES)) \
		$(if $(SCREEN_FILES),--singlecell $(SCREEN_FILES)) --targets $(DATA)/pert_counts.csv \
		$(if $(UNSEEN),--drop-targets $(DATA)/pert_counts.csv)

# Gene relations for the GNN: STRING v12 human (CC BY 4.0), evidence channels as relation types,
# plus an ESM-2 similarity kNN. `make relations` downloads ~140 MB (sha256-pinned); `make graph`
# builds models/graph/string.npz on the model's gene axis (GENES: gene_names.csv or a run's genes.txt).
RELATIONS ?= data/relations
STRING_URL = https://stringdb-downloads.org/download
GRAPH ?= models/graph/string.npz
GENES ?= $(DATA)/gene_names.csv
KNN ?= 10
relations: ## Download STRING v12 human links + protein info into $(RELATIONS)
	mkdir -p $(RELATIONS)
	cd $(RELATIONS) && curl -sSL -C - -o 9606.protein.links.detailed.v12.0.txt.gz $(STRING_URL)/protein.links.detailed.v12.0/9606.protein.links.detailed.v12.0.txt.gz
	cd $(RELATIONS) && curl -sSL -C - -o 9606.protein.info.v12.0.txt.gz $(STRING_URL)/protein.info.v12.0/9606.protein.info.v12.0.txt.gz
	cd $(RELATIONS) && shasum -a 256 -c $(CURDIR)/configs/string.sha256

graph: ## Build the relation graph $(GRAPH) from $(RELATIONS) (+ ESM-2 kNN from $(SUPPORT_SET))
	uv run scripts/build_graph.py --genes $(GENES) \
		--string-links $(RELATIONS)/9606.protein.links.detailed.v12.0.txt.gz \
		--string-info $(RELATIONS)/9606.protein.info.v12.0.txt.gz \
		$(if $(wildcard $(SUPPORT_SET)/ESM2_pert_features.pt),--esm $(SUPPORT_SET)/ESM2_pert_features.pt --knn $(KNN)) \
		--targets $(DATA)/pert_counts.csv -o $(GRAPH)

score: ## Score $(PRED).h5ad against $(DATA)/real.h5ad with cell-eval2, on the leaderboard's scale
	uv run scripts/score.py $(PRED).h5ad --data $(DATA)

# Every model PR carries this: `make review ROUND=holdout-<ctx> CANDIDATES="control transfer <new>"
# [ENTRY=<leaderboard entry id>] [RUN_DIR=<run>]` -> docs/results/<png> + the markdown table.
CANDIDATES ?= control
ENTRY ?=
review: ## Figure + markdown table for scored candidates on $(ROUND), paired against the first
	uv run --extra train scripts/review.py $(ROUND) $(CANDIDATES) \
		$(if $(strip $(ENTRY)),--entry $(strip $(ENTRY))) $(if $(strip $(REVIEW_RUN)),--run $(strip $(REVIEW_RUN)))

state-model: ## Download the STATE checkpoint into $(MODEL_DIR)
	uv run --extra state scripts/download_state.py --repo $(STATE_REPO) --run $(STATE_RUN)

# 8.7 GB zip; only the training members are unpacked (~29 GB), the 2025 templates are skipped.
support-set: ## Download and unpack Arc's training support set into $(SUPPORT_SET)
	mkdir -p $(SUPPORT_SET)
	cd $(SUPPORT_SET) && curl -sSL -C - -o competition_support_set.zip $(SUPPORT_SET_URL)
	cd $(SUPPORT_SET) && unzip -o -j competition_support_set.zip \
		$(addprefix competition_support_set/,$(SUPPORT_SET_FILES))
	uv run scripts/mark_log1p.py $(addprefix $(SUPPORT_SET)/,$(REPLOGLE_FILES))

ifeq ($(MODEL),mlp)
train: ## Train the pseudobulk MLP on $(PSEUDOBULK) into $(RUN_DIR)/$(RUN_NAME); tracks to $$MLFLOW_TRACKING_URI
	uv run --extra train scripts/train_mlp.py --table $(PSEUDOBULK) \
		--esm $(SUPPORT_SET)/ESM2_pert_features.pt --output-dir $(RUN_DIR) --name $(RUN_NAME) \
		--max-steps $(MAX_STEPS) $(TRAIN_ARGS)
else ifeq ($(MODEL),rgat)
train: ## Train the relational GNN on $(PSEUDOBULK) + $(GRAPH) into $(RUN_DIR)/$(RUN_NAME)
	uv run --extra train --extra gnn scripts/train_gnn.py --table $(PSEUDOBULK) \
		--esm $(SUPPORT_SET)/ESM2_pert_features.pt --graph $(GRAPH) --output-dir $(RUN_DIR) \
		--name $(RUN_NAME) --max-steps $(MAX_STEPS) $(TRAIN_ARGS)
else
train: ## Train STATE ($(MODEL) + ESM-2 features) into $(RUN_DIR)/$(RUN_NAME); tracks to $$MLFLOW_TRACKING_URI
	uv run --extra state --extra train scripts/train_state.py --support-set $(SUPPORT_SET) \
		--output-dir $(RUN_DIR) --name $(RUN_NAME) --model $(MODEL) --max-steps $(MAX_STEPS) \
		$(TRAIN_ARGS)
endif

plot: ## Training curves + summary line of $(RUN_DIR)/$(RUN_NAME) -> docs/training/$(RUN_NAME).png
	uv run --extra train scripts/plot_metrics.py $(RUN_DIR)/$(RUN_NAME)

notebook: ## Open the introductory notebook (needs `make data` and `make replogle`)
	uv run --extra notebook --extra state --extra train jupyter lab notebooks/

test: ## Run the pipeline invariant checks (no data needed)
	uv run tests/test_pipeline.py

lint: ## Ruff lint + format check (mirrors CI)
	uv run ruff check .
	uv run ruff format --check .

fmt: ## Auto-format
	uv run ruff format .
	uv run ruff check --fix .
