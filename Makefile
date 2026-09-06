.PHONY: setup data verify calls predict prep submit state-model lint fmt

ROUND ?= validation
BASELINE ?= control
DATA = data/$(ROUND)
PRED = predictions/$(BASELINE)
STATE_REPO ?= arcinstitute/st-x-replogle-full
STATE_RUN ?= k562_0.99
MODEL_DIR ?= models/$(notdir $(STATE_REPO))/$(STATE_RUN)

setup: ## Install the environment and the vcc CLI
	uv sync
	uv tool install vcc-cli

# Rounds keep separate directories: the final bundle (Oct 22) ships its own
# gene_names.csv / pert_counts.csv, which would collide in a flat data/.
data: ## Download and unpack the validation controls bundle (requires `vcc login`)
	mkdir -p $(DATA)
	vcc datasets download controls -d $(DATA)
	cd $(DATA) && unzip -o "*.zip"

verify: ## Sanity-check the downloaded bundle
	uv run scripts/verify_data.py $(DATA)

calls: ## Count the off-target DE genes $(BASELINE) calls — run before spending a slot
	uv run scripts/de_calls.py $(BASELINE) --data $(DATA)

ifeq ($(BASELINE),state)
predict: ## Build $(PRED).h5ad with the STATE model in $(MODEL_DIR)
	uv run --extra state scripts/predict_state.py --data $(DATA) --model-dir $(MODEL_DIR) -o $(PRED).h5ad
else
predict: ## Build $(PRED).h5ad with the chosen BASELINE
	uv run scripts/predict.py $(BASELINE) --data $(DATA) -o $(PRED).h5ad
endif

prep: ## Validate and package $(PRED).h5ad into $(PRED).vcc
	vcc prep $(PRED).h5ad -g $(DATA)/gene_names.csv --perts $(DATA)/pert_counts.csv -o $(PRED).vcc -f

submit: ## Upload $(PRED).vcc to the leaderboard (2 per day)
	vcc submit $(PRED).vcc -m $(BASELINE) --wait

state-model: ## Download the STATE checkpoint into $(MODEL_DIR)
	uv run --extra state scripts/download_state.py --repo $(STATE_REPO) --run $(STATE_RUN)

lint: ## Ruff lint + format check (mirrors CI)
	uv run ruff check .
	uv run ruff format --check .

fmt: ## Auto-format
	uv run ruff format .
	uv run ruff check --fix .
