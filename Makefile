.PHONY: setup data verify predict prep submit lint fmt

ROUND ?= validation
BASELINE ?= control
DATA = data/$(ROUND)
PRED = predictions/$(BASELINE)

setup: ## Install the environment and the vcc CLI
	uv sync
	uv tool install vcc-cli

# Rounds keep separate directories: the final bundle (Oct 22) ships its own
# gene_names.csv / pert_counts.csv, which would collide in a flat data/.
data: ## Download and unpack the validation controls bundle (requires `vcc login`)
	mkdir -p $(DATA)
	vcc datasets download controls -d $(DATA)
	cd $(DATA) && unzip -o controls.zip

verify: ## Sanity-check the downloaded bundle
	uv run scripts/verify_data.py $(DATA)

predict: ## Build $(PRED).h5ad with the chosen BASELINE
	uv run scripts/predict.py $(BASELINE) --data $(DATA) -o $(PRED).h5ad

prep: ## Validate and package $(PRED).h5ad into $(PRED).vcc
	vcc prep $(PRED).h5ad -g $(DATA)/gene_names.csv --perts $(DATA)/pert_counts.csv -o $(PRED).vcc -f

submit: ## Upload $(PRED).vcc to the leaderboard (2 per day)
	vcc submit $(PRED).vcc -m $(BASELINE) --wait

lint: ## Ruff lint + format check (mirrors CI)
	uv run ruff check .
	uv run ruff format --check .

fmt: ## Auto-format
	uv run ruff format .
	uv run ruff check --fix .
