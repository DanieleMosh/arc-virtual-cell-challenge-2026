.PHONY: setup data verify lint fmt

setup: ## Install the environment and the vcc CLI
	uv sync
	uv tool install vcc-cli

# Rounds keep separate directories: the final bundle (Oct 22) ships its own
# gene_names.csv / pert_counts.csv, which would collide in a flat data/.
data: ## Download and unpack the validation controls bundle (requires `vcc login`)
	mkdir -p data/validation
	vcc datasets download controls -d data/validation
	cd data/validation && unzip -o controls.zip

verify: ## Sanity-check the downloaded bundle
	uv run scripts/verify_data.py data/validation

lint: ## Ruff lint + format check (mirrors CI)
	uv run ruff check .
	uv run ruff format --check .

fmt: ## Auto-format
	uv run ruff format .
	uv run ruff check --fix .
