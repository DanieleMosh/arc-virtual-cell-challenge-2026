.PHONY: setup data verify lint fmt

setup: ## Install the environment and the vcc CLI
	uv sync
	uv tool install vcc-cli

data: ## Download and unpack the validation controls bundle (requires `vcc login`)
	mkdir -p data
	vcc datasets download controls -d data
	cd data && unzip -o controls.zip

verify: ## Sanity-check the downloaded bundle
	uv run scripts/verify_data.py data

lint: ## Ruff lint + format check (mirrors CI)
	uv run ruff check .
	uv run ruff format --check .

fmt: ## Auto-format
	uv run ruff format .
	uv run ruff check --fix .
