# Working rules for this repository

Read the README for what the code does; this file is how changes land.

## Process
- Every change is a PR, squash-merged into `main`; bite-sized, readable by an ML engineer.
- Dependency changes (`pyproject.toml` + `uv.lock`) go in their own deps-only PR; code PRs never touch the lockfile.
- `make lint` and `make test` must pass (CI runs both). New behaviour gets a `check_*` in `tests/test_pipeline.py` on synthetic data.
- No data, model weights, predictions, tokens, host names or leaderboard scores in tracked files. Scores live in PR comments/bodies; the only tracked result artifacts are the figures under `docs/` and the submission log `docs/submissions.md`.
- Sources of truth are official: Arc's docs and repos, Hugging Face, PyPI, the published papers' records — never other private repos.

## Training a model (any architecture)
- Train on the CUDA box, never on a laptop; `make train MODEL=<name>` is the single entrypoint and logs a Lightning CSV (`metrics.csv`) plus MLflow when `MLFLOW_TRACKING_URI` is set. Log `train_loss`, `val_loss` and every validation metric as `val_<name>` — the plot picks them up by that prefix.
- A new architecture subclasses `DeltaModel` (`forward(batch)` only) and is registered in `vcc26.predictor.model_class`;
  a graph model gets its context through `Predictor.enter`. Every planted-signal check in `tests/` must pass before GPU time.
- Validation must mirror the round: targets unseen in every training context (`vcc26.evaluate.folds`), and a held-out context for the honest holdout (`--exclude`).
- An input derived from the training table (a target's responses elsewhere, similarity edges) leaves the row's own context out — otherwise the label sits in the input. And anything that adapts to the *context* is judged on a held-out context with the scorer, never on target folds: a fold's contexts are all training contexts, and a gain there did not survive H1.
- The PR that adds or changes a model carries **`make plot RUN_NAME=<run>`** → `docs/training/<run>.png` (train/val loss, each `val_*` metric with its best step) and the printed summary line. Say over how many seeds the validation number held.

## Reporting results (any architecture)
- Score locally before spending a leaderboard slot: `make holdout` → `make predict ROUND=holdout-<ctx>` → `make score`. The scorer must run with its GPU backend on the box (`uv tool install "cell-eval2[gpu,gpudge]"`, CUDA torch); the CPU fallback is ~100x slower and changes the DE numbers.
- The PR carries **`make review ROUND=holdout-<ctx> CANDIDATES="control <yardstick> <model>" [ENTRY=<id>]`** → `docs/results/<round>--<model>.png` and its two tables (scores with bootstrap intervals over targets; paired gains over the baseline on the same targets). The PR template has the sections; fill them, with one sentence on which metric moved and whether the paired interval excludes 0.
- Result comments and PR bodies are TL;DR bullets: what moved, by how much, the decision (submit / no slot), then the required tables and figures. No prose breakdowns.
- Leaderboard entries: 2 per UTC day; submit from a machine with the token in its keychain; name the entry after the candidate; add its row to `docs/submissions.md`. Never re-submit an old recipe just to change what the board displays.
