"""Train a STATE transition model on Arc's support set, tracked in MLflow.

Arc's Virtual Cell Challenge recipe (its training Colab): `model=state` — 512-cell sets,
hidden 768, an 8-layer Llama backbone, one-layer encoders — with ESM-2 perturbation
features, so any gene symbol is representable at inference; trained on `.X` (18,080 genes,
`output_space=all`) with the energy distance. `--model state_sm` is the paper's small
variant (128-cell sets, 672 hidden, 4 layers), which our first run used. Wraps
`state tx train`; extra arguments are passed through as Hydra overrides (e.g.
`training.batch_size=8` if 512-cell sets do not fit the GPU).

Usage: MLFLOW_TRACKING_URI=... uv run --extra state --extra train scripts/train_state.py \
           --support-set DIR --output-dir DIR [--name NAME] [--model state|state_sm]
           [--max-steps N] [overrides...]
"""

import argparse
import os
from pathlib import Path

TOML = Path(__file__).resolve().parents[1] / "configs" / "support_set.toml"
EXPERIMENT = "vcc-2026/state"


def recipe(
    support_set: Path, toml: Path, output_dir: Path, name: str, max_steps: int, model: str
) -> list[str]:
    return [
        f"data.kwargs.toml_config_path={toml}",
        "data.kwargs.pert_col=target_gene",
        "data.kwargs.control_pert=non-targeting",
        "data.kwargs.batch_col=batch_var",  # the only batch column all six files share
        f"data.kwargs.perturbation_features_file={support_set / 'ESM2_pert_features.pt'}",
        f"model={model}",
        f"training.max_steps={max_steps}",
        "use_wandb=false",
        f"output_dir={output_dir}",
        f"name={name}",
    ]


def resolve_toml(support_set: Path, run_dir: Path) -> Path:
    """Copy of the tracked TOML with the dataset path filled in, kept next to the run."""
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / TOML.name
    out.write_text(TOML.read_text().replace("SUPPORT_SET", str(support_set)))
    return out


def track_in_mlflow(experiment: str, run_name: str, tracking_uri: str) -> None:
    """Add an MLFlowLogger to the loggers `state tx train` builds (CSV stays on)."""
    import state.tx.utils as utils
    from lightning.pytorch.loggers import MLFlowLogger

    build = utils.get_loggers

    def get_loggers(*args, **kwargs):
        mlflow = MLFlowLogger(
            experiment_name=experiment, run_name=run_name, tracking_uri=tracking_uri
        )
        return [*build(*args, **kwargs), mlflow]

    utils.get_loggers = get_loggers


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--support-set", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--name", default="state--esm2-40k--s42")
    parser.add_argument("--model", default="state", choices=["state", "state_sm"])
    parser.add_argument("--max-steps", type=int, default=40_000)
    parser.add_argument("--experiment", default=EXPERIMENT)
    parser.add_argument(
        "--no-ram", action="store_true", help="fetch cells from h5 (cell-load default), not RAM"
    )
    parser.add_argument("overrides", nargs="*", help="extra Hydra overrides")
    args = parser.parse_args()

    from state.__main__ import load_hydra_config
    from state._cli import run_tx_train

    from vcc26 import ramfetch
    from vcc26.state import write_predict_toml

    support_set, output_dir = args.support_set.resolve(), args.output_dir.resolve()
    run_dir = output_dir / args.name
    toml = resolve_toml(support_set, run_dir)
    # The support set is log1p of raw counts at each cell's own depth; tell `predict` so.
    write_predict_toml(run_dir, space="log1p", target_sum=0)
    overrides = (
        recipe(support_set, toml, output_dir, args.name, args.max_steps, args.model)
        + args.overrides
    )
    if uri := os.environ.get("MLFLOW_TRACKING_URI"):
        track_in_mlflow(args.experiment, args.name, uri)
    if not args.no_ram:
        ramfetch.install()
    run_tx_train(load_hydra_config("tx", overrides))


if __name__ == "__main__":
    main()
