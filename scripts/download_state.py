"""Download one STATE transition-model run directory from Hugging Face.

Usage: uv run --extra state scripts/download_state.py [--repo REPO] [--run RUN]
(or `make state-model STATE_REPO=... STATE_RUN=...`)
"""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "arcinstitute/st-x-replogle-full"
RUN = "k562_0.99"
SKIP = ["*/eval_*/*", "*/best.ckpt", "*/last.ckpt", "*/version_0/*", "*/wandb_path.txt"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=REPO)
    parser.add_argument("--run", default=RUN)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args()

    local_dir = args.models_dir / args.repo.split("/")[-1]
    snapshot_download(
        args.repo, local_dir=local_dir, allow_patterns=[f"{args.run}/*"], ignore_patterns=SKIP
    )
    print(f"model dir: {local_dir / args.run}")


if __name__ == "__main__":
    main()
