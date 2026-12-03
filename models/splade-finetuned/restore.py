"""Restore the saved SPLADE checkpoint into a fresh prediction run."""

import argparse
import shutil
import tempfile
from pathlib import Path


PACKAGE = Path(__file__).resolve().parent
REPOSITORY = PACKAGE.parents[1]
CHECKPOINT_NAME = "splade_ft_81e6e8f33bcc13b56efadf30b3289bffcc01d3080df27d7ae6b58e603ca6be4c"
NEGATIVES_NAME = "splade-negatives-3b78653f7de1f06f9c17cd643c3cb4524c21a61f1c298ff0db1948e310d8ebb0.json"
WEIGHTS_BYTES = 438_080_896


def restore(output: Path) -> None:
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory. This one already exists: {output}")
    checkpoint = PACKAGE / "checkpoint"
    weights = checkpoint / "model.safetensors"
    if not weights.is_file() or weights.stat().st_size != WEIGHTS_BYTES:
        raise ValueError("The checkpoint weights are missing or incomplete. Run git lfs pull from the repository root.")

    original_run = REPOSITORY / "runs" / "splade_ft"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".splade-restore-") as temporary:
        staging = Path(temporary) / "run"
        cache = staging / "learned-sparse" / "cache"
        cache.mkdir(parents=True)
        shutil.copytree(checkpoint, cache / CHECKPOINT_NAME)
        shutil.copyfile(PACKAGE / "reproduction" / NEGATIVES_NAME, cache / NEGATIVES_NAME)
        for name in ("dev_config.json", "dev_metrics.json"):
            shutil.copyfile(original_run / name, staging / name)
        staging.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPOSITORY / "reproduce_splade_checkpoint")
    args = parser.parse_args()
    try:
        restore(args.output_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Restored the fine-tuned SPLADE checkpoint to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
