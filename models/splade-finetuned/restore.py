"""Restore the saved SPLADE checkpoint into a fresh prediction run."""

import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path


PACKAGE = Path(__file__).resolve().parent
REPOSITORY = PACKAGE.parents[1]
CHECKPOINT_NAME = "splade_ft_81e6e8f33bcc13b56efadf30b3289bffcc01d3080df27d7ae6b58e603ca6be4c"
NEGATIVES_NAME = "splade-negatives-3b78653f7de1f06f9c17cd643c3cb4524c21a61f1c298ff0db1948e310d8ebb0.json"
WEIGHTS_BYTES = 438_080_896
CHECKPOINT_FILES = ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json")


def _download_checkpoint(repo_id: str, revision: str | None) -> Path:
    try:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import HfHubHTTPError
    except ImportError as error:
        raise RuntimeError("Install huggingface_hub to restore from Hugging Face.") from error

    try:
        return Path(snapshot_download(
            repo_id=repo_id, repo_type="model", revision=revision, allow_patterns=list(CHECKPOINT_FILES),
        ))
    except HfHubHTTPError as error:
        raise RuntimeError(
            f"Could not download {repo_id}. Check the repo ID, revision, and your Hugging Face access."
        ) from error


def _verify_checkpoint(checkpoint: Path) -> None:
    checksums = dict(
        (path, digest) for digest, path in (
            line.split(maxsplit=1) for line in (PACKAGE / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
        )
    )
    for name in CHECKPOINT_FILES:
        path = checkpoint / name
        expected = checksums[f"checkpoint/{name}"]
        if name == "model.safetensors":
            digest = hashlib.sha256()
            with path.open("rb") as file:
                for block in iter(lambda: file.read(1024 * 1024), b""):
                    digest.update(block)
            matches = digest.hexdigest() == expected
        else:
            content = path.read_bytes()
            # Git can convert text files to CRLF on a Windows checkout.
            matches = any(
                hashlib.sha256(data).hexdigest() == expected
                for data in (content, content.replace(b"\r\n", b"\n"))
            )
        if not matches:
            raise ValueError(f"Checkpoint checksum mismatch for {name}. Use the original saved SPLADE checkpoint.")


def restore(output: Path, *, hf_repo: str | None = None, hf_revision: str | None = None) -> None:
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory. This one already exists: {output}")
    if hf_revision is not None and hf_repo is None:
        raise ValueError("--hf-revision requires --hf-repo.")
    checkpoint = _download_checkpoint(hf_repo, hf_revision) if hf_repo is not None else PACKAGE / "checkpoint"
    weights = checkpoint / "model.safetensors"
    if not weights.is_file() or weights.stat().st_size != WEIGHTS_BYTES:
        message = "The checkpoint weights are missing or incomplete."
        if hf_repo is None:
            message += " Run git lfs pull or pass --hf-repo."
        raise ValueError(message)

    original_run = REPOSITORY / "runs" / "splade_ft"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".splade-restore-") as temporary:
        staging = Path(temporary) / "run"
        cache = staging / "learned-sparse" / "cache"
        cache.mkdir(parents=True)
        model_dir = cache / CHECKPOINT_NAME
        model_dir.mkdir()
        for name in CHECKPOINT_FILES:
            shutil.copyfile(checkpoint / name, model_dir / name)
        _verify_checkpoint(model_dir)
        shutil.copyfile(PACKAGE / "reproduction" / NEGATIVES_NAME, cache / NEGATIVES_NAME)
        for name in ("dev_config.json", "dev_metrics.json"):
            shutil.copyfile(original_run / name, staging / name)
        staging.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPOSITORY / "reproduce_splade_checkpoint")
    parser.add_argument("--hf-repo", help="download the checkpoint from a Hugging Face model repo (owner/name)")
    parser.add_argument("--hf-revision", help="Hugging Face revision, preferably the model commit hash")
    args = parser.parse_args()
    try:
        restore(args.output_dir, hf_repo=args.hf_repo, hf_revision=args.hf_revision)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Restored the fine-tuned SPLADE checkpoint to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
