"""Download a COIL MS MARCO passage checkpoint released by the authors."""

import argparse
import hashlib
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from urllib.error import URLError
from urllib.request import urlopen


HOST = "boston.lti.cs.cmu.edu/luyug/coil"
# hn was trained with mined hard negatives; base uses BM25 negatives only.
CHECKPOINTS = {
    "hn": "msmarco-psg-hn/hn-checkpoint.tar.gz",
    "base": "msmarco-psg/model-checkpoint.tar.gz",
}
NEEDED = {"config.json", "model.pt", "pytorch_model.bin", "model.safetensors"}


def download(path: str, target: Path) -> None:
    errors = []
    for scheme in ("https", "http"):
        url = f"{scheme}://{HOST}/{path}"
        print(f"Downloading {url}", flush=True)
        try:
            with urlopen(url, timeout=60) as response, target.open("wb") as handle:
                expected = response.headers.get("Content-Length")
                shutil.copyfileobj(response, handle, 1024 * 1024)
            if expected is not None and target.stat().st_size != int(expected):
                raise OSError("The download is incomplete")
            return
        except (URLError, OSError) as error:
            errors.append(f"{url}: {error}")
    raise RuntimeError("Could not download the checkpoint.\n" + "\n".join(errors))


def extract(archive: Path, folder: Path) -> None:
    """Copy only the model files, so archive paths never choose where data is written."""
    with tarfile.open(archive) as tar:
        files = [member for member in tar.getmembers() if member.isfile()]
        roots = [PurePosixPath(member.name).parent for member in files if PurePosixPath(member.name).name == "model.pt"]
        if len(roots) != 1:
            raise RuntimeError(f"Expected one model.pt in the archive, found {len(roots)}")
        folder.mkdir(parents=True, exist_ok=True)
        for member in files:
            path = PurePosixPath(member.name)
            if path.parent == roots[0] and path.name in NEEDED:
                with tar.extractfile(member) as source, (folder / path.name).open("wb") as handle:
                    shutil.copyfileobj(source, handle, 1024 * 1024)
                print(f"Extracted {folder / path.name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", choices=CHECKPOINTS, default="hn")
    parser.add_argument("--output-dir", type=Path, default=Path("external/COIL/checkpoints"))
    args = parser.parse_args()
    folder = args.output_dir / args.checkpoint
    if (folder / "model.pt").is_file():
        print(f"Using {folder}")
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=args.output_dir) as temporary:
            archive = Path(temporary) / "checkpoint.tar.gz"
            download(CHECKPOINTS[args.checkpoint], archive)
            print(f"Archive SHA-256: {hashlib.sha256(archive.read_bytes()).hexdigest()}")
            staging = Path(temporary) / "model"
            extract(archive, staging)
            if folder.exists():
                shutil.rmtree(folder)
            staging.replace(folder)
    except (RuntimeError, OSError, tarfile.TarError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Checkpoint ready in {folder}")


if __name__ == "__main__":
    main()
