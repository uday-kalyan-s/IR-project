"""Download the published Task 4b files by experiment stage."""

import argparse
import hashlib
import tempfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from ir_project.data import COLLECTION, DEV, GOLD, TEST, TRAIN, read_queries


OFFICIAL = "https://gitlab.com/checkthat_lab/clef2025-checkthat-lab/-/raw/main/task4/subtask_4b"
MIRROR = "https://raw.githubusercontent.com/faerber-lab/Claim2Source/master/dataset"
CORPUS_BLOB = "9b02fb82772f74685c204e58d611fa81d5205022"
QUERY_COUNTS = {TRAIN: 12_853, DEV: 1_400, TEST: 1_446, GOLD: 1_446}


def download(name: str, folder: Path) -> None:
    path = folder / name
    if path.is_file():
        print(f"Using {path}", flush=True)
        return
    sources = [OFFICIAL] if name == GOLD else [OFFICIAL, MIRROR]
    errors = []
    for source in sources:
        temporary = None
        try:
            with urlopen(f"{source}/{name}", timeout=30) as response:
                content = response.read()
            if name == COLLECTION:
                git_header = f"blob {len(content)}\0".encode("ascii")
                if hashlib.sha1(git_header + content).hexdigest() != CORPUS_BLOB:
                    raise ValueError("The download does not match the published paper collection")
            with tempfile.NamedTemporaryFile(dir=folder, suffix=".download", delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(content)
            if name != COLLECTION:
                count = len(read_queries(temporary, labeled=name != TEST))
                if count != QUERY_COUNTS[name]:
                    raise ValueError(f"Expected {QUERY_COUNTS[name]:,} rows, found {count:,}")
            temporary.replace(path)
            print(f"Downloaded {path}", flush=True)
            return
        except (URLError, OSError, ValueError, UnicodeError) as error:
            errors.append(f"{source}: {error}")
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    raise RuntimeError(f"Could not download {name}. Copy it from the course data folder into {folder}.\n" + "\n".join(errors))


def fetch_stage(stage: str, data_dir: Path, *, include_train: bool = True) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    dev_files = [COLLECTION, TRAIN, DEV] if include_train else [COLLECTION, DEV]
    for name in {"dev": dev_files, "test": [TEST], "score": [GOLD]}[stage]:
        download(name, data_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["dev", "test", "score"])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    try:
        fetch_stage(args.stage, args.data_dir)
    except RuntimeError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
