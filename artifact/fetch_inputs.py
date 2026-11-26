"""Fetch the six exact benchmark inputs, or verify previously provisioned files."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

INPUTS = Path(__file__).resolve().parent / "inputs"


def fetch(record, directory, verify_only):
    path = directory / record["file"]
    expected = record["sha256"]
    if path.exists():
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Existing {path.name} has the wrong SHA-256")
        return
    if verify_only:
        raise FileNotFoundError(path.name)
    request = Request(record["url"], headers={"User-Agent": "graph-pooling-repro/1"})
    with NamedTemporaryFile(dir=directory, delete=False) as target:
        temporary = Path(target.name)
    try:
        digest = sha256()
        with urlopen(request, timeout=45) as response, temporary.open("wb") as output:
            while chunk := response.read(65536):
                digest.update(chunk)
                output.write(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Downloaded {path.name} has the wrong SHA-256")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--directory", type=Path, default=INPUTS)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    for record in json.loads((INPUTS / "sources.json").read_text("utf-8")):
        fetch(record, args.directory, args.verify_only)
        print("Verified", record["file"])


if __name__ == "__main__":
    main()
