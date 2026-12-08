"""Fetch or verify the ten checksummed publisher files used by the merged study."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import urlopen


HERE = Path(__file__).resolve().parent


def fetch(url):
    try:
        with urlopen(url, timeout=60) as response:
            return response.read()
    except (URLError, TimeoutError):
        # Native curl can use the system certificate store on Windows.
        executable = shutil.which("curl")
        if not executable:
            raise
        return subprocess.check_output([executable, "--fail", "--silent", "--show-error",
                                        "--location", "--max-time", "90", url])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--include-holdout", action="store_true",
                        help="also supply the four whole graphs used in the storage supplement")
    args = parser.parse_args()
    entries = json.loads((HERE / "sources.json").read_text(encoding="utf8"))
    if args.include_holdout:
        entries.update(json.loads((HERE / "holdout_sources.json").read_text(encoding="utf8")))
    for name, row in entries.items():
        path = HERE.parent / name
        if path.exists() or args.verify_only:
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Existing source hash mismatch: {name}")
        else:
            data = fetch(row["url"])
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Publisher content hash mismatch: {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
                temp.write(data)
            Path(temp.name).replace(path)
        print(f"Verified {name}", flush=True)


if __name__ == "__main__":
    main()
