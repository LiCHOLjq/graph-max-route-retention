"""Exercise numerical, exact routing, and gradient checks with deliberate perturbations."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from projection_audit import projection_errors
from workloads import verify_frozen_arrays


ROOT = Path(__file__).resolve().parent


def expect_rejection(action, message):
    try:
        action()
    except ValueError as exc:
        if message not in str(exc):
            raise AssertionError(f"Unexpected reason: {exc}") from exc
    else:
        raise AssertionError(f"Perturbation accepted: {message}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "inputs")
    parser.add_argument("--report", type=Path, default=ROOT / "results" / "trained_vjp.json")
    args = parser.parse_args()
    records = json.loads(args.report.read_text(encoding="utf-8"))["runs"]
    difference = projection_errors(records, args.inputs)
    corrupt = deepcopy(records)
    corrupt[0]["modes"]["physical_naive"]["projection_W_grad_relative_l2"] = 0.0
    expect_rejection(lambda: projection_errors(corrupt, args.inputs), "projection_W_grad_relative_l2")
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch) / "inputs"
        shutil.copytree(args.inputs, directory)
        path = directory / "cora.npz"
        with np.load(path, allow_pickle=False) as source:
            original = {k: source[k] for k in source.files}
        for name, reason in (("upstream", "outside numerical tolerance"),
                             ("training_loss", "outside numerical tolerance"),
                             ("x_bit1", "cora.npz/x_bit1")):
            changed = original[name].copy()
            if name == "upstream":
                where = np.unravel_index(np.abs(changed).argmax(), changed.shape)
                changed[where] *= 1.05
            elif name == "training_loss":
                changed[...] += 0.001
            else:
                changed[0, 0] = 1 - changed[0, 0]
            np.savez_compressed(path, **{**original, name: changed})
            expect_rejection(lambda: verify_frozen_arrays(directory), reason)
    print(f"Verified six VJPs (largest ratio difference {difference:.3g}); "
          "rejected changed upstream, loss, discrete feature and projection-gradient result.")


if __name__ == "__main__":
    main()
