"""Check all generator and codec files without importing PyTorch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .workflow.lm_checkpoint import file_sha256


def verify_weights(directory: str | Path) -> None:
    root = Path(directory).resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    files = manifest["files"]
    expected = {pair[key] for pair in manifest["models"].values() for key in ("codec", "lm")}
    if manifest["format_version"] != 1 or not expected or set(files) != expected:
        raise ValueError("The manifest does not match the model pairs.")
    for name, info in files.items():
        path = (root / name).resolve()
        if root not in path.parents:
            raise ValueError(f"Invalid checkpoint path: {name}")
        if not path.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {name}")
        if path.stat().st_size != info["size"] or file_sha256(path) != info["sha256"]:
            raise ValueError(f"Checksum mismatch: {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    verify_weights(parser.parse_args().checkpoints)
    print("Checkpoint hashes verified.")
