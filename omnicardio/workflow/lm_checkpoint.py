"""File publication and recovery for the journaled LM training strategy."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import pickle
import re


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def publish_last(source: Path, last: Path) -> None:
    """Use the already serialized archive as an atomic rolling checkpoint."""
    temporary = last.with_name(last.name + ".link.tmp")
    temporary.unlink(missing_ok=True)
    os.link(source, temporary)
    os.replace(temporary, last)


def resolve_journal_resume(checkpoint_dir: Path, resume: str | Path, load) -> Path:
    """Find the committed epoch after a crash between archive and last publication."""
    last = checkpoint_dir / "last.pt"
    if Path(resume).resolve() != last.resolve():
        raise ValueError("Journaled resume must name the run's own last.pt.")
    archives = []
    for path in checkpoint_dir.glob("epoch_*.pt"):
        match = re.fullmatch(r"epoch_([1-9][0-9]*)\.pt", path.name)
        if match is not None:
            archives.append((int(match[1]), path))
    last_epoch = 0
    if last.exists():
        try:
            checkpoint = load(last)
        except (EOFError, OSError, RuntimeError, pickle.UnpicklingError):
            if not archives:
                raise
        else:
            last_epoch = journal_epoch(checkpoint)
    if archives:
        epoch, latest = max(archives)
        if epoch >= last_epoch:
            if journal_epoch(load(latest)) != epoch:
                raise ValueError(f"Checkpoint epoch does not match archive name: {latest}")
            return latest
    if not last_epoch:
        raise FileNotFoundError(f"No committed LM checkpoint in {checkpoint_dir}")
    return last


def journal_epoch(checkpoint: dict) -> int:
    epoch = checkpoint.get("completed_epochs")
    record = checkpoint.get("epoch_metrics", {})
    if type(epoch) is not int or epoch < 1 or record.get("epoch") != epoch:
        raise ValueError("Checkpoint has no valid epoch metrics for journal recovery.")
    return epoch


def write_epoch_metrics(path: Path, records: list[dict]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
    os.replace(temporary, path)


def recover_epoch_metrics(path: Path, checkpoint: dict, *, include_baseline: bool) -> list[dict]:
    """Discard rows beyond the restored weights and replay a missing final row."""
    epoch = journal_epoch(checkpoint)
    first = 0 if include_baseline else 1
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            records = [json.loads(line) for line in stream]
    else:
        records = []
    records = [record for record in records if record["epoch"] < epoch]
    if [record["epoch"] for record in records] != list(range(first, epoch)):
        raise ValueError(f"Noncontiguous epoch metrics before restored epoch {epoch}: {path}")
    records.append(checkpoint["epoch_metrics"])
    write_epoch_metrics(path, records)
    return records
