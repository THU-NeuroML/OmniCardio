"""Recompute metrics on CPU from saved per-task waveform files."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml

from omnicardio.workflow.evaluation import evaluate_saved_tasks


def main(config: dict) -> None:
    predictions_dir = Path(config["predictions_dir"])
    paths = sorted(predictions_dir.glob("*.pt"))
    if not paths:
        raise FileNotFoundError(f"No task prediction files found in {predictions_dir}")

    output_dir = Path(config["output"]["dir"])
    output_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(message)s", force=True,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(output_dir / "eval.log", encoding="utf-8"),
        ],
    )
    with (output_dir / "config.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False, allow_unicode=True)
    logging.info("Cache=%s | task_files=%d | device=cpu", predictions_dir, len(paths))

    summary = evaluate_saved_tasks(
        paths, output_dir, max_shift_samples=config["evaluation"]["max_shift_samples"],
        protocol=config["evaluation"].get("protocol", "generation"),
    )
    logging.info("Metric recomputation complete | examples=%d", summary["num_examples"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recompute metrics from saved waveform predictions on CPU.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as file:
        main(yaml.safe_load(file))
