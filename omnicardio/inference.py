"""Load paired CardioCodec and CardioLM weights and generate normalized waveforms."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .cardiocodec.inference import load_frozen_codec
from .cardiolm.inference import load_frozen_lm, prepare_condition_layout
from .cardiolm.tasks import Task, TaskSpec
from .contracts import Modality
from .checkpoints import verify_weights


_MODALITIES = {"ppg": Modality.PPG, "abp": Modality.BP, "ecg": Modality.ECG}
_LENGTHS = {"small": 500, "medium": 500, "large": 1250}
_FINETUNED = {
    "medium_ppg_imputation": ("impute", "ppg", "ppg"),
    "medium_ecg_imputation": ("impute", "ecg", "ecg"),
    "medium_ppg_to_ecg": ("translate", "ppg", "ecg"),
    "medium_ppg_to_abp": ("translate", "ppg", "abp"),
}
MODELS = (*_LENGTHS, *_FINETUNED, "extra")


class OmniCardio:
    """Single-target generation at 125 Hz. Use the lead_ii_q0 workflow for twelve leads."""

    def __init__(self, name, codec, model, device):
        if name not in MODELS:
            raise ValueError(f"Unknown model {name!r}. Choose from {MODELS}.")
        model.config.assert_codec_compatible(codec.config)
        self.name = name
        self.model = model.eval()
        self.codec = codec.eval()
        self.device = torch.device(device)
        self.length = 1250 if name in ("large", "extra") else 500
        if (model.config.num_tasks == 4) != (name == "extra"):
            raise ValueError("Check the continuation model and its configuration.")

    @classmethod
    def from_pretrained(cls, name: str, checkpoint_dir="checkpoints", device="cuda"):
        """Load one of the released generator and codec pairs."""
        if name not in MODELS:
            raise ValueError(f"Unknown model {name!r}. Choose from {MODELS}.")
        root = Path(checkpoint_dir)
        if name in _LENGTHS:
            family, codec = "cardiolm", name
        else:
            family, codec = "finetuned", "large" if name == "extra" else "medium"
        return cls(name, load_frozen_codec(root / "cardiocodec" / f"{codec}.pt", device),
                   load_frozen_lm(root / family / f"{name}.pt", device), device)

    @torch.inference_mode()
    def generate(
        self,
        inputs: dict[str, torch.Tensor],
        target: str,
        task: str,
        draws: int = 1,
        seed: int = 42,
        draw_batch: int = 1,
        return_draws: bool = False,
        draw_seeds: list[int] | None = None,
    ) -> torch.Tensor:
        """Decode one greedy waveform or sample multiple waveforms at temperature 1.

        Inputs are normalized [batch, time] signals. Supply only the observed prefix
        for continuation. Imputation expects the missing samples already set to -1.
        Returns CPU waveforms [batch, time] or [batch, draws, time]. The caller
        handles rescaling and retaining observed samples after imputation.
        Pass one seed per draw batch to reproduce an existing sampling schedule.
        """
        if not inputs or set(inputs).difference(_MODALITIES) or target not in _MODALITIES:
            raise ValueError("Use a nonempty subset of ppg, abp and ecg and a valid target.")
        if task not in ("impute", "denoise", "translate", "continue"):
            raise ValueError("Expected impute, denoise, translate or continue.")
        if draws < 1 or draw_batch < 1:
            raise ValueError("draws and draw_batch must be positive.")
        if draw_seeds is not None and len(draw_seeds) != (draws + draw_batch - 1) // draw_batch:
            raise ValueError("Expected one seed for each batch of draws.")
        if (task == "continue") != (self.name == "extra"):
            raise ValueError("Use extra for continuation and a restoration model for other tasks.")
        if self.name in _FINETUNED:
            mode, source, dest = _FINETUNED[self.name]
            if task != mode or target != dest or set(inputs) != {source}:
                raise ValueError(f"{self.name} supports only {mode} from {source} to {dest}.")
        keys = sorted(inputs, key=_MODALITIES.get)
        signals = {key: torch.as_tensor(inputs[key], dtype=torch.float32) for key in keys}
        shape = signals[keys[0]].shape
        if len(shape) != 2 or min(shape) < 1 or any(x.shape != shape for x in signals.values()):
            raise ValueError("All signals must have the same non-empty [batch, time] shape.")
        if not all(torch.isfinite(x).all() for x in signals.values()):
            raise ValueError("Signals must be finite.")
        batch, length = shape
        stride = self.codec.config.compression_factor
        if task == "continue":
            if length >= self.length or length % stride:
                raise ValueError(f"Prefix length must be a multiple of {stride} below {self.length}.")
            start = length
        else:
            if length != self.length:
                raise ValueError(f"{self.name} requires {self.length} samples per signal.")
            start = 0
        spec = TaskSpec(Task[task.upper()], _MODALITIES[target], tuple(_MODALITIES[k] for k in keys))
        segments = [[{"modality": int(_MODALITIES[k]), "waveform": signals[k][i], "start_sample": 0}
                     for k in keys] for i in range(batch)]
        layout = prepare_condition_layout(
            segments, self.codec, [self.length // stride] * batch, self.device,
            num_codebooks=self.model.config.num_codebooks,
        )
        rng = torch.Generator(device=self.device).manual_seed(seed) if draws > 1 else None
        outputs = []
        for offset in range(0, draws, draw_batch):
            if draw_seeds is not None and rng is not None:
                rng.manual_seed(draw_seeds[offset // draw_batch])
            count = min(draw_batch, draws - offset)
            expanded = {k: v.repeat_interleave(count, dim=0) if torch.is_tensor(v) else v
                        for k, v in layout.items()} if count > 1 else layout
            targets = torch.full((batch * count,), int(spec.target_modality),
                                 dtype=torch.long, device=self.device)
            codes = self.model.generate_cached(
                expanded, targets, torch.full_like(targets, int(spec.task)),
                torch.full_like(targets, start), (self.length - start) // stride, stride,
                sample=draws > 1, temperature=1.0, generator=rng,
            )
            decoded = self.codec.decode_codes(codes, targets)
            outputs.append(decoded.reshape(batch, count, self.length - start).cpu())
        result = torch.cat(outputs, dim=1)
        if not torch.isfinite(result).all():
            raise FloatingPointError("Decoded a non-finite waveform.")
        return result if return_draws else result.double().mean(dim=1).float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--verify", action="store_true", help="Check files and exit.")
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--input", type=Path, help="NPZ of normalized arrays with keys ppg, abp or ecg.")
    parser.add_argument("--output", type=Path, help="Destination .npy")
    parser.add_argument("--target", choices=_MODALITIES)
    parser.add_argument("--task", choices=["denoise", "impute", "translate", "continue"])
    parser.add_argument("--draws", type=int, default=1)
    parser.add_argument("--draw-batch", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--return-draws", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify_weights(args.checkpoints)
        print("Checkpoint hashes verified.")
        return
    if not all([args.model, args.input, args.output, args.target, args.task]):
        parser.error("Generation requires --model, --input, --output, --target and --task.")
    model = OmniCardio.from_pretrained(args.model, args.checkpoints, args.device)
    with np.load(args.input, allow_pickle=False) as data:
        inputs = {k: torch.from_numpy(data[k]) for k in data.files}
    output = model.generate(inputs, args.target, args.task, args.draws, args.seed,
                            args.draw_batch, args.return_draws)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, output.numpy(), allow_pickle=False)


if __name__ == "__main__":
    main()
