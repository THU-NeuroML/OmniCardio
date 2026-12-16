"""Fit classifiers on recorded ECG and freeze them across all test conditions."""

from __future__ import annotations

import csv
import random

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from omnicardio.workflow.lead_ii_q0_data import STORAGE_SCALE, as_float
from .prepare import CLASSES, read_cache, require, write_json


def build_vgg():
    channels = 1
    blocks = []
    for width, repetitions in ((64, 2), (128, 2), (256, 3), (512, 3), (512, 3)):
        layers = []
        for _ in range(repetitions):
            layers.extend((nn.Conv1d(channels, width, 3, padding=1), nn.BatchNorm1d(width), nn.ReLU(inplace=True)))
            channels = width
        blocks.append(nn.Sequential(*layers, nn.MaxPool1d(2, stride=2)))
    return nn.Sequential(*blocks, nn.AdaptiveAvgPool1d(7), nn.Flatten(), nn.Linear(512 * 7, 4096),
                         nn.ReLU(inplace=True), nn.Dropout(0.5), nn.Linear(4096, 4096), nn.ReLU(inplace=True),
                         nn.Dropout(0.5), nn.Linear(4096, len(CLASSES)))


def build_resnet(in_channels):
    """Build the same 1D ResNet-18 backbone with a one- or twelve-lead stem."""
    class ResidualBlock(nn.Module):
        def __init__(self, incoming, outgoing, stride):
            super().__init__()
            self.path = nn.Sequential(
                nn.Conv1d(incoming, outgoing, 3, stride=stride, padding=1, bias=False),
                nn.BatchNorm1d(outgoing), nn.ReLU(inplace=True),
                nn.Conv1d(outgoing, outgoing, 3, padding=1, bias=False), nn.BatchNorm1d(outgoing),
            )
            self.shortcut = nn.Identity() if incoming == outgoing and stride == 1 else nn.Sequential(
                nn.Conv1d(incoming, outgoing, 1, stride=stride, bias=False), nn.BatchNorm1d(outgoing),
            )
            self.activation = nn.ReLU(inplace=True)

        def forward(self, inputs):
            return self.activation(self.path(inputs) + self.shortcut(inputs))

    if in_channels not in (1, 12):
        raise ValueError("Expected one observed lead or twelve input leads")
    layers = [nn.Conv1d(in_channels, 64, 7, stride=2, padding=3, bias=False),
              nn.BatchNorm1d(64), nn.ReLU(inplace=True), nn.MaxPool1d(3, stride=2, padding=1)]
    previous = 64
    for channels in (64, 128, 256, 512):
        layers.extend((ResidualBlock(previous, channels, 1 if previous == channels else 2),
                       ResidualBlock(channels, channels, 1)))
        previous = channels
    layers.extend((nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(512, len(CLASSES))))
    model = nn.Sequential(*layers)
    for layer in model.modules():
        if isinstance(layer, nn.Conv1d):
            nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
    return model


def youden_thresholds(labels, logits):
    cutoffs = []
    for truth, score in zip(labels.T, logits.T):
        fpr, tpr, thresholds = roc_curve(truth, score, drop_intermediate=False)
        balanced = tpr - fpr
        cutoffs.append(float(thresholds[np.argmax(balanced >= balanced.max() - 1e-12)]))
    return np.asarray(cutoffs)


def f1_thresholds(labels: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    """Maximize Fold 9 F1 over sigmoid cutoffs, including 0.5 in tie breaking."""
    require(labels.shape == probabilities.shape and labels.ndim == 2
            and labels.shape[1] == len(CLASSES) and np.isin(labels, (0, 1)).all()
            and np.isfinite(probabilities).all()
            and ((probabilities >= 0) & (probabilities <= 1)).all(), "Invalid validation predictions.")
    cutoffs = []
    for target, scores in zip(labels.T, probabilities.T):
        require(0 < target.sum() < len(target), "Each Fold 9 class needs positives and negatives.")
        order = np.argsort(-scores, kind="stable")
        sorted_scores = scores[order]
        ends = np.r_[np.flatnonzero(np.diff(sorted_scores) != 0), len(target) - 1]
        candidates = np.r_[sorted_scores[ends].astype(np.float64), 0.5]
        at_half = scores >= 0.5
        tp = np.r_[np.cumsum(target[order], dtype=np.int64)[ends], target[at_half].sum()]
        guesses = np.r_[ends + 1, np.count_nonzero(at_half)]
        f1 = 2 * tp / (guesses + target.sum())
        best = candidates[f1 == f1.max()]
        cutoffs.append(min(best, key=lambda value: (abs(value - 0.5), -value)))
    return np.asarray(cutoffs, dtype=np.float64)


def build_classifier(protocol):
    return build_resnet(12) if protocol == "12lead" else build_vgg()


class Records(Dataset):
    """Keep multilead data quantized in RAM until individual records are requested."""

    def __init__(self, data, rows):
        self.waveforms = data["waveforms"]
        self.labels = data["labels"]
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        wave = torch.from_numpy(self.waveforms[row])
        if wave.dtype == torch.int16:
            wave = wave.float().div_(STORAGE_SCALE)
        if wave.ndim == 1:
            wave = wave.unsqueeze(0)
        return wave, torch.from_numpy(self.labels[row]).float()


@torch.inference_mode()
def predict(model, waves, batch_size, device):
    model.eval()
    outputs = []
    for i in range(0, len(waves), batch_size):
        batch = torch.from_numpy(waves[i:i + batch_size]).to(device)
        if batch.ndim == 2:
            batch = batch.unsqueeze(1)
        outputs.append(model(batch).cpu())
    scores = torch.cat(outputs)
    require(torch.isfinite(scores).all(), "Non-finite classifier outputs")
    return scores


def fit_seed(seed, data, out, device, protocol, settings, digest):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    multilead = protocol == "12lead"
    train = np.flatnonzero(data["fold"] <= 8)
    validation = np.flatnonzero(data["fold"] == 9)
    labels = data["labels"]
    generator = None if protocol == "4s" else torch.Generator().manual_seed(seed)
    train_loader = DataLoader(Records(data, train), batch_size=settings["batch_size"],
                              shuffle=True, generator=generator)
    val_loader = DataLoader(Records(data, validation), batch_size=128 if multilead else 64)
    model = build_classifier(protocol).to(device)
    if multilead:
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
        pos_weight = None
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"])
        pos = labels[train].sum(axis=0, dtype=np.int64)
        require(np.all((pos > 0) & (pos < len(train))), "Each class needs both training labels")
        pos_weight = torch.as_tensor((len(train) - pos) / pos, dtype=torch.float32, device=device)
    train_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    val_loss = train_loss if protocol == "10s" else nn.BCEWithLogitsLoss()
    bf16 = multilead and device.type == "cuda" and torch.cuda.is_bf16_supported()
    best, best_epoch = -float("inf"), 0
    history = []
    path = out / f"best_seed{seed}.pt"
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        for inputs, targets in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                logits = model(inputs.to(device))
            loss = train_loss(logits.float(), targets.to(device))
            require(torch.isfinite(loss), "Non-finite training loss")
            loss.backward()
            optimizer.step()
        model.eval()
        predictions = []
        total = 0.0
        with torch.inference_mode():
            for inputs, targets in val_loader:
                logits = model(inputs.to(device))
                total += float(val_loss(logits, targets.to(device))) * len(targets)
                predictions.append(logits.cpu())
        logits = torch.cat(predictions)
        truth = labels[validation]
        auc = float(roc_auc_score(truth, logits.numpy(), average="macro"))
        val_bce = total / len(validation)
        history.append({"epoch": epoch, "validation_bce": val_bce, "validation_macro_auroc": auc})
        score = auc if multilead else -val_bce
        if score > best:
            best, best_epoch = score, epoch
            if protocol == "10s":
                cutoffs = f1_thresholds(truth, logits.sigmoid().numpy())
            else:
                cutoffs = youden_thresholds(truth, logits.numpy())
            tmp = path.with_suffix(".tmp")
            torch.save({"epoch": epoch, "seed": seed, "state_dict": model.state_dict(), "protocol": protocol,
                        "thresholds": cutoffs.tolist(), "clean_sha256": digest}, tmp)
            tmp.replace(path)
        print(f"seed={seed} epoch={epoch} val_bce={val_bce:.6f} val_auc={auc:.6f} best={best_epoch}", flush=True)
        if settings.get("patience") and epoch - best_epoch >= settings["patience"]:
            break
    write_json(out / f"history_seed{seed}.json", history)


def class_scores(labels, scores, thresholds):
    predicted = scores >= thresholds
    truth = labels.astype(bool)
    tp, tn = (truth & predicted).sum(axis=0), (~truth & ~predicted).sum(axis=0)
    positive = truth.sum(axis=0)
    require(np.all((positive > 0) & (positive < len(labels))), "Each test class needs both labels")
    sensitivity = tp / positive
    specificity = tn / (len(labels) - positive)
    return {"accuracy": (tp + tn) / len(labels), "sensitivity": sensitivity, "specificity": specificity,
            "balanced_accuracy": 0.5 * (sensitivity + specificity),
            "auroc": roc_auc_score(labels, scores, average=None),
            "auprc": average_precision_score(labels, scores, average=None),
            "f1": 2 * tp / (positive + predicted.sum(axis=0))}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_conditions(data, out, digest, protocol, clean_only):
    keep = data["fold"] == 10
    clean = as_float(data["waveforms"][keep])
    conditions = {"real12" if protocol == "12lead" else "clean": clean}
    if not clean_only:
        generated = read_cache(out / "generated.npz")
        require(generated.pop("clean_sha256").item() == digest, "Clean dataset changed after generation")
        for key in ("ecg_id", "patient_id", "window"):
            require(np.array_equal(generated.pop(key), data[key][keep]), "Generation and test rows differ")
        for name, waves in generated.items():
            require(waves.shape == clean.shape and waves.dtype == np.float32 and np.isfinite(waves).all(),
                    f"Bad test condition: {name}")
            if protocol == "12lead":
                require(np.array_equal(waves[:, 1], clean[:, 1]), f"Measured Lead II changed in {name}")
            conditions[name] = waves
    return conditions


def evaluate(args, data, device, out, digest, seeds):
    conditions = test_conditions(data, out, digest, args.protocol, args.clean_only)
    labels = data["labels"][data["fold"] == 10]
    rows, thresholds = [], []
    model = build_classifier(args.protocol).to(device)
    for seed in seeds:
        checkpoint = torch.load(out / "classifiers" / f"best_seed{seed}.pt", map_location="cpu", weights_only=True)
        require(checkpoint["protocol"] == args.protocol and checkpoint["clean_sha256"] == digest
                and checkpoint["seed"] == seed, "Classifier and prepared data differ")
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        cutoffs = np.asarray(checkpoint["thresholds"])
        thresholds.extend({"seed": seed, "class": c, "threshold": t, "fit_fold": 9,
                           "scale": "probability" if args.protocol == "10s" else "logit"}
                          for c, t in zip(CLASSES, cutoffs))
        for name, waves in conditions.items():
            logits = predict(model, waves, args.batch_size, device)
            scores = logits.sigmoid().numpy() if args.protocol == "10s" else logits.numpy()
            metrics = class_scores(labels, scores, cutoffs)
            for i, label in enumerate((*CLASSES, "macro")):
                values = {k: float(v.mean() if label == "macro" else v[i]) for k, v in metrics.items()}
                rows.append({"condition": name, "class": label, "seed": seed, **values})
    summary = []
    ddof = 0 if args.protocol == "4s" else 1
    for name in conditions:
        for label in (*CLASSES, "macro"):
            selected = [r for r in rows if r["condition"] == name and r["class"] == label]
            row = {"condition": name, "class": label, "seeds": len(selected)}
            for metric in metrics:
                values = [r[metric] for r in selected]
                row[metric] = float(np.mean(values))
                row[metric + "_sd"] = float(np.std(values, ddof=ddof)) if len(values) > 1 else 0.0
            summary.append(row)
            if label == "macro":
                print(f"{name} macro AUROC = {row['auroc']:.5f}")
    write_csv(out / "thresholds.csv", thresholds)
    write_csv(out / "metrics_by_seed.csv", rows)
    write_csv(out / "metrics.csv", summary)
