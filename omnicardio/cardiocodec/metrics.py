# Author: Zheyu Wang
"""Waveform reconstruction and codebook usage metrics."""

import torch

from scipy.stats import ks_2samp


def get_rmse_per_sample(pred, target):
    """[B,L] -> [B]"""
    rmse_per_sample = (pred - target).square().mean(dim=-1).sqrt()
    return rmse_per_sample


def get_mae_per_sample(pred, target):
    mae_per_sample = (pred - target).abs().mean(dim=-1)
    return mae_per_sample


def get_pearson_per_sample(pred, target):
    pred_centered = pred - pred.mean(dim=-1, keepdim=True) # [B,L] - [B,1]
    target_centered = target - target.mean(dim=-1, keepdim=True)
    pred_norm = pred_centered.square().sum(dim=-1).sqrt()
    target_norm = target_centered.square().sum(dim=-1).sqrt()

    pearson = (
        (pred_centered * target_centered).sum(dim=-1)
        / (pred_norm * target_norm)
    )

    constant = (
        (pred == pred[:,:1]).all(dim=-1)
        | (target == target[:,:1]).all(dim=-1)
    )

    return pearson.clamp(-1.0, 1.0).masked_fill(constant, float("nan"))


def get_ks_per_sample(pred, target):
    """ks = max(abs(rate_pred - rate_target))"""
    pred_arr = pred.detach().float().cpu().numpy()
    target_arr = target.detach().float().cpu().numpy()

    values = [ks_2samp(p, t).statistic for p,t in zip(pred_arr, target_arr)]

    return pred.new_tensor(values)


def get_shifted_metrics(pred, target, max_shift=10):
    """Score one full waveform [L]; evaluation uses this only for translation.

    Positive shift moves prediction right: compare pred[t-shift] with target[t].
    Return independent best scores and shifts; undefined results use NaN.
    """
    best_rmse, best_pcc = float("inf"), -float("inf")
    rmse_shift = pcc_shift = float("nan")
    length = target.numel()

    # Strict improvements preserve this tie order: 0, -1, +1, -2, +2, ...
    for shift in sorted(range(-max_shift, max_shift + 1), key=lambda s: (abs(s), s)):
        start, end = max(0, shift), min(length, length + shift)
        if start >= end:
            continue
        prediction = pred[start - shift:end - shift]
        truth = target[start:end]
        prediction, truth = prediction.unsqueeze(0), truth.unsqueeze(0)
        rmse = get_rmse_per_sample(prediction, truth)[0].item()
        pcc = get_pearson_per_sample(prediction, truth)[0].item()
        if rmse < best_rmse:
            best_rmse, rmse_shift = rmse, shift
        if pcc > best_pcc:  # NaN candidates do not compare greater.
            best_pcc, pcc_shift = pcc, shift

    return {
        "shifted_rmse": best_rmse if best_rmse != float("inf") else float("nan"),
        "shifted_pcc": best_pcc if best_pcc != -float("inf") else float("nan"),
        "rmse_shift": rmse_shift,
        "pcc_shift": pcc_shift,
    }


def get_codebook_counts(codes, codebook_size):
    """
    [B,T,Q] -> [Q,K]
    Q: residual vq layer
    K: codebook size
    """
    counts = []
    for layer in range(codes.shape[-1]):
        layer_codes = codes[:,:,layer].reshape(-1)
        layer_counts = torch.bincount(layer_codes, minlength=codebook_size)
        counts.append(layer_counts)

    result = torch.stack(counts, dim=0) # [Q,K]

    return result


def get_codebook_entropy(counts):
    counts = counts.double() # (num_codebooks, codebook_size)
    probs = counts / counts.sum(dim=-1, keepdim=True)
    log_probs = probs.masked_fill(probs == 0, 1).log2()

    return - (probs * log_probs).sum(dim=-1) # (num_codebook,)
