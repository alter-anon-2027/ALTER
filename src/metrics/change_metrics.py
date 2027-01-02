"""Binary change-detection metrics beyond overlap scores."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


def _as_masks(logits: Tensor, target: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    if logits.ndim == 3:
        logits = logits.unsqueeze(1)
    if target.ndim == 3:
        target = target.unsqueeze(1)
    if logits.shape[1] != 1:
        probabilities = torch.softmax(logits, dim=1)[:, 1:2]
    else:
        probabilities = torch.sigmoid(logits)
    truth = target.float() >= 0.5
    prediction = probabilities >= 0.5
    return probabilities, prediction, truth


def _binary_counts(prediction: Tensor, truth: Tensor) -> tuple[float, float, float, float]:
    tp = float((prediction & truth).sum().item())
    fp = float((prediction & ~truth).sum().item())
    fn = float((~prediction & truth).sum().item())
    tn = float((~prediction & ~truth).sum().item())
    return tp, fp, fn, tn


def _f1_iou(tp: float, fp: float, fn: float) -> tuple[float, float]:
    precision = tp / max(tp + fp, 1.0)
    recall = tp / max(tp + fn, 1.0)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    iou = tp / max(tp + fp + fn, 1.0)
    return f1, iou


def _separated_kappa(tp: float, fp: float, fn: float, tn: float) -> float:
    """Compute the SECOND separated-kappa score for binary masks."""
    confusion = np.asarray([[tn, fp], [fn, tp]], dtype=np.float64)
    confusion[0, 0] = 0.0
    total = float(confusion.sum())
    if total <= 0.0:
        return 0.0
    observed = float(np.trace(confusion)) / total
    expected = float(np.outer(confusion.sum(axis=1), confusion.sum(axis=0)).sum()) / (total * total)
    if abs(1.0 - expected) < 1e-12:
        return 1.0 if abs(observed - expected) < 1e-12 else 0.0
    return float((observed - expected) / (1.0 - expected))


def _boundary(mask: Tensor) -> Tensor:
    mask_float = mask.float()
    eroded = -F.max_pool2d(-mask_float, kernel_size=3, stride=1, padding=1)
    return mask & (mask_float > eroded)


def _boundary_scores(prediction: Tensor, truth: Tensor) -> tuple[float, float]:
    pred_boundary = _boundary(prediction)
    true_boundary = _boundary(truth)
    pred_dilated = F.max_pool2d(pred_boundary.float(), kernel_size=3, stride=1, padding=1) > 0
    true_dilated = F.max_pool2d(true_boundary.float(), kernel_size=3, stride=1, padding=1) > 0
    precision = float((pred_boundary & true_dilated).sum().item()) / max(float(pred_boundary.sum().item()), 1.0)
    recall = float((true_boundary & pred_dilated).sum().item()) / max(float(true_boundary.sum().item()), 1.0)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    intersection = float((pred_boundary & true_boundary).sum().item())
    union = float((pred_boundary | true_boundary).sum().item())
    return f1, intersection / max(union, 1.0)


def _hd95(prediction: Tensor, truth: Tensor) -> float | None:
    try:
        from scipy.ndimage import distance_transform_edt
    except ImportError:
        return None
    distances: list[float] = []
    for pred, target in zip(prediction.detach().cpu().numpy(), truth.detach().cpu().numpy()):
        pred_edge = np.asarray(_boundary(torch.from_numpy(pred[:1][None])).squeeze().numpy(), dtype=bool)
        target_edge = np.asarray(_boundary(torch.from_numpy(target[:1][None])).squeeze().numpy(), dtype=bool)
        if not pred_edge.any() and not target_edge.any():
            distances.append(0.0)
            continue
        if not pred_edge.any() or not target_edge.any():
            distances.append(float("nan"))
            continue
        pred_distance = distance_transform_edt(~pred_edge)
        target_distance = distance_transform_edt(~target_edge)
        directed = np.concatenate([target_distance[pred_edge], pred_distance[target_edge]])
        distances.append(float(np.percentile(directed, 95)))
    finite = [value for value in distances if np.isfinite(value)]
    return float(np.mean(finite)) if finite else None


def _ece(probabilities: Tensor, truth: Tensor, bins: int = 10) -> float:
    probability = probabilities.detach().flatten().cpu()
    label = truth.detach().float().flatten().cpu()
    edges = torch.linspace(0.0, 1.0, bins + 1)
    total = max(float(probability.numel()), 1.0)
    value = 0.0
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        mask = (probability >= lower) & (probability <= upper if index == bins - 1 else probability < upper)
        if mask.any():
            value += float(mask.float().mean()) * abs(float(probability[mask].mean()) - float(label[mask].mean()))
    return value


def compute_binary_metrics(logits: Tensor, target: Tensor) -> dict[str, Any]:
    probabilities, prediction, truth = _as_masks(logits, target)
    tp, fp, fn, tn = _binary_counts(prediction, truth)
    f1, iou = _f1_iou(tp, fp, fn)
    negative_f1, negative_iou = _f1_iou(tn, fn, fp)
    boundary_f1, boundary_iou = _boundary_scores(prediction, truth)
    total = max(tp + fp + fn + tn, 1.0)
    observed = (tp + tn) / total
    expected = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / max(total * total, 1.0)
    kappa = (observed - expected) / max(1.0 - expected, 1e-12)
    brier = float(((probabilities - truth.float()) ** 2).mean().item())
    return {
        "precision": tp / max(tp + fp, 1.0),
        "recall": tp / max(tp + fn, 1.0),
        "f1": f1,
        "iou": iou,
        "mIoU": 0.5 * (iou + negative_iou),
        "kappa": kappa,
        "SeK": _separated_kappa(tp, fp, fn, tn),
        "per_class_f1": {"background": negative_f1, "change": f1},
        "per_class_iou": {"background": negative_iou, "change": iou},
        "boundary_f1": boundary_f1,
        "boundary_iou": boundary_iou,
        "hd95": _hd95(prediction, truth),
        "ece": _ece(probabilities, truth),
        "brier": brier,
        "support_change": int(truth.sum().item()),
        "support_background": int((~truth).sum().item()),
    }
