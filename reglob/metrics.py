"""Change-detection metrics from accumulated confusion matrices."""

from __future__ import annotations

import math
from typing import Dict

import numpy as np
import torch


class BinaryCM:
    def __init__(self) -> None:
        self.cm = np.zeros((2, 2), dtype=np.int64)  # rows = ground truth, cols = prediction

    def update(self, pred: torch.Tensor, gt: torch.Tensor) -> None:
        p = pred.reshape(-1).long().cpu().numpy()
        g = gt.reshape(-1).long().cpu().numpy()
        self.cm += np.bincount(2 * g + p, minlength=4).reshape(2, 2)

    def merge(self, other: np.ndarray) -> None:
        self.cm += other

    def compute(self) -> Dict[str, float]:
        tn, fp, fn, tp = (float(v) for v in self.cm.reshape(-1))
        n = tn + fp + fn + tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
        oa = (tp + tn) / n if n else 0.0
        pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (n * n) if n else 0.0
        kappa = (oa - pe) / (1 - pe) if pe < 1 else 0.0
        return {"precision": prec, "recall": rec, "f1": f1, "iou": iou, "oa": oa, "kappa": kappa, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def transition_ids(sem1: torch.Tensor, sem2: torch.Tensor, change: torch.Tensor, num_classes: int) -> torch.Tensor:
    """0 = no change; otherwise (c1 - 1) * C + (c2 - 1) + 1 for classes c1, c2 in 1..C (torchange convention)."""
    t = (sem1.long() - 1).clamp(min=0) * num_classes + (sem2.long() - 1).clamp(min=0) + 1
    return torch.where(change.bool() & (sem1 > 0) & (sem2 > 0), t, torch.zeros_like(t))


class SemanticChangeCM:
    """SECOND-style SCD metrics (OA, mIoU, SeK, Fscd) following the Bi-SRNet/SCanNet definitions.

    Note: in the SCD literature on SECOND (Yang et al. 2021; Bi-SRNet; SCanNet; torchange's
    ``score_summary``), "mIoU" is the mean of the no-change and change IoU of the binarised maps; it is
    reported as ``miou`` for comparability. The per-class semantic mIoU over classes 0..C is reported
    separately as ``miou_semantic``.

    Class 0 = no change; classes 1..C = land-cover class inside changed areas.
    Both temporal maps are accumulated into one (C+1)x(C+1) histogram,
    rows = ground truth, cols = prediction.
    """

    def __init__(self, num_classes: int, transitions: bool = False) -> None:
        # transitions=False: per-map (C+1)x(C+1) histogram over both dates (Bi-SRNet/SCanNet/ChangeMamba convention)
        # transitions=True : (C*C+1)x(C*C+1) histogram over from->to transition ids (torchange/Changen2 "SeK37")
        self.transitions = transitions
        self.k = num_classes * num_classes + 1 if transitions else num_classes + 1
        self.hist = np.zeros((self.k, self.k), dtype=np.int64)

    def update(self, pred: torch.Tensor, gt: torch.Tensor) -> None:
        p = pred.reshape(-1).long().cpu().numpy()
        g = gt.reshape(-1).long().cpu().numpy()
        self.hist += np.bincount(self.k * g + p, minlength=self.k * self.k).reshape(self.k, self.k)

    def merge(self, other: np.ndarray) -> None:
        self.hist += other

    def compute(self) -> Dict[str, float]:
        hist = self.hist.astype(np.float64)
        total = hist.sum()
        if total == 0:
            return {"oa": 0.0, "miou": 0.0, "iou_nochange": 0.0, "iou_change": 0.0, "sek": 0.0, "fscd": 0.0, "score": 0.0, "empty": True}
        oa = np.trace(hist) / total
        c2 = np.zeros((2, 2))
        c2[0, 0] = hist[0, 0]
        c2[0, 1] = hist[0].sum() - hist[0, 0]
        c2[1, 0] = hist[:, 0].sum() - hist[0, 0]
        c2[1, 1] = hist[1:, 1:].sum()
        den = c2.sum(1) + c2.sum(0) - np.diag(c2)
        iu = np.where(den > 0, np.diag(c2) / np.maximum(den, 1), 0.0)
        miou = float(iu.mean())
        h0 = hist.copy()
        h0[0, 0] = 0
        s = h0.sum()
        if s > 0:
            po = np.trace(h0) / s
            pe = (h0.sum(0) * h0.sum(1)).sum() / (s * s)
            kappa_n0 = (po - pe) / (1 - pe) if pe < 1 else 0.0
        else:  # no changed pixel in prediction or ground truth
            kappa_n0 = 0.0
        sek = kappa_n0 * math.exp(iu[1] - 1.0)
        tp = np.diag(hist[1:, 1:]).sum()
        pred_change = total - hist[:, 0].sum()
        gt_change = total - hist[0].sum()
        p = tp / pred_change if pred_change else 0.0
        r = tp / gt_change if gt_change else 0.0
        fscd = 2 * p * r / (p + r) if p + r else 0.0
        inter = np.diag(hist)
        union = hist.sum(0) + hist.sum(1) - inter
        present = union > 0
        miou_sem = float((inter[present] / union[present]).mean()) if present.any() else 0.0
        return {"oa": float(oa), "miou": miou, "iou_nochange": float(iu[0]), "iou_change": float(iu[1]), "sek": float(sek), "fscd": float(fscd), "score": float(0.3 * miou + 0.7 * sek),
                ("miou_transition" if self.transitions else "miou_semantic"): miou_sem}
