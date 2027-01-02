"""Two-term objective.

L = L_region(final) + lambda_aux * L_region(reasoning-level auxiliary)
L_region = BCE + soft Dice with fixed equal internal weights.
For semantic CD the auxiliary slot is replaced by the semantic term, keeping
two independently weighted terms: L = L_region(final) + lambda_sem * L_sem.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F
from torch import Tensor


def dice_loss(logits: Tensor, target: Tensor, eps: float = 1.0) -> Tensor:
    p = torch.sigmoid(logits.float()).flatten(1)
    t = target.float().flatten(1)
    inter = (p * t).sum(1)
    return (1 - (2 * inter + eps) / (p.sum(1) + t.sum(1) + eps)).mean()


def region_loss(logits: Tensor, target: Tensor) -> Tensor:
    t = target.float().unsqueeze(1) if target.ndim == 3 else target.float()
    return F.binary_cross_entropy_with_logits(logits.float(), t) + dice_loss(logits, t)


def semantic_loss(sem_logits: Tensor, sem_target: Tensor) -> Tensor:
    # class ids 1..C are supervised, 0 (unchanged / unlabeled) is ignored; a batch without
    # changed pixels contributes zero (mean over valid pixels, never NaN)
    tgt = sem_target - 1
    valid = (tgt >= 0).sum()
    ce = F.cross_entropy(sem_logits.float(), tgt, ignore_index=-1, reduction="sum")
    return ce / valid.clamp(min=1)


def nuisance_routing_loss(z_nuis: Tensor, img1: Tensor, img2: Tensor, target: Tensor) -> Tensor:
    """Self-supervised routing of unchanged pixels into active pseudo-changes vs static background."""
    zf = z_nuis.float()
    hw = zf.shape[-2:]
    with torch.no_grad():
        yf = target.float().unsqueeze(1) if target.ndim == 3 else target.float()
        y_low = F.adaptive_avg_pool2d(yf, hw)
        diff = F.adaptive_avg_pool2d((img1 - img2).abs().mean(1, keepdim=True).float(), hw)
    losses = []
    for i in range(zf.shape[0]):
        unch = y_low[i, 0] < 0.05
        if int(unch.sum()) < 16:
            continue
        du = diff[i, 0][unch]
        q_hi = torch.quantile(du, 0.80)
        q_lo = torch.quantile(du, 0.45)
        m_pseudo = unch & (diff[i, 0] >= q_hi) & (diff[i, 0] > 0.08)
        m_stat = unch & (diff[i, 0] <= q_lo)
        if m_pseudo.any():
            zp = zf[i, 0][m_pseudo]
            losses.append(F.binary_cross_entropy_with_logits(zp, torch.ones_like(zp)))
        if m_stat.any():
            zs = zf[i, 0][m_stat]
            losses.append(F.binary_cross_entropy_with_logits(zs, torch.zeros_like(zs)))
    if not losses:
        return zf.sum() * 0.0
    return torch.stack(losses).mean()


def sem_similarity_loss(sem1: Tensor, sem2: Tensor, label_change: Tensor, mode: str) -> Tensor:
    """Official unchanged-pixel semantic consistency regularizers for SCD baselines."""
    p1 = F.softmax(sem1.float(), dim=1)
    p2 = F.softmax(sem2.float(), dim=1)
    chg = label_change.bool()
    if mode == "cosine":
        # Official Change3D ChangeSimilarity (CosineEmbeddingLoss, margin=0)
        c = p1.shape[1]
        x1 = p1.permute(0, 2, 3, 1).reshape(-1, c)
        x2 = p2.permute(0, 2, 3, 1).reshape(-1, c)
        tgt = torch.where(chg, -1.0, 1.0).reshape(-1)
        return F.cosine_embedding_loss(x1, x2, tgt, margin=0.0, reduction="mean")
    if mode == "mse":
        # Official MambaSCD unchanged-pixel MSE similarity (0.5 * 0.5 = 0.25 weight)
        unch = (~chg).float().unsqueeze(1)
        return 0.25 * F.mse_loss(p1 * unch, p2 * unch, reduction="mean")
    raise ValueError(f"unknown sem_sim_loss mode: {mode}")


def total_loss(
    out: Dict[str, Tensor],
    batch: Dict[str, Tensor],
    lambda_aux: float = 0.4,
    lambda_sem: float = 1.0,
    lambda_hyp: float = 0.1,
    sem_sim_loss: str = "none",
) -> Dict[str, Tensor]:
    y = batch["label"]
    main = region_loss(out["logits"], y)
    hyp_term = None
    if "nuisance_logits" in out and lambda_hyp > 0.0:
        r_loss = nuisance_routing_loss(out["nuisance_logits"], batch["img1"], batch["img2"], y)
        o_loss = out["kernel_orth_loss"].float()
        hyp_term = r_loss + 0.5 * o_loss
    if "sem1" in out:
        sem = 0.5 * (semantic_loss(out["sem1"], batch["sem1"]) + semantic_loss(out["sem2"], batch["sem2"]))
        tot = main + lambda_sem * sem
        res = {"total": tot, "region": main.detach(), "semantic": sem.detach()}
        if sem_sim_loss != "none":
            sim_t = sem_similarity_loss(out["sem1"], out["sem2"], y, sem_sim_loss)
            tot = tot + sim_t
            res["total"] = tot
            res["sem_sim"] = sim_t.detach()
        if hyp_term is not None:
            res["total"] = tot + lambda_hyp * hyp_term
            res["hyp"] = hyp_term.detach()
        return res
    aux = region_loss(out["aux_logits"], y)
    tot = main + lambda_aux * aux
    res = {"total": tot, "region": main.detach(), "aux": aux.detach()}
    if hyp_term is not None:
        res["total"] = tot + lambda_hyp * hyp_term
        res["hyp"] = hyp_term.detach()
    return res
