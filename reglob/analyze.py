"""Post-hoc analyses on frozen checkpoints (no training, test split read only).

Modes
-----
efficiency   params / trainable params / GFLOPs (fvcore-free analytic count via torch.utils.flop_counter) /
             latency and throughput on one GPU at 256x256, batch 1 and batch 8.
robustness   test F1 under registration shift of the second date (dx = dy = s px, reflect padding)
             and photometric change of the second date (brightness/contrast/gamma), with the
             unperturbed result as reference.
crossdata    test metrics of a checkpoint trained on dataset A evaluated on dataset B
             (same as train.py --eval-only, kept here so all analyses share one JSON format).
hypotheses   per-hypothesis winning-area statistics and saved maps for fixed sample indices.
symmetry     agreement between predictions for (t1, t2) and (t2, t1).
"""

from __future__ import annotations

import argparse
import functools
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data.cd_dataset import ChangeDataset, label_encoding_of
from .metrics import BinaryCM
from .models.reglob import ReGLoBCD, ReGLoBConfig


def load_model(ckpt: str, baseline: str | None = None, task: int | None = None) -> torch.nn.Module:
    sd = torch.load(ckpt, map_location="cpu")
    if baseline:
        from .baselines import build_baseline

        model = build_baseline(baseline)
    else:
        cfg = ReGLoBConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in sd["config"].items()})
        model = ReGLoBCD(cfg)
    from .train import load_checked

    load_checked(model, sd["model"])
    if getattr(model, "num_tasks", 0):
        # multi-definition (joint) checkpoint: every analysis must name the definition it evaluates
        if task is None:
            raise SystemExit(f"multi-definition checkpoint ({sd.get('definition_keys')}): pass --task-id")
        model.forward = functools.partial(model.forward, task=int(task))
        model._analysis_task = int(task)
    elif task is not None:
        raise SystemExit("--task-id given for a single-definition checkpoint")
    return model.cuda().eval()


def shift(x: torch.Tensor, s: int) -> torch.Tensor:
    if s == 0:
        return x
    # translate the image by (+s, +s) pixels, filling the uncovered border by reflection
    h, w = x.shape[-2:]
    x = F.pad(x, (s, 0, s, 0), mode="reflect")
    return x[..., :h, :w]


def photometric(x: torch.Tensor, kind: str, level: float) -> torch.Tensor:
    y = (x + 1) / 2
    if kind == "brightness":
        y = y * level
    elif kind == "contrast":
        m = y.mean(dim=(1, 2, 3), keepdim=True)
        y = (y - m) * level + m
    elif kind == "gamma":
        y = y.clamp(0, 1) ** level
    return (y.clamp(0, 1) * 2) - 1


@torch.no_grad()
def run_eval(model, ds, batch: int, transform=None, swap: bool = False) -> Dict[str, float]:
    cm = BinaryCM()
    for b in DataLoader(ds, batch_size=batch, shuffle=False, num_workers=6, pin_memory=True):
        x1, x2 = b["img1"].cuda(), b["img2"].cuda()
        if transform is not None:
            x2 = transform(x2)
        if swap:
            x1, x2 = x2, x1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model(x1, x2)["logits"].float()
        cm.update((z > 0).squeeze(1).long(), b["label"])
    return cm.compute()


@torch.no_grad()
def slide_eval(model, ds: ChangeDataset, window: int = 256, stride: int = 128, batch: int = 8,
               flip_tta: bool = False, per_image_out: Path | None = None) -> Dict[str, float]:
    """Sliding-window inference over full test images (pre-registered 2026-11-30 protocol).

    Every image of the split is covered by ``window``-sized windows at ``stride``; the logits of all windows
    covering a pixel are averaged uniformly and thresholded at 0. One confusion matrix over all test pixels.
    With ``flip_tta`` every window is additionally evaluated horizontally / vertically flipped and the
    logits are averaged (appendix-only analysis; never used for main-table numbers).
    """
    cm = BinaryCM()
    rows = []
    for i, name in enumerate(ds.names):
        s = ds._load(i)
        x1 = torch.from_numpy(np.array(s["a"], copy=True)).permute(2, 0, 1).float().div_(127.5).sub_(1.0)
        x2 = torch.from_numpy(np.array(s["b"], copy=True)).permute(2, 0, 1).float().div_(127.5).sub_(1.0)
        y = torch.from_numpy((np.array(s["y"], copy=True) > ds.label_threshold).astype(np.int64))
        h, w = y.shape
        if h < window or w < window:
            raise ValueError(f"{name}: {h}x{w} smaller than the window {window}")
        ys = list(range(0, h - window + 1, stride))
        xs = list(range(0, w - window + 1, stride))
        if ys[-1] != h - window:
            ys.append(h - window)
        if xs[-1] != w - window:
            xs.append(w - window)
        pos = [(a, b) for a in ys for b in xs]
        acc = torch.zeros(h, w, device="cuda")
        cnt = torch.zeros(h, w, device="cuda")
        for k in range(0, len(pos), batch):
            chunk = pos[k : k + batch]
            a = torch.stack([x1[:, p : p + window, q : q + window] for p, q in chunk]).cuda()
            b = torch.stack([x2[:, p : p + window, q : q + window] for p, q in chunk]).cuda()
            views = [(lambda t: t, lambda t: t)]
            if flip_tta:
                views += [(lambda t: t.flip(-1), lambda t: t.flip(-1)), (lambda t: t.flip(-2), lambda t: t.flip(-2))]
            z = 0
            for fwd, inv in views:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z = z + inv(model(fwd(a), fwd(b))["logits"].float()[:, 0])
            z = z / len(views)
            for (p, q), zz in zip(chunk, z):
                acc[p : p + window, q : q + window] += zz
                cnt[p : p + window, q : q + window] += 1
        pred = ((acc / cnt) > 0).long().cpu()
        cm.update(pred[None], y[None])
        if per_image_out is not None:
            tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
            fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
            rows.append((name, tp, fp, fn, tn))
    if per_image_out is not None:
        np.savez_compressed(per_image_out, names=np.array([r[0] for r in rows]), counts=np.array([r[1:] for r in rows], dtype=np.int64))
    res = cm.compute()
    res.update({"protocol": "slide", "window": window, "stride": stride, "flip_tta": flip_tta, "num_images": len(ds.names)})
    return res


@torch.no_grad()
def efficiency(model, batch_sizes=(1, 8), size: int = 256, reps: int = 20) -> Dict[str, float]:
    res = {
        "params_total": sum(p.numel() for p in model.parameters()),
        "params_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    try:
        from torch.utils.flop_counter import FlopCounterMode

        x = torch.randn(1, 3, size, size, device="cuda")
        try:
            with FlopCounterMode(display=False) as fc, torch.autocast("cuda", dtype=torch.bfloat16):
                model(x, x)
            total_flops = fc.get_total_flops()
        except AssertionError:
            with torch.enable_grad(), FlopCounterMode(display=False) as fc, torch.autocast("cuda", dtype=torch.bfloat16):
                xg = x.detach().requires_grad_(True)
                out = model(xg, xg)
                del out, xg
            total_flops = fc.get_total_flops()
            torch.cuda.empty_cache()
        # FlopCounterMode counts 2 FLOPs per multiply-accumulate; CD papers usually report GMACs as "GFLOPs"
        res["gflops_per_pair"] = total_flops / 1e9
        res["gmacs_per_pair"] = total_flops / 2e9
    except Exception as e:  # pragma: no cover
        torch.cuda.empty_cache()
        res["flop_error"] = repr(e)
    for bs in batch_sizes:
        try:
            x = torch.randn(bs, 3, size, size, device="cuda")
            for _ in range(3):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    model(x, x)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t = []
            for _ in range(reps):
                t0 = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    model(x, x)
                torch.cuda.synchronize()
                t.append(time.perf_counter() - t0)
            t = np.array(t)
            res[f"latency_ms_b{bs}_mean"] = float(t.mean() * 1000)
            res[f"latency_ms_b{bs}_std"] = float(t.std() * 1000)
            res[f"pairs_per_s_b{bs}"] = float(bs / t.mean())
            res[f"peak_mem_gb_b{bs}"] = torch.cuda.max_memory_allocated() / 1e9
            del x
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            res[f"oom_b{bs}"] = True
    return res


@torch.no_grad()
def hypotheses(model, ds, indices: List[int], out: Path, save_maps: int = 16, pseudo_quantile: float = 0.9, batch: int = 8) -> Dict[str, object]:
    """Which hypothesis wins where.

    Pixel groups (at the 1/4 resolution of the scores, labels/differences average-pooled):
      change          : ground-truth change (pooled label >= 0.5)
      pseudo_change   : unchanged, with RGB difference in the top (1 - pseudo_quantile) of unchanged pixels
                        of the same tile (strong appearance change without semantic change)
      stable          : remaining unchanged pixels
    Reports, per group, the fraction won by each hypothesis and by the change / nuisance sets, and
    the false-positive rate of the final prediction. Maps of the first ``save_maps`` tiles are saved.
    """
    out.mkdir(parents=True, exist_ok=True)
    nc, nn_ = model.n_change, model.n_nuis
    groups = ("change", "pseudo_change", "stable")
    wins = {g: None for g in groups}
    fp = {g: [0, 0] for g in groups}
    sub = torch.utils.data.Subset(ds, indices)
    n_done = 0
    for b in DataLoader(sub, batch_size=batch, shuffle=False, num_workers=6, pin_memory=True):
        x1, x2 = b["img1"].cuda(), b["img2"].cuda()
        yb = b["label"].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(x1, x2)
        sb = o["hypothesis_scores"].float()  # (B, K, h, w)
        zb = o["logits"].float()  # (B, 1, H, W)
        bsz, _, h, w = sb.shape
        yb_p = F.adaptive_avg_pool2d(yb.unsqueeze(1).float(), (h, w))[:, 0]
        diff_b = F.adaptive_avg_pool2d((x1 - x2).abs().mean(1, keepdim=True).float(), (h, w))[:, 0]
        pred_b = F.adaptive_avg_pool2d((zb > 0).float(), (h, w))[:, 0] >= 0.5
        for bi in range(bsz):
            s = sb[bi]
            arg = s[: nc + nn_].argmax(0)
            y = yb_p[bi]
            diff = diff_b[bi]
            pred = pred_b[bi]
            unchanged = y < 0.5
            thr = torch.quantile(diff[unchanged], pseudo_quantile) if unchanged.any() else torch.tensor(float("inf"), device=diff.device)
            masks = {"change": ~unchanged, "pseudo_change": unchanged & (diff >= thr), "stable": unchanged & (diff < thr)}
            for g, m in masks.items():
                hist = torch.bincount(arg[m], minlength=nc + nn_).cpu().numpy()
                wins[g] = hist if wins[g] is None else wins[g] + hist
                fp[g][0] += int((pred & m).sum())
                fp[g][1] += int(m.sum())
            if n_done < save_maps:
                orig_idx = indices[n_done]
                np.savez_compressed(out / f"sample_{orig_idx}.npz", scores=s.cpu().numpy().astype(np.float16), argmax=arg.cpu().numpy(),
                                    label=b["label"][bi].numpy(), diff=diff.cpu().numpy().astype(np.float16),
                                    logits=zb[bi, 0].cpu().numpy().astype(np.float16), name=b["name"][bi])
            n_done += 1
    stats: Dict[str, object] = {"n_change_hyp": nc, "n_nuisance_hyp": nn_, "num_tiles": len(indices)}
    for g in groups:
        tot = max(int(wins[g].sum()), 1)
        entry = {
            "pixels": int(wins[g].sum()),
            "won_by_change_set": float(wins[g][:nc].sum() / tot),
            "won_by_nuisance_set": float(wins[g][nc:].sum() / tot),
            "per_hypothesis": (wins[g] / tot).tolist(),
            "predicted_change_rate": fp[g][0] / max(fp[g][1], 1),
        }
        if nn_ >= 4:
            entry["won_by_static_nuis"] = float(wins[g][nc : nc + 2].sum() / tot)
            entry["won_by_active_nuis"] = float(wins[g][nc + 2 : nc + nn_].sum() / tot)
        stats[g] = entry
    return stats


def _boundary_mask(mask: torch.Tensor, radius: int = 2) -> torch.Tensor:
    """Morphological boundary of a (B, 1, H, W) float binary mask within ``radius`` pixels."""
    k = 2 * radius + 1
    dil = F.max_pool2d(mask, k, stride=1, padding=radius)
    ero = -F.max_pool2d(-mask, k, stride=1, padding=radius)
    return (dil - ero) > 0.5


@torch.no_grad()
def rich_eval(model, ds, batch: int, n_bins: int = 15, tol: int = 2) -> Dict[str, float]:
    """Region metrics + Boundary F1 (tolerance ``tol`` px) + 15-bin ECE + Brier score."""
    cm = BinaryCM()
    b_pred_hit = b_pred_tot = b_gt_hit = b_gt_tot = 0
    bin_conf = np.zeros(n_bins, dtype=np.float64)
    bin_acc = np.zeros(n_bins, dtype=np.float64)
    bin_cnt = np.zeros(n_bins, dtype=np.int64)
    brier_sum = 0.0
    n_pix = 0
    k = 2 * tol + 1
    for b in DataLoader(ds, batch_size=batch, shuffle=False, num_workers=6, pin_memory=True):
        x1, x2 = b["img1"].cuda(), b["img2"].cuda()
        y = b["label"].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model(x1, x2)["logits"].float().squeeze(1)
        prob = torch.sigmoid(z)
        pred = (z > 0).long()
        cm.update(pred.cpu(), b["label"])
        # Boundary F1 with tolerance ``tol`` pixels
        pf = pred.float().unsqueeze(1)
        gf = y.float().unsqueeze(1)
        pb = _boundary_mask(pf, radius=1)
        gb = _boundary_mask(gf, radius=1)
        pb_dil = F.max_pool2d(pb.float(), k, stride=1, padding=tol) > 0.5
        gb_dil = F.max_pool2d(gb.float(), k, stride=1, padding=tol) > 0.5
        b_pred_hit += int((pb & gb_dil).sum())
        b_pred_tot += int(pb.sum())
        b_gt_hit += int((gb & pb_dil).sum())
        b_gt_tot += int(gb.sum())
        # Calibration (confidence of predicted class vs correctness)
        conf = torch.maximum(prob, 1.0 - prob).reshape(-1)
        corr = (pred == y).float().reshape(-1)
        brier_sum += float((prob - y.float()).pow(2).sum())
        n_pix += int(conf.numel())
        idx = torch.clamp((conf * n_bins).long(), 0, n_bins - 1)
        bin_cnt += torch.bincount(idx, minlength=n_bins).cpu().numpy()
        bin_conf += torch.bincount(idx, weights=conf, minlength=n_bins).cpu().numpy()
        bin_acc += torch.bincount(idx, weights=corr, minlength=n_bins).cpu().numpy()
    res = cm.compute()
    bp = b_pred_hit / max(b_pred_tot, 1)
    br = b_gt_hit / max(b_gt_tot, 1)
    res["bf1_2px"] = float(2 * bp * br / (bp + br)) if (bp + br) > 0 else 0.0
    res["brier"] = float(brier_sum / max(n_pix, 1))
    nz = bin_cnt > 0
    ece = float(np.sum(np.abs(bin_acc[nz] - bin_conf[nz])) / max(n_pix, 1))
    res["ece_15bin"] = ece
    return res


@torch.no_grad()
def symmetry_detail(model, ds, batch: int, fp32_tiles: int = 16) -> Dict[str, object]:
    """Forward vs date-swapped metrics, bf16 pixel disagreement (ppm), and fp32 max |logit diff|."""
    cm_f, cm_s = BinaryCM(), BinaryCM()
    disagree = total = 0
    for b in DataLoader(ds, batch_size=batch, shuffle=False, num_workers=6, pin_memory=True):
        x1, x2 = b["img1"].cuda(), b["img2"].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            zf = model(x1, x2)["logits"].float().squeeze(1)
            zs = model(x2, x1)["logits"].float().squeeze(1)
        pf, ps = (zf > 0).long(), (zs > 0).long()
        cm_f.update(pf.cpu(), b["label"])
        cm_s.update(ps.cpu(), b["label"])
        disagree += int((pf != ps).sum())
        total += int(pf.numel())
    # fp32 exact logit difference on the first ``fp32_tiles`` tiles (skipped on GPU when fp32 weights exceed VRAM)
    max_fp32: float | None = 0.0
    checked_fp32 = 0
    param_bytes_f32 = sum(p.numel() for p in model.parameters()) * 4
    gpu_bytes = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    if fp32_tiles > 0 and param_bytes_f32 <= int(0.65 * gpu_bytes):
        p_dtypes = {n: p.dtype for n, p in model.named_parameters()}
        b_dtypes = {n: b.dtype for n, b in model.named_buffers()}
        model_f32 = model.float()
        try:
            checked_fp32 = min(fp32_tiles, len(ds))
            for i in range(checked_fp32):
                item = ds[i]
                x1 = item["img1"][None].cuda().float()
                x2 = item["img2"][None].cuda().float()
                d = float((model_f32(x1, x2)["logits"] - model_f32(x2, x1)["logits"]).abs().max())
                max_fp32 = max(max_fp32, d)
        finally:
            for n, p in model.named_parameters():
                p.data = p.data.to(p_dtypes[n])
            for n, b in model.named_buffers():
                b.data = b.data.to(b_dtypes[n])
            torch.cuda.empty_cache()
    elif fp32_tiles > 0:
        max_fp32 = None
    return {
        "forward": cm_f.compute(),
        "swapped": cm_s.compute(),
        "bf16_disagree_pixels": disagree,
        "total_pixels": total,
        "bf16_disagree_ppm": float(1e6 * disagree / max(total, 1)),
        "fp32_max_abs_logit_diff": max_fp32,
        "fp32_tiles_checked": checked_fp32,
    }


@torch.no_grad()
def correspondence(model, ds, indices: List[int], layers: List[int], shift_px: int = 0) -> Dict[str, object]:
    """Cross-temporal attention as a correspondence operator.

    For every frame-2 visual token, the head-averaged attention distribution over frame-1 visual
    tokens is computed at the given decoder layers. We report how often its arg-max is the
    co-located token (or, with ``shift_px``, the token displaced by the injected registration
    shift), the attention mass the frame-2 token puts on frame 1, and the mean distance (in tokens)
    between the arg-max and the expected location.
    """
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb, repeat_kv

    bb, cfg = model.backbone, model.cfg
    n_layers = len(bb.lm.layers)
    bad = [l for l in layers if not 0 <= l < n_layers]
    if bad:
        raise ValueError(f"layers {bad} do not exist in this {n_layers}-layer model")
    stats = {l: {"top1_expected": 0.0, "top1_within1": 0.0, "mass_on_t1": 0.0, "dist": 0.0, "n": 0} for l in layers}
    for i in indices:
        b = ds[i]
        x1, x2 = b["img1"][None].cuda(), b["img2"][None].cuda()
        if shift_px:
            x2 = shift(x2, shift_px)
        x = torch.cat([x1, x2], 0)
        xv = F.interpolate(x, scale_factor=cfg.vit_scale, mode="bilinear", align_corners=False) if cfg.vit_scale != 1.0 else x
        with torch.autocast("cuda", dtype=torch.bfloat16):
            vis = bb.encode_frames(xv)
            gh, gw = vis["grid"]
            # joint checkpoints: the sequence must carry the definition chosen with --task-id
            has_t = getattr(model, "num_tasks", 0)
            pref = model._prefix(model._analysis_task) if has_t else None
            suf = model._suffix(model._analysis_task) if has_t else None
            pos, mask, f1s, f2s, vslice, L = model._positions_and_mask(
                gh, gw, x.device,
                ls=None if suf is None else suf.shape[0],
                lp=None if pref is None else pref.shape[0],
            )
            seq = model._build_sequence(vis["tokens"][:1], vis["tokens"][1:], suffix=suf, prefix=pref)
            pos = pos.unsqueeze(1)
            cos, sin = bb.lm.rotary_emb(seq, pos)
            ds_feats = []
            for feat in vis["deepstack"]:
                d1, d2 = feat[:1], feat[1:]
                z = lambda n: torch.zeros(1, n, d1.shape[-1], device=d1.device, dtype=d1.dtype)
                ds_feats.append(torch.cat([z(model.e_vs.shape[0]), d1, z(model.e_ve.shape[0] + model.e_vs.shape[0]), d2, z(model.e_ve.shape[0])], 1))
            h = seq
            tok_px = 32.0 / cfg.vit_scale  # original pixels per LLM token
            off = shift_px / tok_px
            rows = torch.arange(gh, device=x.device).repeat_interleave(gw).float()
            cols = torch.arange(gw, device=x.device).repeat(gh).float()
            for li, layer in enumerate(bb.lm.layers):
                if li in stats:
                    att = layer.self_attn
                    hn = layer.input_layernorm(h)
                    shp = (*hn.shape[:-1], -1, att.head_dim)
                    q = att.q_norm(att.q_proj(hn).view(shp)).transpose(1, 2)
                    k = att.k_norm(att.k_proj(hn).view(shp)).transpose(1, 2)
                    q, k = apply_rotary_pos_emb(q, k, cos, sin)
                    k = repeat_kv(k, att.num_key_value_groups)
                    s = (q.float() @ k.float().transpose(-1, -2)) * att.scaling
                    s = s.masked_fill(~mask[None, None], float("-inf"))
                    p = s.softmax(-1).mean(1)[0]  # (L, L) head-averaged
                    p21 = p[f2s][:, f1s]  # frame-2 queries over frame-1 keys
                    am = p21.argmax(-1)
                    er_, ec_ = rows - off, cols - off  # frame-2 content at (r,c) came from frame-1 (r-off, c-off)
                    dist = torch.sqrt((rows[am] - er_) ** 2 + (cols[am] - ec_) ** 2)
                    st = stats[li]
                    st["top1_expected"] += float((dist < 0.5).float().mean())
                    st["top1_within1"] += float((dist <= 1.5).float().mean())
                    st["mass_on_t1"] += float(p[f2s][:, f1s].sum(-1).mean())
                    st["dist"] += float(dist.mean())
                    st["n"] += 1
                h = layer(h, position_embeddings=(cos, sin), attention_mask=mask[None, None])
                if li < len(ds_feats):
                    h = torch.cat([h[:, : vslice.start], h[:, vslice] + ds_feats[li].to(h.dtype), h[:, vslice.stop :]], 1)
    out = {}
    for l, st in stats.items():
        n = max(st.pop("n"), 1)
        out[f"layer_{l}"] = {k: v / n for k, v in st.items()}
    return {"shift_px": shift_px, "layers": out, "num_samples": len(indices), "chance_top1": 1.0 / (gh * gw)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["efficiency", "robustness", "crossdata", "hypotheses", "symmetry", "correspondence", "predict",
                                     "slide", "tta", "rich"])
    ap.add_argument("--stride", type=int, default=128, help="slide mode: window stride (window = 256)")
    ap.add_argument("--layers", default="0,4,8,12,17,24,30,35")
    ap.add_argument("--shift-px", type=int, default=0)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--indices", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--task-id", type=int, default=None, help="definition index of a joint (multi-definition) checkpoint")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model = load_model(args.ckpt, args.baseline, args.task_id)
    res: Dict[str, object] = {"mode": args.mode, "ckpt": args.ckpt, "baseline": args.baseline, "data_root": args.data_root}
    if args.mode == "efficiency":
        res.update(efficiency(model))
    else:
        enc = label_encoding_of(args.data_root, "train")
        if label_encoding_of(args.data_root, args.split) != enc:
            raise RuntimeError(f"{args.split} mask encoding differs from the training split")
        ds = ChangeDataset(args.data_root, args.split, crop=256, train=False, label_threshold=enc)
        if args.mode == "crossdata":
            res["metrics"] = run_eval(model, ds, args.batch)
        elif args.mode == "slide":
            # pre-registered sliding-window protocol (EXPERIMENT_PLAN.md addendum 2026-11-30)
            res["metrics"] = slide_eval(model, ds, 256, args.stride, args.batch, flip_tta=False,
                                        per_image_out=out.with_suffix(".per_image.npz"))
        elif args.mode == "tta":
            # appendix-only: flip TTA on the non-overlapping tiles (window = stride = 256) or on slides
            res["metrics"] = slide_eval(model, ds, 256, args.stride, args.batch, flip_tta=True,
                                        per_image_out=out.with_suffix(".per_image.npz"))
        elif args.mode == "symmetry":
            res.update(symmetry_detail(model, ds, args.batch))
        elif args.mode == "rich":
            res["metrics"] = rich_eval(model, ds, args.batch)
        elif args.mode == "robustness":
            rows = {"clean": run_eval(model, ds, args.batch)}
            for s in (2, 4, 8, 16):
                rows[f"shift_{s}px"] = run_eval(model, ds, args.batch, transform=lambda x, s=s: shift(x, s))
            for kind, levels in (("brightness", (0.7, 1.3)), ("contrast", (0.6, 1.4)), ("gamma", (0.6, 1.6))):
                for lv in levels:
                    rows[f"{kind}_{lv}"] = run_eval(model, ds, args.batch, transform=lambda x, k=kind, l=lv: photometric(x, k, l))
            res["rows"] = rows
        elif args.mode == "hypotheses":
            idx = list(range(len(ds))) if args.indices == "all" else [int(i) for i in args.indices.split(",")]
            res.update(hypotheses(model, ds, idx, out.with_suffix(""), batch=args.batch))
        elif args.mode == "predict":
            # save binary predictions for a fixed tile list (qualitative figures); indices are chosen by a
            # rule outside this script (e.g. every k-th tile, or tiles ranked by change area), never by outcome
            idx = [int(i) for i in args.indices.split(",")]
            pred_dir = out.with_suffix("")
            pred_dir.mkdir(parents=True, exist_ok=True)
            for i in idx:
                b = ds[i]
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    z = model(b["img1"][None].cuda(), b["img2"][None].cuda())["logits"].float()[0, 0]
                np.savez_compressed(pred_dir / f"tile_{i}.npz", pred=(z > 0).cpu().numpy(), label=b["label"].numpy(), name=b["name"])
            res["saved"] = len(idx)
        elif args.mode == "correspondence":
            idx = [int(i) for i in args.indices.split(",")]
            res.update(correspondence(model, ds, idx, [int(l) for l in args.layers.split(",")], args.shift_px))
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res)[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
