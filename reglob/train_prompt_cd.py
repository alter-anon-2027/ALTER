"""Same-pair instruction-conditioned change detection on SECOND (semantic + directional + zero-shot prompts).

Every SECOND image pair carries pixel-level ground truth for 6 land-cover classes at both dates
(1: water, 2: ground, 3: low vegetation, 4: tree, 5: building, 6: playground). Hence one image pair
admits distinct ground-truth change masks depending on the natural-language change definition:
  * seen tasks (trained jointly on a fixed 2668-pair subset of SECOND train, validated on the remaining 300):
      any_change, building_change, vegetation_change, water_ground_change, building_growth, building_demolition
  * held-out task (never trained on, evaluated zero-shot on SECOND test from its natural-language prompt):
      playground_change

Evaluation on all 1694 SECOND test pairs reports:
  1. Per-task F1 / IoU under the matched natural-language prompt.
  2. The full cross-prompt F1 matrix (prompt p evaluated against target mask q on the identical test pairs),
     quantifying prompt selectivity (matched diagonal vs mismatched off-diagonal) and directional disambiguation
     (building_growth vs building_demolition, plus swapped-date consistency).
  3. Zero-shot F1 / IoU on held-out playground_change (LLM uses its own unseen prompt; no-LLM control uses the
     seen task embedding with the highest validation F1 on playground_change, favouring the control).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
import socket
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset

from .data.cd_dataset import ChangeDataset, label_encoding_of, list_names
from .losses import total_loss
from .metrics import BinaryCM
from .models.reglob import ReGLoBCD, ReGLoBConfig, apply_alter_preset
from .train import load_checked, log, setup_dist, trainable_state

PROMPTS: Dict[str, str] = {
    "any_change": (
        "The two images show the same place at two different times. Find every region where the land cover "
        "changed between the two times, regardless of category; ignore illumination and registration differences."
    ),
    "building_change": (
        "The two images show the same place at two different times. Find every region where buildings were newly "
        "constructed or demolished; ignore all vegetation, tree, water, bare ground and playground changes."
    ),
    "vegetation_change": (
        "The two images show the same place at two different times. Find every region where trees or low vegetation "
        "appeared or disappeared; ignore all building, water, bare ground and playground changes."
    ),
    "water_ground_change": (
        "The two images show the same place at two different times. Find every region where water bodies or "
        "non-vegetated ground surfaces changed; ignore all building, vegetation and playground changes."
    ),
    "building_growth": (
        "The two images show the same place at time 1 (first image) and time 2 (second image). Find only newly "
        "constructed buildings that were absent at time 1 and are present at time 2; ignore demolished buildings "
        "and all non-building changes."
    ),
    "building_demolition": (
        "The two images show the same place at time 1 (first image) and time 2 (second image). Find only demolished "
        "buildings that were present at time 1 and are absent at time 2; ignore newly constructed buildings and "
        "all non-building changes."
    ),
    "playground_change": (
        "The two images show the same place at two different times. Find every sports field or playground that "
        "appeared or disappeared; ignore all building, vegetation, tree, water and bare ground changes."
    ),
}

SEEN_KEYS = (
    "any_change",
    "building_change",
    "vegetation_change",
    "water_ground_change",
    "building_growth",
    "building_demolition",
)
HOLDOUT_KEY = "playground_change"
ALL_KEYS = SEEN_KEYS + (HOLDOUT_KEY,)


def derive_target(key: str, y: torch.Tensor, sem1: torch.Tensor, sem2: torch.Tensor) -> torch.Tensor:
    chg = y > 0
    if key == "any_change":
        m = chg
    elif key == "building_change":
        m = chg & ((sem1 == 5) | (sem2 == 5))
    elif key == "vegetation_change":
        m = chg & ((sem1 == 3) | (sem1 == 4) | (sem2 == 3) | (sem2 == 4))
    elif key == "water_ground_change":
        m = chg & ((sem1 == 1) | (sem1 == 2) | (sem2 == 1) | (sem2 == 2))
    elif key == "building_growth":
        m = chg & (sem2 == 5) & (sem1 != 5)
    elif key == "building_demolition":
        m = chg & (sem1 == 5) & (sem2 != 5)
    elif key == "playground_change":
        m = chg & ((sem1 == 6) | (sem2 == 6))
    else:
        raise ValueError(key)
    return m.long()


@torch.no_grad()
def eval_prompt_matrix(
    model: torch.nn.Module,
    ds: ChangeDataset,
    prompt_ids: List[int],
    target_keys: List[str],
    rank: int,
    world: int,
    batch: int,
    workers: int,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Evaluate every prompt_id in ``prompt_ids`` against every target in ``target_keys`` in one pass per prompt."""
    model.eval()
    idx = list(range(rank, len(ds), world))
    loader = DataLoader(Subset(ds, idx), batch_size=batch, shuffle=False, num_workers=workers, pin_memory=True)
    cms = {(p, tk): BinaryCM() for p in prompt_ids for tk in target_keys}
    for b in loader:
        x1, x2 = b["img1"].cuda(non_blocking=True), b["img2"].cuda(non_blocking=True)
        tgts = {tk: derive_target(tk, b["label"], b["sem1"], b["sem2"]) for tk in target_keys}
        for p in prompt_ids:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model(x1, x2, task=p)["logits"].float()
            pred = (z > 0).squeeze(1).long().cpu()
            for tk in target_keys:
                cms[(p, tk)].update(pred, tgts[tk])
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for p in prompt_ids:
        pk = ALL_KEYS[p]
        out[pk] = {}
        for tk in target_keys:
            cm = cms[(p, tk)]
            t = torch.tensor(cm.cm.reshape(-1), dtype=torch.float64, device="cuda")
            if world > 1:
                dist.all_reduce(t)
            cm.cm = t.cpu().numpy().astype(np.int64).reshape(2, 2)
            out[pk][tk] = cm.compute()
    model.train()
    return out


@torch.no_grad()
def eval_directional_swap(
    model: torch.nn.Module,
    ds: ChangeDataset,
    rank: int,
    world: int,
    batch: int,
    workers: int,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Evaluate swapped input order (img2, img1) under directional prompts.

    When dates are swapped (x2, x1), asking for 'building_growth' (absent at time 1 -> present at time 2)
    corresponds to original 'building_demolition', and vice versa.
    """
    model.eval()
    dir_keys = ["building_growth", "building_demolition"]
    dir_ids = [ALL_KEYS.index(k) for k in dir_keys]
    idx = list(range(rank, len(ds), world))
    loader = DataLoader(Subset(ds, idx), batch_size=batch, shuffle=False, num_workers=workers, pin_memory=True)
    cms = {(p, tk): BinaryCM() for p in dir_ids for tk in dir_keys}
    for b in loader:
        x1, x2 = b["img1"].cuda(non_blocking=True), b["img2"].cuda(non_blocking=True)
        tgts = {tk: derive_target(tk, b["label"], b["sem1"], b["sem2"]) for tk in dir_keys}
        for p in dir_ids:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model(x2, x1, task=p)["logits"].float()
            pred = (z > 0).squeeze(1).long().cpu()
            for tk in dir_keys:
                cms[(p, tk)].update(pred, tgts[tk])
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for p in dir_ids:
        pk = ALL_KEYS[p]
        out[pk] = {}
        for tk in dir_keys:
            cm = cms[(p, tk)]
            t = torch.tensor(cm.cm.reshape(-1), dtype=torch.float64, device="cuda")
            if world > 1:
                dist.all_reduce(t)
            cm.cm = t.cpu().numpy().astype(np.int64).reshape(2, 2)
            out[pk][tk] = cm.compute()
    model.train()
    return out


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/processed/SECOND")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=24000)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-decoder", type=float, default=4e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=4000)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lambda-aux", type=float, default=0.4)
    ap.add_argument("--lambda-hyp", type=float, default=0.1)
    ap.add_argument("--model-path", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--reasoner", default="qwen", choices=["qwen", "none", "transformer"])
    ap.add_argument("--prompt-first", default="true")
    ap.add_argument("--eval-only", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse()
    rank, world, local = setup_dist()
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = out / "train_log.jsonl"

    cfg = ReGLoBConfig(model_path=args.model_path, reasoner=args.reasoner, task="bcd",
                       task_definitions=tuple(PROMPTS[k] for k in ALL_KEYS))
    apply_alter_preset(cfg)
    # Directional tasks (building_growth vs building_demolition) require temporal_offset = 1
    cfg.temporal_offset = 1
    cfg.prompt_first = args.prompt_first.lower() in ("1", "true", "yes")
    if cfg.reasoner != "qwen":
        cfg.corr_source = "vit"

    if rank == 0 and not args.eval_only:
        (out / "run_config.json").write_text(
            json.dumps({"args": vars(args), "model_config": dataclasses.asdict(cfg),
                        "seen_keys": SEEN_KEYS, "holdout_key": HOLDOUT_KEY,
                        "world_size": world, "host": socket.gethostname(), "started": time.strftime("%F %T")},
                       indent=2, default=str),
            encoding="utf-8",
        )

    model = ReGLoBCD(cfg).cuda()
    log(rank, logf, {"event": "model_loaded", "trainable_params": sum(p.numel() for p in model.trainable_parameters())})

    enc = label_encoding_of(args.data_root, "train")
    all_train_names = list_names(Path(args.data_root), "train")
    rng_split = random.Random(2027)
    val_set = set(rng_split.sample(all_train_names, 300))
    tr_names = [n for n in all_train_names if n not in val_set]
    va_names = [n for n in all_train_names if n in val_set]
    train_ds = ChangeDataset(args.data_root, "train", crop=args.crop, train=True, semantic=True,
                             names=tr_names, label_threshold=enc, aug_seed=args.seed)
    val_ds = ChangeDataset(args.data_root, "train", crop=args.crop, train=False, semantic=True,
                           names=va_names, label_threshold=enc)
    test_ds = ChangeDataset(args.data_root, "test", crop=args.crop, train=False, semantic=True,
                            label_threshold=enc)

    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    model._ddp_params_and_buffers_to_ignore = frozen + [n for n, _ in model.named_buffers()]
    ddp = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[local], find_unused_parameters=True, broadcast_buffers=False
    ) if world > 1 else model

    lora, dec, nodec = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (lora if ("lora_" in n or n.startswith("small.")) else nodec if (p.ndim <= 1 or n.endswith(".bias")) else dec).append(p)
    opt = torch.optim.AdamW([
        {"params": lora, "lr": args.lr, "weight_decay": 0.0},
        {"params": dec, "lr": args.lr_decoder, "weight_decay": args.weight_decay},
        {"params": nodec, "lr": args.lr_decoder, "weight_decay": 0.0},
    ])
    base = [g["lr"] for g in opt.param_groups]

    def batch_stream():
        per = len(train_ds) // world
        epoch = 0
        while True:
            g = torch.Generator()
            g.manual_seed(args.seed * 1000 + epoch)
            shard = torch.randperm(len(train_ds), generator=g).tolist()[rank::world][: (per // args.batch) * args.batch]
            train_ds.epoch = epoch
            lg = torch.Generator()
            lg.manual_seed(args.seed * 100003 + epoch * 101 + rank)
            for b in DataLoader(Subset(train_ds, shard), batch_size=args.batch, num_workers=args.workers,
                                pin_memory=True, drop_last=True, generator=lg):
                yield b
            epoch += 1

    stream = batch_stream()
    seen_ids = list(range(len(SEEN_KEYS)))
    best = {"mean_val_f1": -1.0, "iter": -1}
    t0 = time.time()
    for it in range(0 if args.eval_only else args.iters):
        f = (it + 1) / args.warmup if it < args.warmup else 0.5 * (1 + math.cos(math.pi * (it - args.warmup) / max(1, args.iters - args.warmup)))
        for g, b0 in zip(opt.param_groups, base):
            g["lr"] = b0 * f
        opt.zero_grad(set_to_none=True)
        t_id = random.Random(args.seed * 7919 + it).choice(seen_ids)
        t_key = SEEN_KEYS[t_id]
        for _a in range(args.accum):
            b = next(stream)
            tgt = derive_target(t_key, b["label"], b["sem1"], b["sem2"])
            b_gpu = {"img1": b["img1"].cuda(non_blocking=True), "img2": b["img2"].cuda(non_blocking=True),
                     "label": tgt.cuda(non_blocking=True)}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = ddp(b_gpu["img1"], b_gpu["img2"], task=t_id)
            terms = total_loss(o, b_gpu, args.lambda_aux, lambda_hyp=args.lambda_hyp)
            (terms["total"] / args.accum).backward()
        gn = torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
        opt.step()
        if it % 50 == 0 or it == args.iters - 1:
            log(rank, logf, {"iter": it, "task": t_key, "total": float(terms["total"]), "grad_norm": float(gn),
                             "lr_factor": f, "elapsed_s": time.time() - t0, "mem_gb": torch.cuda.max_memory_allocated() / 1e9})
        if (it + 1) % args.eval_every == 0 or it + 1 == args.iters:
            mat_val = eval_prompt_matrix(model, val_ds, seen_ids, list(SEEN_KEYS), rank, world, args.batch * 2, args.workers)
            diag_val = {k: mat_val[k][k]["f1"] for k in SEEN_KEYS}
            mean_v = float(np.mean(list(diag_val.values())))
            improved = mean_v > best["mean_val_f1"]
            if improved:
                best = {"mean_val_f1": mean_v, "iter": it + 1, "val_f1": diag_val}
            log(rank, logf, {"event": "val", "iter": it + 1, "val_f1": diag_val, "mean_val_f1": mean_v, "best": best})
            if rank == 0 and improved:
                torch.save({"model": trainable_state(model), "iter": it + 1, "val": diag_val,
                            "config": dataclasses.asdict(cfg)}, out / "best.pt")
            if world > 1:
                dist.barrier()

    if not args.eval_only:
        log(rank, logf, {"event": "train_done", "seconds": time.time() - t0, "best": best})
    if world > 1:
        dist.barrier()
    ck = torch.load(out / "best.pt", map_location="cpu")
    if ck.get("config") != dataclasses.asdict(cfg):
        diff = sorted(k for k, v in dataclasses.asdict(cfg).items() if (ck.get("config") or {}).get(k) != v)
        raise SystemExit(f"model settings differ from the checkpoint: {diff}")
    load_checked(model, ck["model"])

    all_ids = list(range(len(ALL_KEYS)))
    full_matrix = eval_prompt_matrix(model, test_ds, all_ids, list(ALL_KEYS), rank, world, args.batch * 2, args.workers)
    swap_dir = eval_directional_swap(model, test_ds, rank, world, args.batch * 2, args.workers)
    matched_seen = {k: full_matrix[k][k] for k in SEEN_KEYS}
    off_diag_drops = {}
    for k in SEEN_KEYS:
        others = [full_matrix[p][k]["f1"] for p in SEEN_KEYS if p != k]
        off_diag_drops[k] = float(full_matrix[k][k]["f1"] - np.mean(others))

    # Zero-shot held-out task evaluation
    if cfg.reasoner == "qwen":
        zs_res = full_matrix[HOLDOUT_KEY][HOLDOUT_KEY]
        zs_choice = {"rule": "unseen natural-language prompt"}
    else:
        val_hold = eval_prompt_matrix(model, val_ds, seen_ids, [HOLDOUT_KEY], rank, world, args.batch * 2, args.workers)
        best_seen = max(SEEN_KEYS, key=lambda k: val_hold[k][HOLDOUT_KEY]["f1"])
        zs_res = full_matrix[best_seen][HOLDOUT_KEY]
        zs_choice = {"rule": "seen task embedding with best validation F1 on held-out task", "chosen": best_seen,
                     "val_f1_by_seen": {k: val_hold[k][HOLDOUT_KEY]["f1"] for k in SEEN_KEYS}}

    summary = {
        "selected_iter": ck["iter"],
        "selected_val": ck["val"],
        "matched_seen": matched_seen,
        "mean_seen_f1": float(np.mean([matched_seen[k]["f1"] for k in SEEN_KEYS])),
        "prompt_selectivity_drop_f1": off_diag_drops,
        "mean_prompt_selectivity_drop_f1": float(np.mean(list(off_diag_drops.values()))),
        "holdout_zero_shot": {"task": HOLDOUT_KEY, "metrics": zs_res, "choice": zs_choice},
        "cross_prompt_f1_matrix": {p: {t: full_matrix[p][t]["f1"] for t in ALL_KEYS} for p in ALL_KEYS},
        "directional_swap_consistency": {
            "swapped_growth_on_demolition_f1": swap_dir["building_growth"]["building_demolition"]["f1"],
            "swapped_growth_on_growth_f1": swap_dir["building_growth"]["building_growth"]["f1"],
            "swapped_demolition_on_growth_f1": swap_dir["building_demolition"]["building_growth"]["f1"],
            "swapped_demolition_on_demolition_f1": swap_dir["building_demolition"]["building_demolition"]["f1"],
            "full": swap_dir,
        },
    }
    if rank == 0:
        (out / "test_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(rank, logf, {"event": "test", "mean_seen_f1": summary["mean_seen_f1"],
                     "mean_selectivity_drop": summary["mean_prompt_selectivity_drop_f1"],
                     "holdout_f1": zs_res["f1"]})
    if world > 1:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
