"""Distributed training / evaluation entry point for ReGLoB-CD v2.

torchrun --nproc_per_node=2 -m reglob.train --data-root ... --out ...

Model selection uses the validation split only. The test split is read once,
after training, with the validation-selected checkpoint.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import socket
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset

import hashlib

from .data.cd_dataset import ChangeDataset, label_encoding_of
from .losses import total_loss
from .metrics import BinaryCM, SemanticChangeCM, transition_ids
from .models.reglob import ReGLoBCD, ReGLoBConfig


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=4, help="per GPU")
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4, help="LoRA / reasoner learning rate")
    ap.add_argument("--lr-decoder", type=float, default=4e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500)
    # optimizer / schedule options for the B9 baselines' official recipes (plan addendum 2026-11-27);
    # the defaults reproduce the ReGLoB-CD recipe exactly
    ap.add_argument("--optimizer", default="adamw", choices=["adamw", "adam", "sgd"])
    ap.add_argument("--momentum", type=float, default=0.9, help="SGD momentum")
    ap.add_argument("--betas", default="0.9,0.999", help="Adam/AdamW betas")
    ap.add_argument("--lr-schedule", default="cosine", choices=["cosine", "linear", "step", "poly"])
    ap.add_argument("--step-iters", type=int, default=0, help="step schedule: multiply the lr by --step-gamma every N iterations")
    ap.add_argument("--step-gamma", type=float, default=0.5)
    ap.add_argument("--poly-power", type=float, default=0.9)
    ap.add_argument("--decay-all", action="store_true",
                    help="weight decay on every parameter (official baseline code builds its optimizer on model.parameters())")
    ap.add_argument("--grad-clip", type=float, default=1.0, help="max gradient norm; 0 disables clipping")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--lambda-aux", type=float, default=0.4)
    ap.add_argument("--lambda-sem", type=float, default=1.0)
    ap.add_argument("--lambda-hyp", type=float, default=0.1)
    ap.add_argument("--sem-sim-loss", default="none", choices=["none", "cosine", "mse"],
                    help="optional official unchanged-pixel semantic consistency term for SCD baselines")
    ap.add_argument("--preset", default="v2", choices=["v2", "alter"], help="model configuration preset before --m-* overrides")
    ap.add_argument("--drop-last-on-done", action="store_true", help="remove last.pt once training + test finish cleanly (keeps best.pt)")
    ap.add_argument("--val-split", default="val")
    ap.add_argument("--test-split", default="test")
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--train-fraction", type=float, default=1.0)
    ap.add_argument("--eval-only", default=None, help="checkpoint to evaluate on the test split")
    ap.add_argument("--skip-test", action="store_true")
    ap.add_argument("--max-val-items", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--baseline", default=None, help="train an external framework (see reglob/baselines.py) instead of ReGLoB-CD")
    ap.add_argument("--compile", action="store_true", help="wrap forward module with torch.compile for kernel-launch-bound models")
    ap.add_argument("--shift-aug", type=int, default=0, help="training misregistration augmentation of date 2 (max px)")
    # model overrides (see ReGLoBConfig)
    for f in dataclasses.fields(ReGLoBConfig):
        name = "--m-" + f.name.replace("_", "-")
        if f.type in ("bool", bool):
            ap.add_argument(name, type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
        elif "Tuple" in str(f.type):
            ap.add_argument(name, type=lambda s: tuple(int(x) for x in s.split(",")), default=None)
        elif "int" in str(f.type) and "Optional" in str(f.type):
            ap.add_argument(name, type=int, default=None)
        elif f.type in ("int", int):
            ap.add_argument(name, type=int, default=None)
        elif f.type in ("float", float):
            ap.add_argument(name, type=float, default=None)
        else:
            ap.add_argument(name, type=str, default=None)
    return ap.parse_args()


def setup_dist():
    if "RANK" in os.environ:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank, world, local = 0, 1, 0
    torch.cuda.set_device(local)
    frac = os.environ.get("REGLOB_MEM_FRACTION")
    if frac:  # hard cap when sharing a GPU with another project's job
        torch.cuda.set_per_process_memory_fraction(float(frac), local)
    return rank, world, local


def log(rank: int, path: Path, row: Dict) -> None:
    if rank == 0:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)


def load_checked(model: torch.nn.Module, sd: Dict[str, torch.Tensor]) -> None:
    """Load a trainable-state checkpoint and fail if any trainable parameter is missing."""
    res = model.load_state_dict(sd, strict=False)
    need = {n for n, p in model.named_parameters() if p.requires_grad}
    need |= set(model.state_dict().keys()) - {n for n, p in model.named_parameters()}  # persistent buffers
    missing = sorted(need & set(res.missing_keys))
    # The only tolerated extras: LoRA pairs of adapters that no longer exist and were provably never trained
    # (lora_b exactly zero => zero contribution), e.g. DeepStack-merger adapters created by pre-fix code for
    # models without the LLM reasoner. Anything else unexpected is an error.
    unexpected = []
    raw_model = model.module if hasattr(model, "module") else model
    for k in res.unexpected_keys:
        if k.endswith(".lora_a") and torch.count_nonzero(sd.get(k[: -len("lora_a")] + "lora_b", torch.ones(1))) == 0:
            continue
        if k.endswith(".lora_b") and torch.count_nonzero(sd[k]) == 0:
            continue
        if k in ("aux_head.weight", "aux_head.bias") and getattr(raw_model, "cfg", None) is not None and raw_model.cfg.task == "scd" and getattr(raw_model, "aux_head", None) is None:
            continue
        unexpected.append(k)
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing trainable {missing[:5]}... ({len(missing)}), unexpected {unexpected[:5]}")


def trainable_state(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    # trainable parameters plus all persistent buffers (e.g. BatchNorm statistics of baselines);
    # the frozen Qwen weights are parameters without gradient and are therefore excluded.
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    names |= {n for n, _ in model.named_buffers()}
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k in names}


@torch.no_grad()
def evaluate(model, ds, rank, world, batch, workers, semantic: bool, num_sem: int, per_tile_out=None, task=None) -> Dict[str, float]:
    """Global confusion-matrix metrics. With ``per_tile_out`` the per-tile (TP, FP, FN, TN) counts are
    gathered and saved (rank 0) for paired bootstrap tests; they do not influence any metric."""
    model.eval()
    tiles = []
    idx = list(range(rank, len(ds), world))
    loader = DataLoader(Subset(ds, idx), batch_size=batch, shuffle=False, num_workers=workers, pin_memory=True)
    cm = BinaryCM()
    scm = SemanticChangeCM(num_sem) if semantic else None
    tcm = SemanticChangeCM(num_sem, transitions=True) if semantic else None
    t0 = time.time()
    for b in loader:
        x1, x2 = b["img1"].cuda(non_blocking=True), b["img2"].cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x1, x2) if task is None else model(x1, x2, task=task)
        pred = (out["logits"].float() > 0).squeeze(1).long()
        cm.update(pred, b["label"])
        if per_tile_out is not None:
            y = b["label"].cuda()
            tp = ((pred == 1) & (y == 1)).flatten(1).sum(1)
            fp = ((pred == 1) & (y == 0)).flatten(1).sum(1)
            fn = ((pred == 0) & (y == 1)).flatten(1).sum(1)
            tn = ((pred == 0) & (y == 0)).flatten(1).sum(1)
            for n, a, b_, c, d in zip(b["name"], tp.tolist(), fp.tolist(), fn.tolist(), tn.tolist()):
                tiles.append((n, a, b_, c, d))
        if scm is not None:
            pc = {}
            for key in ("sem1", "sem2"):
                pc[key] = (out[key].float().argmax(1) + 1).cpu() * pred.cpu()
                scm.update(pc[key], b[key])
            gt_change = b["label"].bool()  # explicit binary change mask (official SECOND evaluator)
            tcm.update(transition_ids(pc["sem1"], pc["sem2"], pred.cpu(), num_sem),
                       transition_ids(b["sem1"], b["sem2"], gt_change, num_sem))
    t = torch.tensor(cm.cm.reshape(-1), dtype=torch.float64, device="cuda")
    if world > 1:
        dist.all_reduce(t)
    cm.cm = t.cpu().numpy().astype(np.int64).reshape(2, 2)
    res = cm.compute()
    if scm is not None:
        h = torch.tensor(scm.hist.reshape(-1), dtype=torch.float64, device="cuda")
        if world > 1:
            dist.all_reduce(h)
        scm.hist = h.cpu().numpy().astype(np.int64).reshape(scm.k, scm.k)
        res.update({"scd_" + k: v for k, v in scm.compute().items()})
        h2 = torch.tensor(tcm.hist.reshape(-1), dtype=torch.float64, device="cuda")
        if world > 1:
            dist.all_reduce(h2)
        tcm.hist = h2.cpu().numpy().astype(np.int64).reshape(tcm.k, tcm.k)
        res.update({"scd37_" + k: v for k, v in tcm.compute().items()})
    res["eval_seconds"] = time.time() - t0
    if per_tile_out is not None:
        allt = [None] * world
        if world > 1:
            dist.all_gather_object(allt, tiles)
        else:
            allt = [tiles]
        if rank == 0:
            rows = sorted(r for part in allt for r in part)
            np.savez_compressed(per_tile_out, names=np.array([r[0] for r in rows]),
                                counts=np.array([r[1:] for r in rows], dtype=np.int64))
    model.train()
    return res


def main() -> int:
    args = parse()
    rank, world, local = setup_dist()
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = out / "train_log.jsonl"

    cfg = ReGLoBConfig()
    if args.preset == "alter":
        from .models.reglob import apply_alter_preset

        if args.m_task is not None:
            cfg.task = args.m_task
        apply_alter_preset(cfg)
    for f in dataclasses.fields(ReGLoBConfig):
        v = getattr(args, "m_" + f.name)
        if v is not None:
            setattr(cfg, f.name, v)
    if args.preset == "alter" and cfg.corr_align and cfg.reasoner != "qwen" and args.m_corr_source is None:
        cfg.corr_source = "vit"
    if args.eval_only and not args.baseline:
        # rebuild exactly the architecture that produced the checkpoint (ignoring CLI preset/--m-* overrides)
        saved = torch.load(args.eval_only, map_location="cpu").get("config")
        if saved:
            cfg = ReGLoBConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in saved.items()})
    semantic = cfg.task == "scd"
    if rank == 0:
        meta = {"args": vars(args), "model_config": dataclasses.asdict(cfg), "world_size": world, "host": socket.gethostname(),
                "torch": torch.__version__, "gpu": torch.cuda.get_device_name(local), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        (out / "run_config.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    t_load = time.time()
    if args.baseline:
        from .baselines import build_baseline

        is_scd_bl = args.baseline.endswith("_scd") or "scd" in args.baseline
        if is_scd_bl != semantic:
            raise SystemExit(f"baseline {args.baseline!r} (scd={is_scd_bl}) disagrees with task={cfg.task!r} (pass --m-task scd for SCD baselines)")
        model = build_baseline(args.baseline).cuda()
        model.trainable_parameters = lambda m=model: [p for p in m.parameters() if p.requires_grad]
        model.lora_report = {}
        if args.lambda_aux != 0.0 and rank == 0:
            print("baseline: forcing lambda_aux=0 (single region term, as in the official recipes)")
        args.lambda_aux = 0.0
    else:
        model = ReGLoBCD(cfg).cuda()
    n_train = sum(p.numel() for p in model.trainable_parameters())
    n_total = sum(p.numel() for p in model.parameters())
    log(rank, logf, {"event": "model_loaded", "seconds": time.time() - t_load, "trainable_params": n_train, "total_params": n_total,
                     "lora_params": sum(model.lora_report.values()), "mem_gb": torch.cuda.memory_allocated() / 1e9,
                     "baseline": args.baseline})

    roles = [("train", args.train_split), ("val", args.val_split), ("test", args.test_split)]
    used = [(r, sp) for r, sp in roles if sp != "none"]
    if len({sp for _, sp in used}) != len(used):
        raise SystemExit(f"train/val/test must name three different splits, got {used}")
    # name-level split-overlap audit (train/val/test must be disjoint)
    from .data.cd_dataset import list_names

    _splits = {sp: set(list_names(Path(args.data_root), sp)) for sp in {args.train_split, args.val_split, args.test_split} if sp != "none"}
    for _a in _splits:
        for _b in _splits:
            if _a < _b and _splits[_a] & _splits[_b]:
                raise SystemExit(f"split overlap {_a}/{_b}: {len(_splits[_a] & _splits[_b])} names")
    # label encoding is decided on the training split only; evaluation splits are checked against it
    enc = label_encoding_of(args.data_root, args.train_split)
    for sp in (args.val_split, args.test_split):
        if sp != "none" and label_encoding_of(args.data_root, sp) != enc:
            raise RuntimeError(f"split {sp} uses a different mask encoding than {args.train_split}")
    test_ds = ChangeDataset(args.data_root, args.test_split, crop=args.crop, train=False, semantic=semantic, label_threshold=enc)
    if args.eval_only:
        sd = torch.load(args.eval_only, map_location="cpu")
        if (sd.get("config") or {}).get("task_definitions") or sd.get("definition_keys"):
            # a joint checkpoint needs its per-benchmark definition; evaluating it here would silently use the
            # default instruction (LLM) or no task embedding (control)
            raise SystemExit("multi-definition checkpoint: evaluate it with `reglob.train_joint --eval-only`")
        load_checked(model, sd["model"])
        torch.cuda.empty_cache()
        eval_bs = args.batch * 2
        res = evaluate(model, test_ds, rank, world, eval_bs, args.workers, semantic, cfg.num_semantic_classes,
                       per_tile_out=out / "test_per_tile.npz")
        res["checkpoint"] = args.eval_only
        if rank == 0:
            (out / "test_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        log(rank, logf, {"event": "test", **res})
        if world > 1:
            dist.destroy_process_group()
        return 0

    train_ds = ChangeDataset(args.data_root, args.train_split, crop=args.crop, train=True, semantic=semantic,
                             label_threshold=enc, aug_seed=args.seed, shift_aug=args.shift_aug)
    if args.train_fraction < 1.0:
        rng = random.Random(1234)
        keep = sorted(rng.sample(range(len(train_ds.names)), max(1, int(round(args.train_fraction * len(train_ds.names))))))
        train_ds.names = [train_ds.names[i] for i in keep]
        if rank == 0:
            (out / "train_subset.json").write_text(json.dumps(train_ds.names), encoding="utf-8")
    # --val-split none: no validation data (e.g. SECOND); the last checkpoint of the fixed schedule is used
    val_ds = None if args.val_split == "none" else ChangeDataset(args.data_root, args.val_split, crop=args.crop, train=False, semantic=semantic, max_items=args.max_val_items, label_threshold=enc)

    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    if world > 1:
        if args.baseline:
            # baselines may contain BatchNorm: keep running statistics synchronized across ranks
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
            ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local], find_unused_parameters=True, broadcast_buffers=True)
        else:
            # ReGLoB-CD has no BatchNorm; the frozen 7.5B backbone is excluded from DDP bookkeeping
            model._ddp_params_and_buffers_to_ignore = frozen + [n for n, _ in model.named_buffers()]
            ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local], find_unused_parameters=True, broadcast_buffers=False)
    else:
        ddp = model
    if args.compile:
        ddp = torch.compile(ddp)

    lora, other_decay, other_no_decay = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "lora_" in n or n.startswith("small."):
            lora.append(p)
        elif p.ndim <= 1 or n.endswith(".bias"):
            other_no_decay.append(p)
        else:
            other_decay.append(p)
    if args.decay_all:
        other_decay, other_no_decay = other_decay + other_no_decay, []
    groups = [
        {"params": lora, "lr": args.lr, "weight_decay": 0.0},
        {"params": other_decay, "lr": args.lr_decoder, "weight_decay": args.weight_decay},
        {"params": other_no_decay, "lr": args.lr_decoder, "weight_decay": 0.0},
    ]
    betas = tuple(float(x) for x in args.betas.split(","))
    if args.optimizer == "adamw":
        opt = torch.optim.AdamW(groups, betas=betas)
    elif args.optimizer == "adam":
        opt = torch.optim.Adam(groups, betas=betas)  # weight_decay = L2 penalty, as torch.optim.Adam in the official code
    else:
        opt = torch.optim.SGD(groups, momentum=args.momentum)
    base_lrs = [g["lr"] for g in opt.param_groups]
    if args.lr_schedule == "step" and args.step_iters <= 0:
        raise SystemExit("--lr-schedule step needs --step-iters > 0")

    def set_lr(it: int) -> float:
        if it < args.warmup:
            f = (it + 1) / args.warmup
        else:
            t = (it - args.warmup) / max(1, args.iters - args.warmup)
            if args.lr_schedule == "cosine":
                f = 0.5 * (1 + math.cos(math.pi * t))
            elif args.lr_schedule == "linear":
                f = 1.0 - t
            elif args.lr_schedule == "poly":
                f = (1.0 - t) ** args.poly_power
            else:
                f = args.step_gamma ** ((it - args.warmup) // args.step_iters)
        for g, b in zip(opt.param_groups, base_lrs):
            g["lr"] = b * f
        return f

    def optim_record() -> dict:
        rec = {"lr": args.lr, "lr_decoder": args.lr_decoder, "weight_decay": args.weight_decay, "warmup": args.warmup,
               "iters": args.iters, "lambda_aux": args.lambda_aux, "lambda_sem": args.lambda_sem,
               "val_split": args.val_split, "max_val_items": args.max_val_items, "eval_every": args.eval_every}
        # recipe options enter the record only when they differ from the ReGLoB-CD defaults, so checkpoints
        # written before these options existed still resume
        extra = {"optimizer": (args.optimizer, "adamw"), "momentum": (args.momentum, 0.9), "betas": (args.betas, "0.9,0.999"),
                 "lr_schedule": (args.lr_schedule, "cosine"), "step_iters": (args.step_iters, 0),
                 "step_gamma": (args.step_gamma, 0.5), "poly_power": (args.poly_power, 0.9),
                 "decay_all": (args.decay_all, False), "grad_clip": (args.grad_clip, 1.0),
                 "lambda_hyp": (args.lambda_hyp, 0.1), "sem_sim_loss": (args.sem_sim_loss, "none")}
        rec.update({k: v for k, (v, d) in extra.items() if v != d})
        return rec

    start_it, best = 0, {"f1": -1.0, "iter": -1}
    last_path, best_path = out / "last.pt", out / "best.pt"
    sampler_meta = {"world": world, "batch": args.batch, "accum": args.accum, "train_items": len(train_ds), "seed": args.seed,
                    "names_sha256": hashlib.sha256("\n".join(train_ds.names).encode()).hexdigest(),
                    "crop": args.crop, "swap_prob": train_ds.swap_prob, "photometric": train_ds.photometric,
                    "label_threshold": train_ds.label_threshold, "train_fraction": args.train_fraction,
                    "shift_aug": args.shift_aug}
    if args.resume and not last_path.exists():
        raise SystemExit(f"--resume given but {last_path} does not exist (refusing to start a fresh run silently)")
    if args.resume:
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        meta = ck.get("sampler", {})
        if meta != sampler_meta:
            raise RuntimeError(f"resume with a different data layout: saved {meta}, now {sampler_meta}")
        if ck.get("config") != dataclasses.asdict(cfg):
            raise RuntimeError(f"resume with a different model configuration: saved {ck.get('config')}, now {dataclasses.asdict(cfg)}")
        opt_now = optim_record()
        if ck.get("optim") != opt_now:
            raise RuntimeError(f"resume with different optimization settings: saved {ck.get('optim')}, now {opt_now}")
        load_checked(model, ck["model"])
        opt.load_state_dict(ck["opt"])
        rng = ck.get("rng", {}).get(str(rank))
        if rng:
            random.setstate(rng["py"])
            np.random.set_state(rng["np"])
            torch.set_rng_state(rng["torch"])
            torch.cuda.set_rng_state(rng["cuda"])
        start_it, best = ck["iter"], ck["best"]
        log(rank, logf, {"event": "resumed", "iter": start_it})

    sampler_seed = args.seed

    per_rank = len(train_ds) // world
    batches_per_epoch = max(1, per_rank // args.batch)

    def batches(start_batch: int = 0):
        # deterministic epoch permutations; resuming skips exactly the batches already consumed
        epoch, offset = divmod(start_batch, batches_per_epoch)
        while True:
            g = torch.Generator()
            g.manual_seed(sampler_seed * 1000 + epoch)
            perm = torch.randperm(len(train_ds), generator=g).tolist()
            shard = perm[rank::world][: batches_per_epoch * args.batch]  # disjoint per rank, equal length
            shard = shard[offset * args.batch :]
            train_ds.epoch = epoch  # read by the forked workers: augmentation = f(seed, epoch, index)
            lg = torch.Generator()
            lg.manual_seed(sampler_seed * 100003 + epoch * 101 + rank)  # deterministic worker seeds per epoch/rank
            loader = DataLoader(Subset(train_ds, shard), batch_size=args.batch, shuffle=False, num_workers=args.workers,
                                pin_memory=True, drop_last=True, persistent_workers=False, generator=lg)
            for b in loader:
                yield b
            epoch, offset = epoch + 1, 0

    it_data = batches(start_it * args.accum)
    ddp.train()
    t0 = time.time()
    seen = 0
    for it in range(start_it, args.iters):
        f = set_lr(it)
        opt.zero_grad(set_to_none=True)
        need_log = (it % 50 == 0 or it == args.iters - 1)
        stats = {}
        for a in range(args.accum):
            b = next(it_data)
            b = {k: (v.cuda(non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outp = ddp(b["img1"], b["img2"])
            terms = total_loss(outp, b, args.lambda_aux, args.lambda_sem, args.lambda_hyp, sem_sim_loss=args.sem_sim_loss)
            (terms["total"] / args.accum).backward()
            if need_log and a == args.accum - 1:
                stats = {k: float(v.detach()) for k, v in terms.items()}
            seen += b["img1"].shape[0] * world
        # max_norm = inf only measures the norm (no clipping)
        gn = torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), args.grad_clip if args.grad_clip > 0 else float("inf"))
        opt.step()
        if need_log:
            el = time.time() - t0
            gn_val = float(gn.detach()) if torch.is_tensor(gn) else float(gn)
            log(rank, logf, {"iter": it, **stats, "grad_norm": gn_val, "lr_factor": f, "samples": seen, "elapsed_s": el,
                             "samples_per_s": seen / max(el, 1e-6), "mem_gb": torch.cuda.max_memory_allocated() / 1e9})
        if (it + 1) % args.eval_every == 0 or it + 1 == args.iters:
            if val_ds is not None:
                torch.cuda.empty_cache()
                eval_bs = args.batch * 2
                res = evaluate(model, val_ds, rank, world, eval_bs, args.workers, semantic, cfg.num_semantic_classes)
                torch.cuda.empty_cache()
                key = "scd_sek" if semantic else "f1"
                score = res[key]
                improved = score > best["f1"]
            else:
                res, key = {"note": "no validation split; last checkpoint selected"}, "last"
                score, improved = float(it + 1), True
            if improved:
                best = {"f1": score, "iter": it + 1, "metric": key}
            log(rank, logf, {"event": "val", "iter": it + 1, **res, "best": best})
            # model-side randomness (LoRA dropout) of every rank, so a resume continues each rank's stream
            mine = {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()}
            gathered = [None] * world
            if world > 1:
                dist.all_gather_object(gathered, mine)
            else:
                gathered = [mine]
            if rank == 0:
                st = trainable_state(model)
                if improved:
                    torch.save({"model": st, "iter": it + 1, "val": res, "config": dataclasses.asdict(cfg)}, best_path)
                torch.save({"model": st, "opt": opt.state_dict(), "iter": it + 1, "best": best, "config": dataclasses.asdict(cfg),
                            "sampler": sampler_meta, "rng": {str(r): g for r, g in enumerate(gathered)},
                            "optim": optim_record()}, last_path)
            if world > 1:
                dist.barrier()

    total_time = time.time() - t0
    log(rank, logf, {"event": "train_done", "seconds": total_time, "best": best})
    if not args.skip_test:
        if world > 1:
            dist.barrier()
        sd = torch.load(best_path, map_location="cpu")
        load_checked(model, sd["model"])
        torch.cuda.empty_cache()
        eval_bs = args.batch * 2
        res = evaluate(model, test_ds, rank, world, eval_bs, args.workers, semantic, cfg.num_semantic_classes,
                       per_tile_out=out / "test_per_tile.npz")
        res.update({"selected_iter": sd["iter"], "selected_val": sd["val"], "train_seconds": total_time})
        if rank == 0:
            (out / "test_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
            if args.drop_last_on_done and best_path.exists() and last_path.exists():
                last_path.unlink()
        log(rank, logf, {"event": "test", **res})
    if world > 1:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
