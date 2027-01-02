"""Language-defined multi-benchmark training: one ReGLoB-CD model for several change definitions.

Each benchmark annotates "change" differently. The LLM reasoner reads the benchmark's change definition as
its instruction; models without the LLM receive a learned per-task embedding instead (fair non-language
control). Every iteration draws one benchmark uniformly (same choice on all ranks, deterministic in the
iteration index) and a batch from it. Selection: mean validation F1 over the training benchmarks.
A benchmark can be held out (--holdout) and is then evaluated zero-shot from its definition alone.

torchrun --nproc_per_node=2 -m reglob.train_joint --tasks LEVIR-CD=building,WHU-CD=building,... --out RUN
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

from .data.cd_dataset import ChangeDataset, label_encoding_of, list_names
from .losses import total_loss
from .models.reglob import ReGLoBCD, ReGLoBConfig
from .train import evaluate, load_checked, log, setup_dist, trainable_state

DEFINITIONS = {
    "building": "The two images show the same place at two different times. Find every building that was newly built, "
                "demolished or substantially expanded; ignore all other changes and differences of illumination, season, "
                "viewpoint and registration.",
    "landcover": "The two images show the same place at two different times. Find every region whose land cover or use "
                 "really changed, such as new buildings, construction ground, roads, vegetation removal or growth and "
                 "water changes; ignore illumination, season, viewpoint and registration differences.",
    "seasonal_objects": "The two images show the same place at two different times and seasons. Find every real change "
                        "of objects such as buildings, roads and cars; ignore seasonal differences of vegetation, snow "
                        "and soil, as well as illumination, viewpoint and registration differences.",
    "cropland": "The two images show the same agricultural area at two different times. Find every cropland parcel "
                "whose land cover or cultivation status converted to or from buildings, roads, bare construction land, "
                "water or woodland; ignore seasonal crop phenology, harvesting cycles, illumination and registration differences.",
}
R = os.environ.get("REGLOB_DATA_ROOT", "data/processed")


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True, help="DATASET=definition_key,... (order defines task ids)")
    ap.add_argument("--holdout", default=None, help="DATASET=definition_key evaluated zero-shot, not trained")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-decoder", type=float, default=4e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=6000)
    ap.add_argument("--max-val-items", type=int, default=None)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lambda-aux", type=float, default=0.4)
    ap.add_argument("--lambda-hyp", type=float, default=0.1)
    ap.add_argument("--preset", default="v2", choices=["v2", "alter"])
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--reasoner", default="qwen")
    ap.add_argument("--temporal-offset", type=int, default=None)
    ap.add_argument("--corr-align", default=None)
    ap.add_argument("--corr-source", default=None, help="llm | vit (default: llm with the Qwen reasoner, vit without)")
    ap.add_argument("--compile", action="store_true", help="wrap forward module with torch.compile")
    ap.add_argument("--eval-only", action="store_true", help="re-run the test protocol on <out>/best.pt")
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

    pairs = [t.split("=") for t in args.tasks.split(",")]
    holds = [t.split("=") for t in args.holdout.split(",") if t.strip()] if args.holdout else []
    keys = []
    for _, k in pairs + holds:
        if k not in DEFINITIONS:
            raise SystemExit(f"unknown definition {k}")
        if k not in keys:
            keys.append(k)
    corr_source = args.corr_source or ("llm" if args.reasoner == "qwen" else "vit")
    cfg = ReGLoBConfig(reasoner=args.reasoner, corr_source=corr_source,
                       task_definitions=tuple(DEFINITIONS[k] for k in keys))
    if args.preset == "alter":
        from .models.reglob import apply_alter_preset

        apply_alter_preset(cfg)
    if args.temporal_offset is not None:
        cfg.temporal_offset = args.temporal_offset
    if args.corr_align is not None:
        cfg.corr_align = args.corr_align.lower() == "true"
    cfg.corr_source = args.corr_source or ("llm" if args.reasoner == "qwen" else "vit")
    if args.model_path:
        cfg.model_path = args.model_path
    task_of = {k: i for i, k in enumerate(keys)}
    task_of_dataset = {ds: task_of[k] for ds, k in pairs + holds}
    # the exact training/holdout partition (ordered training pairs + holdout pair(s)) identifies the run
    hold_part = [list(h) for h in holds] if len(holds) > 1 else (list(holds[0]) if holds else None)
    partition = {"train": [list(p) for p in pairs], "holdout": hold_part}
    if args.eval_only:
        # eval-only is bound to the saved run: same benchmarks, same definition per benchmark, same holdout
        saved = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
        if (saved.get("definition_keys") != keys or saved.get("task_of_dataset") != task_of_dataset
                or saved.get("partition") != partition):
            raise SystemExit(f"--tasks/--holdout differ from the saved run: {saved.get('partition')} vs {partition}")
    if rank == 0 and not args.eval_only:
        (out / "run_config.json").write_text(json.dumps({"args": vars(args), "model_config": dataclasses.asdict(cfg),
                                                         "definition_keys": keys, "task_of_dataset": task_of_dataset,
                                                         "partition": partition, "world_size": world, "host": socket.gethostname(),
                                                         "started": time.strftime("%F %T")},
                                                        indent=2, default=str), encoding="utf-8")
    model = ReGLoBCD(cfg).cuda()
    log(rank, logf, {"event": "model_loaded", "trainable_params": sum(p.numel() for p in model.trainable_parameters())})

    sets = []
    for ds, k in pairs:
        root = f"{R}/{ds}"
        enc = label_encoding_of(root, "train")
        names = {sp: set(list_names(Path(root), sp)) for sp in ("train", "val", "test")}
        if names["train"] & names["test"] or names["train"] & names["val"]:
            raise SystemExit(f"split overlap in {ds}")
        sets.append({
            "name": ds, "task": task_of[k],
            "train": ChangeDataset(root, "train", crop=args.crop, train=True, label_threshold=enc, aug_seed=args.seed),
            "val": ChangeDataset(root, "val", crop=args.crop, train=False, label_threshold=enc, max_items=args.max_val_items),
            "test": ChangeDataset(root, "test", crop=args.crop, train=False, label_threshold=enc),
        })
    holdouts = []
    for h_ds, h_k in holds:
        root = f"{R}/{h_ds}"
        enc_h = label_encoding_of(root, "train")
        names_h = {sp: set(list_names(Path(root), sp)) for sp in ("train", "val", "test")}
        if names_h["train"] & names_h["test"] or names_h["train"] & names_h["val"] or names_h["val"] & names_h["test"]:
            raise SystemExit(f"split overlap in holdout {h_ds}")
        holdouts.append({
            "name": h_ds, "task": task_of[h_k],
            "val": ChangeDataset(root, "val", crop=args.crop, train=False, label_threshold=enc_h, max_items=args.max_val_items),
            "test": ChangeDataset(root, "test", crop=args.crop, train=False, label_threshold=enc_h),
        })

    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    model._ddp_params_and_buffers_to_ignore = frozen + [n for n, _ in model.named_buffers()]
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local], find_unused_parameters=True,
                                                    broadcast_buffers=False) if world > 1 else model
    if args.compile:
        ddp = torch.compile(ddp)
    lora, dec, nodec = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (lora if ("lora_" in n or n.startswith("small.")) else nodec if (p.ndim <= 1 or n.endswith(".bias")) else dec).append(p)
    opt = torch.optim.AdamW([{"params": lora, "lr": args.lr, "weight_decay": 0.0},
                             {"params": dec, "lr": args.lr_decoder, "weight_decay": args.weight_decay},
                             {"params": nodec, "lr": args.lr_decoder, "weight_decay": 0.0}])
    base = [g["lr"] for g in opt.param_groups]

    def stream(i: int):
        ds = sets[i]["train"]
        per = len(ds) // world
        epoch = 0
        while True:
            g = torch.Generator()
            g.manual_seed(args.seed * 1000 + epoch * 31 + i)
            shard = torch.randperm(len(ds), generator=g).tolist()[rank::world][: (per // args.batch) * args.batch]
            ds.epoch = epoch
            lg = torch.Generator()
            lg.manual_seed(args.seed * 100003 + epoch * 101 + rank * 7 + i)
            for b in DataLoader(Subset(ds, shard), batch_size=args.batch, num_workers=args.workers, pin_memory=True,
                                drop_last=True, generator=lg):
                yield b
            epoch += 1

    streams = [stream(i) for i in range(len(sets))]
    best = {"mean_val_f1": -1.0, "iter": -1}
    t0 = time.time()
    for it in range(0 if args.eval_only else args.iters):
        f = (it + 1) / args.warmup if it < args.warmup else 0.5 * (1 + math.cos(math.pi * (it - args.warmup) / max(1, args.iters - args.warmup)))
        for g, b0 in zip(opt.param_groups, base):
            g["lr"] = b0 * f
        i = random.Random(args.seed * 7919 + it).randrange(len(sets))  # same benchmark on all ranks
        opt.zero_grad(set_to_none=True)
        for _a in range(args.accum):
            b = next(streams[i])
            b = {k: (v.cuda(non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = ddp(b["img1"], b["img2"], task=sets[i]["task"])
            terms = total_loss(o, b, args.lambda_aux, lambda_hyp=args.lambda_hyp)
            (terms["total"] / args.accum).backward()
        gn = torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
        opt.step()
        if it % 50 == 0:
            log(rank, logf, {"iter": it, "dataset": sets[i]["name"], "total": float(terms["total"]), "grad_norm": float(gn),
                             "lr_factor": f, "elapsed_s": time.time() - t0, "mem_gb": torch.cuda.max_memory_allocated() / 1e9})
        if (it + 1) % args.eval_every == 0 or it + 1 == args.iters:
            eval_bs = args.batch if args.compile else args.batch * 2
            vals = {s["name"]: evaluate(model, s["val"], rank, world, eval_bs, args.workers, False, 6, task=s["task"])["f1"] for s in sets}
            mean = float(np.mean(list(vals.values())))
            improved = mean > best["mean_val_f1"]
            if improved:
                best = {"mean_val_f1": mean, "iter": it + 1, "val": vals}
            log(rank, logf, {"event": "val", "iter": it + 1, "val_f1": vals, "mean_val_f1": mean, "best": best})
            if rank == 0 and improved:
                torch.save({"model": trainable_state(model), "iter": it + 1, "val": vals, "config": dataclasses.asdict(cfg),
                            "definition_keys": keys, "task_of_dataset": task_of_dataset, "partition": partition}, out / "best.pt")
            if world > 1:
                dist.barrier()
    if not args.eval_only:
        log(rank, logf, {"event": "train_done", "seconds": time.time() - t0, "best": best})
    if world > 1:
        dist.barrier()
    ck = torch.load(out / "best.pt", map_location="cpu")
    if ck.get("definition_keys") != keys or ck.get("task_of_dataset") != task_of_dataset or ck.get("partition") != partition:
        raise SystemExit(f"checkpoint partition {ck.get('partition')} != requested {partition}")
    if ck.get("config") != dataclasses.asdict(cfg):  # reasoner, delta, corr settings, definitions, taps ...
        diff = sorted(k for k, v in dataclasses.asdict(cfg).items() if (ck.get("config") or {}).get(k) != v)
        raise SystemExit(f"model settings differ from the checkpoint: {diff}")
    load_checked(model, ck["model"])
    best = {"iter": ck["iter"], "val": ck["val"]}

    def ev(dset, task, tag=None):
        tile = None if tag is None else out / f"test_per_tile_{tag}.npz"
        eval_bs = args.batch if args.compile else args.batch * 2
        return evaluate(model, dset, rank, world, eval_bs, args.workers, False, 6, per_tile_out=tile, task=task)

    results = {}
    for s in sets:
        res = ev(s["test"], s["task"], s["name"])
        res["zero_shot"] = False
        results[s["name"]] = res
    seen = sorted({s["task"] for s in sets})
    for holdout in holdouts:
        # Zero-shot protocol on each held-out benchmark (never trained on):
        #  * LLM reasoner: the benchmark's own natural-language definition, no selection.
        #  * no-LLM control: its embedding row for an unseen definition was never trained, so it cannot follow a
        #    new definition. To give it its best fair chance, it uses the SEEN task embedding with the highest
        #    validation F1 on the held-out benchmark (selection on validation data only; favours the control).
        # Diagnostics for both models: test F1 with every definition (seen ones and the held-out ones).
        diag = {k: ev(holdout["test"], task_of[k])["f1"] for k in keys}
        if cfg.reasoner == "qwen":
            primary, choice = holdout["task"], {"rule": "own definition"}
        else:
            vf = {t: ev(holdout["val"], t)["f1"] for t in seen}
            primary = max(seen, key=lambda t: (vf[t], -t))
            choice = {"rule": "seen task with best held-out validation F1", "val_f1_by_task": {keys[t]: vf[t] for t in seen}}
        res = ev(holdout["test"], primary, holdout["name"])
        res.update({"zero_shot": True, "definition_used": keys[primary], "choice": choice, "test_f1_by_definition": diag})
        results[holdout["name"]] = res
    if rank == 0:
        (out / "test_metrics.json").write_text(json.dumps({"selected": best, "task_of_dataset": task_of_dataset,
                                                           "per_dataset": results}, indent=2), encoding="utf-8")
    log(rank, logf, {"event": "test", "per_dataset_f1": {k: v["f1"] for k, v in results.items()}})
    if world > 1:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
