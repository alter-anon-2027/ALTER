"""Paired bootstrap of the F1 / IoU difference between two systems on the same test tiles.

Usage: python tools/paired_bootstrap.py <a/test_per_tile.npz> <b/test_per_tile.npz> [--n 5000] [--seed 0]
Resampling unit: the source image (tiles of one image are correlated); names are "<image>@<y>_<x>".
Reports F1/IoU of both systems on the full test set, the mean bootstrap difference (a - b) and its 95%
percentile interval (paired image bootstrap), and a paired sign-flip permutation test: under H0 the two
systems are exchangeable per image, so each image's counts are swapped between a and b with probability
1/2; p_two_sided = P(|d_perm| >= |d_obs|), p_one_sided = P(d_perm >= d_obs) (H1: a > b).
"""

from __future__ import annotations

import argparse
import json

import numpy as np


def load(path):
    d = np.load(path, allow_pickle=False)
    return {str(n): c for n, c in zip(d["names"], d["counts"])}


def scores(c):
    tp, fp, fn, _ = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    iou = tp / np.maximum(tp + fp + fn, 1)
    return f1, iou


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    A, B = load(args.a), load(args.b)
    if set(A) != set(B):
        raise SystemExit(f"tile sets differ: {len(set(A) ^ set(B))} tiles")
    images = sorted({n.split("@")[0] for n in A})
    idx = {im: i for i, im in enumerate(images)}
    ca = np.zeros((len(images), 4), np.int64)
    cb = np.zeros((len(images), 4), np.int64)
    for n in A:
        ca[idx[n.split("@")[0]]] += A[n]
        cb[idx[n.split("@")[0]]] += B[n]
    rng = np.random.default_rng(args.seed)
    draws = rng.integers(0, len(images), size=(args.n, len(images)))
    sa, sb = ca[draws].sum(1), cb[draws].sum(1)
    fa, ia = scores(sa)
    fb, ib = scores(sb)
    df, di = fa - fb, ia - ib
    full_a, full_b = scores(ca.sum(0)), scores(cb.sum(0))
    flips = rng.integers(0, 2, size=(args.n, len(images))).astype(bool)[..., None]
    pa = np.where(flips, cb[None], ca[None]).sum(1)
    pb = np.where(flips, ca[None], cb[None]).sum(1)
    perm = {}
    for k, idx_ in (("f1", 0), ("iou", 1)):
        d_obs = full_a[idx_] - full_b[idx_]
        d_perm = scores(pa)[idx_] - scores(pb)[idx_]
        perm[k] = {"p_two_sided": float((np.abs(d_perm) >= abs(d_obs) - 1e-12).mean()),
                   "p_one_sided_a_gt_b": float((d_perm >= d_obs - 1e-12).mean())}
    res = {
        "n_images": len(images), "n_boot": args.n,
        "a": {"f1": float(full_a[0]), "iou": float(full_a[1])}, "b": {"f1": float(full_b[0]), "iou": float(full_b[1])},
        "diff_f1": {"point": float(full_a[0] - full_b[0]), "mean": float(df.mean()), "ci95": [float(np.percentile(df, 2.5)), float(np.percentile(df, 97.5))], "bootstrap_tail_le_0": float((df <= 0).mean()), "permutation": perm["f1"]},
        "diff_iou": {"point": float(full_a[1] - full_b[1]), "mean": float(di.mean()), "ci95": [float(np.percentile(di, 2.5)), float(np.percentile(di, 97.5))], "bootstrap_tail_le_0": float((di <= 0).mean()), "permutation": perm["iou"]},
    }
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
