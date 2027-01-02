"""Matched-pair analysis of the LLM reasoner across benchmarks (paired image bootstrap + combined test).

usage: python tools/llm_effect_meta.py --pairs tools/llm_pairs.json --root work/runs_v2 --out research/LLM_EFFECT_META

Each pair compares two runs that differ ONLY in the reasoner (identical data, schedule, seed, decoder and
alignment definition, as defined in EXPERIMENT_PLAN.md). For every pair: F1/IoU of both, the point difference,
the 95 % paired image-bootstrap interval and the paired sign-flip permutation p (as tools/paired_bootstrap.py).
Combined over pairs: number of positive differences with an exact two-sided sign test, the inverse-variance
weighted mean difference (fixed effect, bootstrap variances) with its z-test, and a stratified sign-flip
permutation test of the summed standardized differences (images flipped within each benchmark).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def load_counts(path: Path):
    d = np.load(path, allow_pickle=False)
    names = [str(n) for n in d["names"]]
    counts = d["counts"]
    images = sorted({n.split("@")[0] for n in names})
    idx = {im: i for i, im in enumerate(images)}
    agg = np.zeros((len(images), 4), np.int64)
    for n, c in zip(names, counts):
        agg[idx[n.split("@")[0]]] += c
    return images, agg


def f1_iou(c):
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1), tp / np.maximum(tp + fp + fn, 1)


def binom_two_sided(k: int, n: int) -> float:
    pk = [math.comb(n, i) / 2 ** n for i in range(n + 1)]
    obs = pk[k]
    return float(min(1.0, sum(p for p in pk if p <= obs + 1e-15)))


def pool_subset(sub_rows: list[dict], sub_perm: list[tuple[float, np.ndarray]]) -> dict:
    if not sub_rows:
        return {}
    k = sum(r["diff_f1"] > 0 for r in sub_rows)
    dd = np.array([r["diff_f1"] / 100.0 for r in sub_rows])
    ses = np.array([max(r["se_f1"] / 100.0, 1e-9) for r in sub_rows])
    w = 1.0 / (ses ** 2)
    mean_fe = float((w * dd).sum() / w.sum())
    se_fe = float(1.0 / math.sqrt(w.sum()))
    z_fe = mean_fe / se_fe
    p_fe = float(math.erfc(abs(z_fe) / math.sqrt(2)))

    # Cochran's Q, Higgins I^2, and DerSimonian-Laird random-effects estimator
    q_stat = float((w * (dd - mean_fe) ** 2).sum())
    df = max(len(sub_rows) - 1, 1)
    i2 = float(max(0.0, (q_stat - df) / max(q_stat, 1e-12))) if len(sub_rows) > 1 else 0.0
    c_denom = float(w.sum() - (w ** 2).sum() / w.sum())
    tau2 = float(max(0.0, (q_stat - df) / max(c_denom, 1e-12))) if len(sub_rows) > 1 else 0.0
    w_re = 1.0 / (ses ** 2 + tau2)
    mean_re = float((w_re * dd).sum() / w_re.sum())
    se_re = float(1.0 / math.sqrt(w_re.sum()))
    z_re = mean_re / se_re
    p_re = float(math.erfc(abs(z_re) / math.sqrt(2)))

    obs = float(sum(t for t, _ in sub_perm))
    null = sum(nv for _, nv in sub_perm)
    return {
        "n_pairs": len(sub_rows),
        "n_positive": int(k),
        "sign_test_p_two_sided": binom_two_sided(int(k), len(sub_rows)),
        "fixed_effect_mean_diff_f1": mean_fe * 100,
        "fixed_effect_se": se_fe * 100,
        "fixed_effect_z": z_fe,
        "fixed_effect_p_two_sided": p_fe,
        "cochran_q": q_stat,
        "heterogeneity_df": len(sub_rows) - 1,
        "higgins_i2_pct": i2 * 100,
        "dl_tau_f1": math.sqrt(tau2) * 100,
        "random_effects_mean_diff_f1": mean_re * 100,
        "random_effects_se": se_re * 100,
        "random_effects_z": z_re,
        "random_effects_p_two_sided": p_re,
        "unweighted_mean_diff_f1": float(dd.mean()) * 100,
        "stratified_sum_z": obs,
        "stratified_perm_p_two_sided": float((np.abs(null) >= abs(obs) - 1e-12).mean()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    pairs = json.loads(Path(args.pairs).read_text())["pairs"]
    rng = np.random.default_rng(args.seed)
    rows, ok_perm = [], []
    for p in pairs:
        pa = (Path(args.root) / p["a"]) if str(p["a"]).endswith(".npz") else (Path(args.root) / p["a"] / "test_per_tile.npz")
        pb = (Path(args.root) / p["b"]) if str(p["b"]).endswith(".npz") else (Path(args.root) / p["b"] / "test_per_tile.npz")
        if not (pa.exists() and pb.exists()):
            rows.append({**p, "status": "missing", "missing": [str(x) for x in (pa, pb) if not x.exists()]})
            continue
        ia, ca = load_counts(pa)
        ib, cb = load_counts(pb)
        if ia != ib:
            raise SystemExit(f"image sets differ for {p}")
        fa, ua = f1_iou(ca.sum(0))
        fb, ub = f1_iou(cb.sum(0))
        draws = rng.integers(0, len(ia), size=(args.n, len(ia)))
        dfb = f1_iou(ca[draws].sum(1))[0] - f1_iou(cb[draws].sum(1))[0]
        flips = rng.integers(0, 2, size=(args.n, len(ia))).astype(bool)[..., None]
        dperm = f1_iou(np.where(flips, cb[None], ca[None]).sum(1))[0] - f1_iou(np.where(flips, ca[None], cb[None]).sum(1))[0]
        d = float(fa - fb)
        se = float(dfb.std(ddof=1))
        row = {**p, "status": "ok", "n_images": len(ia), "a_f1": float(fa) * 100, "b_f1": float(fb) * 100,
               "a_iou": float(ua) * 100, "b_iou": float(ub) * 100, "diff_f1": d * 100,
               "ci95_f1": [float(np.percentile(dfb, 2.5)) * 100, float(np.percentile(dfb, 97.5)) * 100],
               "se_f1": se * 100, "perm_p_two_sided": float((np.abs(dperm) >= abs(d) - 1e-12).mean())}
        rows.append(row)
        ok_perm.append((row, (d / max(se, 1e-9), dperm / max(se, 1e-9))))
    ok = [r for r, _ in ok_perm]
    combined = pool_subset(ok, [pp for _, pp in ok_perm]) if ok else {}
    by_regime: dict[str, dict] = {}
    regimes = sorted({r.get("regime", "") for r in ok if r.get("regime")})
    for reg in regimes:
        sub_r = [r for r, _ in ok_perm if r.get("regime") == reg]
        sub_p = [pp for r, pp in ok_perm if r.get("regime") == reg]
        by_regime[reg] = pool_subset(sub_r, sub_p)
    res = {"pairs": rows, "combined": combined, "by_regime": by_regime, "n_boot": args.n, "seed": args.seed}
    out = Path(args.out)
    out.with_suffix(".json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    lines = ["# Matched LLM-vs-no-LLM pairs (auto-generated by tools/llm_effect_meta.py)", "",
             "| benchmark | regime | setting | a (LLM) | b (no LLM) | F1 a | F1 b | ΔF1 | 95% CI | perm p |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        reg_lbl = r.get("regime", "")
        if r["status"] != "ok":
            lines.append(f"| {r['benchmark']} | {reg_lbl} | {r['setting']} | {r['a']} | {r['b']} | missing | | | | |")
            continue
        lines.append(f"| {r['benchmark']} | {reg_lbl} | {r['setting']} | {r['a']} | {r['b']} | {r['a_f1']:.2f} | {r['b_f1']:.2f} | {r['diff_f1']:+.2f} | "
                     f"[{r['ci95_f1'][0]:+.2f}, {r['ci95_f1'][1]:+.2f}] | {r['perm_p_two_sided']:.4f} |")
    if combined:
        lines += [
            "",
            f"Combined (all {combined['n_pairs']} binary-mask pairs): {combined['n_positive']}/{combined['n_pairs']} positive (sign test p = {combined['sign_test_p_two_sided']:.4f}); "
            f"heterogeneity Q = {combined['cochran_q']:.2f} (df = {combined['heterogeneity_df']}, I^2 = {combined['higgins_i2_pct']:.1f}%, tau = {combined['dl_tau_f1']:.3f} F1); "
            f"random-effects mean ΔF1 = {combined['random_effects_mean_diff_f1']:+.3f} ± {combined['random_effects_se']:.3f} "
            f"(z = {combined['random_effects_z']:.2f}, p = {combined['random_effects_p_two_sided']:.2g}); "
            f"fixed-effect mean ΔF1 = {combined['fixed_effect_mean_diff_f1']:+.3f} ± {combined['fixed_effect_se']:.3f} "
            f"(z = {combined['fixed_effect_z']:.2f}, p = {combined['fixed_effect_p_two_sided']:.2g}); "
            f"stratified permutation p = {combined['stratified_perm_p_two_sided']:.4f}.",
        ]
    for reg, cs in by_regime.items():
        lines.append(
            f"- Regime `{reg}` ({cs['n_pairs']} pairs, {cs['n_positive']}/{cs['n_pairs']} positive): "
            f"random-effects ΔF1 = {cs['random_effects_mean_diff_f1']:+.3f} ± {cs['random_effects_se']:.3f} (p = {cs['random_effects_p_two_sided']:.3g}), "
            f"fixed-effect ΔF1 = {cs['fixed_effect_mean_diff_f1']:+.3f} ± {cs['fixed_effect_se']:.3f} (p = {cs['fixed_effect_p_two_sided']:.3g}), "
            f"stratified perm p = {cs['stratified_perm_p_two_sided']:.4f}."
        )
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
