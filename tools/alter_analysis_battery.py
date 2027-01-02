"""Idempotent post-hoc inference analysis runner for completed ALTER / control / baseline runs.

Never modifies checkpoints or test_metrics.json; writes JSON diagnostics under <run_dir>/analysis/.
Usage:
  python tools/alter_analysis_battery.py runs/alter_sysu_2b_s17 --gpu 0 --all
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd: list[str], env: dict[str, str]) -> None:
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, env=env, check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--data-base", default=os.path.join(os.environ.get("ALTER_ROOT", "."), "data", "processed"))
    ap.add_argument("--with-cross", action="store_true")
    ap.add_argument("--with-robustness", action="store_true")
    ap.add_argument("--with-mechanism", action="store_true")
    ap.add_argument("--with-tta", action="store_true")
    ap.add_argument("--all", action="store_true", help="Enable cross, robustness, mechanism, and tta (if applicable)")
    ap.add_argument("--predict-indices", default=None, help="Comma-separated outcome-blind tile indices for qualitative maps")
    args = ap.parse_args()

    if args.all:
        args.with_cross = args.with_robustness = args.with_mechanism = args.with_tta = True

    rdir = Path(args.run_dir).resolve()
    ckpt = rdir / "best.pt"
    if not ckpt.exists():
        raise SystemExit(f"missing {ckpt}")
    rcfg = json.loads((rdir / "run_config.json").read_text(encoding="utf-8"))
    rargs = rcfg.get("args", {})
    mcfg = rcfg.get("model_config", {})
    if mcfg.get("task_definitions"):
        print(f"skipping standard single-task battery for multi-definition run {rdir.name}")
        return 0

    ds_root = rargs.get("data_root", "")
    ds_name = Path(ds_root).name
    baseline = rargs.get("baseline")
    task = mcfg.get("task", "bcd")
    reasoner = mcfg.get("reasoner", "qwen")
    mname = Path(mcfg.get("model_path", "")).name
    layers = "0,4,9,14,18,23,27" if "2B" in mname else "0,6,12,17,24,30,35"

    adir = rdir / "analysis"
    adir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    code_dir = Path(__file__).resolve().parents[1]
    env["PYTHONPATH"] = str(code_dir) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    def base_cmd(mode: str, out_file: Path) -> list[str]:
        c = [sys.executable, "-m", "reglob.analyze", mode, "--ckpt", str(ckpt), "--out", str(out_file), "--batch", str(args.batch)]
        if baseline:
            c += ["--baseline", str(baseline)]
        return c

    # 1. Efficiency (always)
    eff_f = adir / "efficiency.json"
    if not eff_f.exists():
        run_cmd(base_cmd("efficiency", eff_f), env)

    if task != "bcd":
        return 0

    # 2. Rich metrics (BF1@2px, ECE, Brier) & temporal-order symmetry
    rich_f = adir / "rich.json"
    if not rich_f.exists():
        run_cmd(base_cmd("rich", rich_f) + ["--data-root", ds_root], env)

    sym_f = adir / "symmetry.json"
    if not sym_f.exists():
        run_cmd(base_cmd("symmetry", sym_f) + ["--data-root", ds_root], env)

    # 3. Sliding-window inference on native 1024^2 benchmarks (LEVIR-CD, S2Looking)
    if ds_name in ("LEVIR-CD", "S2Looking"):
        sl_f = adir / "slide_s128.json"
        if not sl_f.exists():
            run_cmd(base_cmd("slide", sl_f) + ["--data-root", ds_root, "--stride", "128"], env)
        if args.with_tta:
            tta_f = adir / "tta_s128.json"
            if not tta_f.exists():
                run_cmd(base_cmd("tta", tta_f) + ["--data-root", ds_root, "--stride", "128"], env)

    # 4. Cross-dataset zero-shot transfer
    if args.with_cross:
        targets = {
            "LEVIR-CD": ["WHU-CD", "S2Looking"],
            "WHU-CD": ["LEVIR-CD"],
            "SYSU-CD": ["CDD"],
        }.get(ds_name, [])
        for tds in targets:
            cf = adir / f"cross_{tds}.json"
            troot = str(Path(args.data_base) / tds)
            if not cf.exists():
                run_cmd(base_cmd("crossdata", cf) + ["--data-root", troot], env)

    # 5. Shift + photometric robustness
    if args.with_robustness:
        rob_f = adir / "robustness.json"
        if not rob_f.exists():
            run_cmd(base_cmd("robustness", rob_f) + ["--data-root", ds_root], env)

    # 6. Mechanistic probes (correspondence across layers + active/static nuisance hypothesis specialization)
    if args.with_mechanism and not baseline:
        if reasoner == "qwen":
            idx_csv = ",".join(str(i * 12) for i in range(50))
            for spx in (0, 16):
                cf = adir / f"corr_shift{spx}.json"
                if not cf.exists():
                    run_cmd(
                        base_cmd("correspondence", cf)
                        + ["--data-root", ds_root, "--indices", idx_csv, "--layers", layers, "--shift-px", str(spx)],
                        env,
                    )
        if mcfg.get("query_mode", "hypothesis") != "conv":
            hf = adir / "hypotheses_all.json"
            if not hf.exists():
                run_cmd(base_cmd("hypotheses", hf) + ["--data-root", ds_root, "--indices", "all"], env)

    # 7. Outcome-blind tile predictions for TP/FP/FN visual comparison maps
    if args.predict_indices:
        pf = adir / "pred_tiles.json"
        if not pf.exists():
            run_cmd(base_cmd("predict", pf) + ["--data-root", ds_root, "--indices", args.predict_indices], env)

    print(f"completed alter_analysis_battery for {rdir.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
