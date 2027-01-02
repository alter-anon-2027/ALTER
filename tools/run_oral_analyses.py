"""Idempotent post-hoc inference & qualitative pack runner for Oral-Expansion runs (Blocks O1-O4).

Supports:
  --target node_b_wave1      : 1-GPU sweep (<6 GB VRAM) for completed O2 S2Looking ablations & O4 baselines on node_b
  --target node_a_final_oral : Balanced dual-GPU sweep for O2/O3/O1 runs + full qualitative pack (incl. joint CLCD/CDD & 8B prompt) on node_a
  --target node_b_final_oral : Balanced dual-GPU sweep for O2/O4/O1 runs + full qualitative pack on node_b
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

PRINT_LOCK = threading.Lock()

O4_GPU0 = [
    ("bl_levir_change3d_s17", ["--with-robustness"]),
    ("bl_s2looking_change3d_s17", ["--with-robustness"]),
    ("bl_whu_change3d_s17", []),
    ("bl_sysu_change3d_s17", []),
    ("bl_cdd_change3d_s17", []),
    ("bl_second_change3d_s17", []),
]

O4_GPU1 = [
    ("bl_levir_mambabcd_s17", ["--with-robustness"]),
    ("bl_s2looking_mambabcd_s17", ["--with-robustness"]),
    ("bl_whu_mambabcd_s17", []),
    ("bl_sysu_mambabcd_s17", []),
    ("bl_cdd_mambabcd_s17", []),
    ("bl_second_mambascd_s17", []),
    ("bl_cdd_changevit_s17", []),
    ("bl_cdd_bit_s17", []),
    ("bl_s2looking_changevit_s17", []),
    ("bl_s2looking_bit_s17", []),
    ("bl_s2looking_bit_pt_s17", []),
]


def log(tag: str, msg: str) -> None:
    with PRINT_LOCK:
        print(f"[{time.strftime('%F %T')}][{tag}] {msg}", flush=True)


def run_battery(gpu: int, code_dir: Path, run_dir: Path, batch: int = 8, flags: list[str] | None = None) -> None:
    if not (run_dir / "best.pt").exists() or not (run_dir / "test_metrics.json").exists():
        log(f"GPU{gpu}", f"SKIP (not ready): {run_dir.name}")
        return
    cmd = [
        sys.executable,
        "tools/alter_analysis_battery.py",
        str(run_dir),
        "--gpu",
        str(gpu),
        "--batch",
        str(batch),
    ] + (flags or [])
    env = os.environ.copy()
    env["PYTHONPATH"] = str(code_dir) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    log(f"GPU{gpu}", "START: " + " ".join(cmd))
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(code_dir), env=env)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Battery failed on {run_dir.name} rc={proc.returncode} ({dt:.1f}s)")
    log(f"GPU{gpu}", f"DONE ({dt:.1f}s): {run_dir.name}")


def run_qualitative(gpu: int, code_dir: Path, tier: str = "all") -> None:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONPATH"] = str(code_dir) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cmd = [sys.executable, "tools/extract_qualitative_pack.py", "--max-vram-tier", tier]
    log(f"GPU{gpu}", f"QUALITATIVE ({tier}) START")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(code_dir), env=env)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"extract_qualitative_pack ({tier}) failed rc={proc.returncode}")
    log(f"GPU{gpu}", f"QUALITATIVE ({tier}) DONE ({dt:.1f}s)")


def node_b_wave1_1gpu(gpu: int, code_dir: Path, runs: Path) -> None:
    run_battery(gpu, code_dir, runs / "alter_abl_s2l_ref_s17", batch=8, flags=["--with-robustness"])
    run_battery(gpu, code_dir, runs / "alter_abl_s2l_nocorr_s17", batch=8, flags=["--with-robustness"])
    run_battery(gpu, code_dir, runs / "alter_abl_s2l_stockmllm_s17", batch=8, flags=[])
    for rname, fl in O4_GPU0 + O4_GPU1:
        run_battery(gpu, code_dir, runs / rname, batch=8, flags=fl)
    run_qualitative(gpu, code_dir, tier="2b")


def node_a_final_oral(code_dir: Path, runs: Path) -> None:
    errs: list[str] = []

    def g0() -> None:
        try:
            run_battery(0, code_dir, runs / "alter_abl_s2l_convhead_s17", batch=8, flags=[])
            run_battery(0, code_dir, runs / "alter_whu_8b_s23", batch=6, flags=[])
            run_battery(0, code_dir, runs / "alter_second_8b_s23", batch=6, flags=[])
            run_qualitative(0, code_dir, tier="all")
        except Exception as exc:
            errs.append(f"GPU0: {exc!r}")

    def g1() -> None:
        try:
            run_battery(1, code_dir, runs / "alter_abl_s2l_llmonly_s17", batch=8, flags=[])
            run_battery(1, code_dir, runs / "alter_levir_8b_s29", batch=6, flags=[])
            run_battery(1, code_dir, runs / "alter_sysu_8b_s29", batch=6, flags=[])
            run_battery(1, code_dir, runs / "alter_cdd_8b_s23", batch=6, flags=[])
            run_battery(1, code_dir, runs / "alter_s2looking_8b_s23", batch=6, flags=[])
        except Exception as exc:
            errs.append(f"GPU1: {exc!r}")

    t0 = threading.Thread(target=g0, daemon=False)
    t1 = threading.Thread(target=g1, daemon=False)
    t0.start()
    t1.start()
    t0.join()
    t1.join()
    if errs:
        raise RuntimeError("; ".join(errs))


def node_b_final_oral(code_dir: Path, runs: Path) -> None:
    errs: list[str] = []

    def g0() -> None:
        try:
            run_battery(0, code_dir, runs / "alter_abl_s2l_ref_s17", batch=8, flags=["--with-robustness"])
            run_battery(0, code_dir, runs / "alter_abl_s2l_stockmllm_s17", batch=8, flags=[])
            for rname, fl in O4_GPU0:
                run_battery(0, code_dir, runs / rname, batch=8, flags=fl)
            run_battery(0, code_dir, runs / "alter_whu_8b_s29", batch=6, flags=[])
            run_battery(0, code_dir, runs / "alter_second_8b_s29", batch=6, flags=[])
            run_qualitative(0, code_dir, tier="all")
        except Exception as exc:
            errs.append(f"GPU0: {exc!r}")

    def g1() -> None:
        try:
            run_battery(1, code_dir, runs / "alter_abl_s2l_nocorr_s17", batch=8, flags=["--with-robustness"])
            for rname, fl in O4_GPU1:
                run_battery(1, code_dir, runs / rname, batch=8, flags=fl)
            run_battery(1, code_dir, runs / "alter_sysu_8b_s23", batch=6, flags=[])
            run_battery(1, code_dir, runs / "alter_cdd_8b_s29", batch=6, flags=[])
            run_battery(1, code_dir, runs / "alter_s2looking_8b_s29", batch=6, flags=[])
        except Exception as exc:
            errs.append(f"GPU1: {exc!r}")

    t0 = threading.Thread(target=g0, daemon=False)
    t1 = threading.Thread(target=g1, daemon=False)
    t0.start()
    t1.start()
    t0.join()
    t1.join()
    if errs:
        raise RuntimeError("; ".join(errs))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["node_b_wave1", "node_a_final_oral", "node_b_final_oral"], required=True)
    ap.add_argument("--runs-dir", default=os.path.join(os.environ.get("ALTER_ROOT", "."), "runs"))
    ap.add_argument("--gpu", type=int, default=None, help="Physical GPU index for node_b_wave1 (defaults to CUDA_VISIBLE_DEVICES or 0)")
    args = ap.parse_args()

    code_dir = Path(__file__).resolve().parents[1]
    runs = Path(args.runs_dir)

    if args.target == "node_b_wave1":
        phys_gpu = args.gpu if args.gpu is not None else int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0")
        node_b_wave1_1gpu(phys_gpu, code_dir, runs)
    elif args.target == "node_a_final_oral":
        node_a_final_oral(code_dir, runs)
    else:
        node_b_final_oral(code_dir, runs)

    print(f"ORAL ANALYSES SUCCEEDED FOR {args.target}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
