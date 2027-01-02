"""Dual-GPU post-hoc inference battery for completed 8B (and 2B/B9) checkpoints.

Designed to run inside queue_*_big.txt under gpu_guard.sh (kind=big) so both 24 GB GPUs
are held exclusively while GPU 0 and GPU 1 execute disjoint post-hoc analyses in parallel.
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


def log(gpu: int, msg: str) -> None:
    with PRINT_LOCK:
        print(f"[{time.strftime('%F %T')}][GPU{gpu}] {msg}", flush=True)


def run_step(gpu: int, cmd: list[str], code_dir: Path) -> None:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONPATH"] = str(code_dir) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    log(gpu, "START: " + " ".join(cmd))
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(code_dir), env=env)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        log(gpu, f"WARN/FAIL (rc={proc.returncode}, {dt:.1f}s): {' '.join(cmd)}")
        raise RuntimeError(f"GPU{gpu} step failed rc={proc.returncode}: {' '.join(cmd)}")
    log(gpu, f"DONE ({dt:.1f}s): {cmd[-1] if cmd else ''}")


def analyze_mode(
    gpu: int,
    code_dir: Path,
    run_dir: Path,
    mode: str,
    out_name: str,
    data_root: str | None = None,
    batch: int = 6,
    baseline: str | None = None,
    extra: list[str] | None = None,
) -> None:
    ckpt = run_dir / "best.pt"
    done_flag = run_dir / "test_metrics.json"
    if not ckpt.exists() or not done_flag.exists():
        log(gpu, f"SKIP (not completed yet): {run_dir.name} {mode}")
        return
    out_f = run_dir / "analysis" / out_name
    if out_f.exists():
        log(gpu, f"SKIP (exists): {run_dir.name}/analysis/{out_name}")
        return
    out_f.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "reglob.analyze",
        mode,
        "--ckpt",
        str(ckpt),
        "--out",
        str(out_f),
        "--batch",
        str(batch),
    ]
    if baseline:
        cmd += ["--baseline", baseline]
    if data_root:
        cmd += ["--data-root", data_root]
    if extra:
        cmd += extra
    run_step(gpu, cmd, code_dir)


def run_battery(gpu: int, code_dir: Path, run_dir: Path, batch: int, flags: list[str]) -> None:
    ckpt = run_dir / "best.pt"
    done_flag = run_dir / "test_metrics.json"
    if not ckpt.exists() or not done_flag.exists():
        log(gpu, f"SKIP battery (not completed yet): {run_dir.name}")
        return
    cmd = [
        sys.executable,
        "tools/alter_analysis_battery.py",
        str(run_dir),
        "--gpu",
        str(gpu),
        "--batch",
        str(batch),
    ] + flags
    # Note: alter_analysis_battery sets CUDA_VISIBLE_DEVICES=args.gpu internally, so pass host env here.
    env = os.environ.copy()
    env["PYTHONPATH"] = str(code_dir) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    log(gpu, "BATTERY START: " + " ".join(cmd))
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(code_dir), env=env)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        log(gpu, f"BATTERY FAIL (rc={proc.returncode}, {dt:.1f}s): {run_dir.name}")
        raise RuntimeError(f"Battery failed on {run_dir.name} rc={proc.returncode}")
    log(gpu, f"BATTERY DONE ({dt:.1f}s): {run_dir.name}")


def node_b_gpu0(code_dir: Path, runs: Path, ds: Path) -> None:
    s2 = runs / "alter_s2looking_8b_s17"
    analyze_mode(0, code_dir, s2, "efficiency", "efficiency.json", batch=6)
    analyze_mode(
        0,
        code_dir,
        s2,
        "slide",
        "slide_s128.json",
        data_root=str(ds / "S2Looking"),
        batch=6,
        extra=["--stride", "128"],
    )
    bit = runs / "bl_levir_bit_s17"
    if (bit / "best.pt").exists():
        run_battery(0, code_dir, bit, batch=8, flags=["--with-robustness", "--with-cross"])


def node_b_gpu1(code_dir: Path, runs: Path, ds: Path) -> None:
    run_battery(1, code_dir, runs / "alter_cdd_8b_s17", batch=6, flags=["--with-mechanism"])
    run_battery(1, code_dir, runs / "alter_second_8b_s17", batch=6, flags=[])
    run_battery(1, code_dir, runs / "alter_whu_2b_s17", batch=8, flags=["--with-cross", "--with-mechanism"])
    run_battery(1, code_dir, runs / "alter_sysu_2b_twoscale_s17", batch=8, flags=["--with-cross", "--with-mechanism"])

    s2 = runs / "alter_s2looking_8b_s17"
    s2_root = str(ds / "S2Looking")
    idx_csv = ",".join(str(i * 12) for i in range(50))
    analyze_mode(1, code_dir, s2, "rich", "rich.json", data_root=s2_root, batch=6)
    for spx in (0, 16):
        analyze_mode(
            1,
            code_dir,
            s2,
            "correspondence",
            f"corr_shift{spx}.json",
            data_root=s2_root,
            batch=6,
            extra=["--indices", idx_csv, "--layers", "0,6,12,17,24,30,35", "--shift-px", str(spx)],
        )
    analyze_mode(
        1,
        code_dir,
        s2,
        "hypotheses",
        "hypotheses_all.json",
        data_root=s2_root,
        batch=6,
        extra=["--indices", "all"],
    )


def node_a_gpu0(code_dir: Path, runs: Path, ds: Path) -> None:
    lv17 = runs / "alter_levir_8b_s17"
    lv_root = str(ds / "LEVIR-CD")
    idx_csv = ",".join(str(i * 12) for i in range(50))
    analyze_mode(0, code_dir, lv17, "efficiency", "efficiency.json", batch=6)
    analyze_mode(0, code_dir, lv17, "slide", "slide_s128.json", data_root=lv_root, batch=6, extra=["--stride", "128"])
    analyze_mode(0, code_dir, lv17, "rich", "rich.json", data_root=lv_root, batch=6)
    analyze_mode(0, code_dir, lv17, "symmetry", "symmetry.json", data_root=lv_root, batch=6)
    analyze_mode(0, code_dir, lv17, "crossdata", "cross_WHU-CD.json", data_root=str(ds / "WHU-CD"), batch=6)
    for spx in (0, 16):
        analyze_mode(
            0,
            code_dir,
            lv17,
            "correspondence",
            f"corr_shift{spx}.json",
            data_root=lv_root,
            batch=6,
            extra=["--indices", idx_csv, "--layers", "0,6,12,17,24,30,35", "--shift-px", str(spx)],
        )
    analyze_mode(0, code_dir, lv17, "hypotheses", "hypotheses_all.json", data_root=lv_root, batch=6, extra=["--indices", "all"])

    lv29 = runs / "alter_levir_8b_s29"
    analyze_mode(0, code_dir, lv29, "slide", "slide_s128.json", data_root=lv_root, batch=6, extra=["--stride", "128"])
    analyze_mode(0, code_dir, lv29, "rich", "rich.json", data_root=lv_root, batch=6)

    bit = runs / "bl_levir_bit_s17"
    if (bit / "best.pt").exists():
        run_battery(0, code_dir, bit, batch=8, flags=["--with-robustness", "--with-cross"])


def node_a_gpu1(code_dir: Path, runs: Path, ds: Path) -> None:
    run_battery(1, code_dir, runs / "alter_sysu_8b_s17", batch=6, flags=["--with-cross", "--with-mechanism"])
    run_battery(1, code_dir, runs / "alter_whu_8b_s17", batch=6, flags=["--with-cross", "--with-mechanism"])
    analyze_mode(1, code_dir, runs / "alter_sysu_8b_s29", "rich", "rich.json", data_root=str(ds / "SYSU-CD"), batch=6)


def node_b_final_gpu0(code_dir: Path, runs: Path, ds: Path) -> None:
    lv23 = runs / "alter_levir_8b_s23"
    lv_root = str(ds / "LEVIR-CD")
    analyze_mode(0, code_dir, lv23, "efficiency", "efficiency.json", batch=6)
    analyze_mode(0, code_dir, lv23, "slide", "slide_s128.json", data_root=lv_root, batch=6, extra=["--stride", "128"])
    analyze_mode(0, code_dir, lv23, "rich", "rich.json", data_root=lv_root, batch=6)
    analyze_mode(0, code_dir, lv23, "symmetry", "symmetry.json", data_root=lv_root, batch=6)

    s2 = runs / "alter_s2looking_8b_s17"
    analyze_mode(0, code_dir, s2, "symmetry", "symmetry.json", data_root=str(ds / "S2Looking"), batch=6)

    cdd8 = runs / "alter_cdd_8b_s17"
    analyze_mode(0, code_dir, cdd8, "robustness", "robustness.json", data_root=str(ds / "CDD"), batch=6)


def node_b_final_gpu1(code_dir: Path, runs: Path, ds: Path) -> None:
    sy_root = str(ds / "SYSU-CD")
    sy23 = runs / "alter_sysu_8b_s23"
    analyze_mode(1, code_dir, sy23, "rich", "rich.json", data_root=sy_root, batch=6)
    analyze_mode(1, code_dir, sy23, "symmetry", "symmetry.json", data_root=sy_root, batch=6)

    abl8 = runs / "alter_abl_sysu_8b_s17"
    analyze_mode(1, code_dir, abl8, "efficiency", "efficiency.json", batch=6)
    analyze_mode(1, code_dir, abl8, "rich", "rich.json", data_root=sy_root, batch=6)
    analyze_mode(1, code_dir, abl8, "symmetry", "symmetry.json", data_root=sy_root, batch=6)
    analyze_mode(1, code_dir, abl8, "crossdata", "cross_CDD.json", data_root=str(ds / "CDD"), batch=6)

    run_battery(
        1,
        code_dir,
        runs / "alter_nor_whu_2b_s17",
        batch=8,
        flags=["--with-cross", "--with-robustness", "--with-mechanism"],
    )
    analyze_mode(1, code_dir, runs / "alter_whu_2b_s17", "robustness", "robustness.json", data_root=str(ds / "WHU-CD"), batch=8)


def node_a_final_gpu0(code_dir: Path, runs: Path, ds: Path) -> None:
    lv17 = runs / "alter_levir_8b_s17"
    analyze_mode(0, code_dir, lv17, "crossdata", "cross_S2Looking.json", data_root=str(ds / "S2Looking"), batch=6)
    analyze_mode(0, code_dir, lv17, "robustness", "robustness.json", data_root=str(ds / "LEVIR-CD"), batch=6)

    whu8 = runs / "alter_whu_8b_s17"
    analyze_mode(0, code_dir, whu8, "robustness", "robustness.json", data_root=str(ds / "WHU-CD"), batch=6)

    sy8 = runs / "alter_sysu_8b_s17"
    analyze_mode(0, code_dir, sy8, "robustness", "robustness.json", data_root=str(ds / "SYSU-CD"), batch=6)


def node_a_final_gpu1(code_dir: Path, runs: Path, ds: Path) -> None:
    sy_root = str(ds / "SYSU-CD")
    abl4 = runs / "alter_abl_sysu_4b_s17"
    analyze_mode(1, code_dir, abl4, "efficiency", "efficiency.json", batch=6)
    analyze_mode(1, code_dir, abl4, "rich", "rich.json", data_root=sy_root, batch=6)
    analyze_mode(1, code_dir, abl4, "symmetry", "symmetry.json", data_root=sy_root, batch=6)

    for rname in (
        "alter_abl_sysu_stockmllm_s17",
        "alter_abl_sysu_seqpos_s17",
        "alter_abl_sysu_causal_s17",
        "alter_abl_sysu_sufprompt_s17",
    ):
        analyze_mode(1, code_dir, runs / rname, "symmetry", "symmetry.json", data_root=sy_root, batch=8)
        analyze_mode(1, code_dir, runs / rname, "rich", "rich.json", data_root=sy_root, batch=8)

    run_battery(1, code_dir, runs / "alter_nor_cdd_2b_s17", batch=8, flags=["--with-robustness", "--with-mechanism"])
    analyze_mode(1, code_dir, runs / "alter_nor_second_2b_s17", "efficiency", "efficiency.json", batch=8)


def node_a_2b_single(gpu: int, code_dir: Path, runs: Path, ds: Path) -> None:
    sy_root = str(ds / "SYSU-CD")
    lv_root = str(ds / "LEVIR-CD")
    for rname in (
        "alter_abl_sysu_stockmllm_s17",
        "alter_abl_sysu_seqpos_s17",
        "alter_abl_sysu_causal_s17",
        "alter_abl_sysu_sufprompt_s17",
    ):
        analyze_mode(gpu, code_dir, runs / rname, "symmetry", "symmetry.json", data_root=sy_root, batch=6)
        analyze_mode(gpu, code_dir, runs / rname, "rich", "rich.json", data_root=sy_root, batch=6)

    run_battery(gpu, code_dir, runs / "alter_nor_cdd_2b_s17", batch=6, flags=["--with-robustness", "--with-mechanism"])
    analyze_mode(gpu, code_dir, runs / "alter_nor_second_2b_s17", "efficiency", "efficiency.json", batch=6)

    idx_csv = ",".join(str(i * 12) for i in range(50))
    for mname, is_llm in (
        ("alter_mis_levir_nor_s17", False),
        ("alter_mis_levir_nocorr_s17", True),
        ("alter_mis_levir_s17", True),
    ):
        analyze_mode(gpu, code_dir, runs / mname, "robustness", "robustness.json", data_root=lv_root, batch=6)
        if is_llm:
            for spx in (0, 16):
                analyze_mode(
                    gpu,
                    code_dir,
                    runs / mname,
                    "correspondence",
                    f"corr_shift{spx}.json",
                    data_root=lv_root,
                    batch=6,
                    extra=["--indices", idx_csv, "--layers", "0,4,9,14,18,23,27", "--shift-px", str(spx)],
                )


    for bname, btype, bds, do_slide, do_rob in (
        ("bl_levir_fcsiamdiff_s17", "fc_siam_diff", lv_root, True, False),
        ("bl_levir_changevit_s17", "changevit_s", lv_root, True, True),
        ("bl_levir_snunet_s17", "snunet", lv_root, True, False),
        ("bl_whu_snunet_s17", "snunet", str(ds / "WHU-CD"), False, False),
        ("bl_whu_fcsiamdiff_s17", "fc_siam_diff", str(ds / "WHU-CD"), False, False),
        ("bl_whu_bit_s17", "bit", str(ds / "WHU-CD"), False, False),
        ("bl_sysu_snunet_s17", "snunet", sy_root, False, False),
    ):
        analyze_mode(gpu, code_dir, runs / bname, "efficiency", "efficiency.json", batch=8, baseline=btype)
        analyze_mode(gpu, code_dir, runs / bname, "rich", "rich.json", data_root=bds, batch=8, baseline=btype)
        analyze_mode(gpu, code_dir, runs / bname, "symmetry", "symmetry.json", data_root=bds, batch=8, baseline=btype)
        if do_slide:
            analyze_mode(
                gpu,
                code_dir,
                runs / bname,
                "slide",
                "slide_s128.json",
                data_root=bds,
                batch=8,
                baseline=btype,
                extra=["--stride", "128"],
            )
        if do_rob:
            analyze_mode(gpu, code_dir, runs / bname, "robustness", "robustness.json", data_root=bds, batch=8, baseline=btype)
    analyze_mode(gpu, code_dir, runs / "alter_second_2b_s17", "efficiency", "efficiency.json", batch=6)
    run_step(gpu, [sys.executable, "tools/extract_qualitative_pack.py", "--max-vram-tier", "2b"], code_dir)


def node_b_2b_single(gpu: int, code_dir: Path, runs: Path, ds: Path) -> None:
    s2_root = str(ds / "S2Looking")
    lv_root = str(ds / "LEVIR-CD")
    cdd_root = str(ds / "CDD")
    sy_root = str(ds / "SYSU-CD")
    whu_root = str(ds / "WHU-CD")

    s2_2b = runs / "alter_s2looking_2b_s17"
    analyze_mode(gpu, code_dir, s2_2b, "efficiency", "efficiency.json", batch=6)
    analyze_mode(gpu, code_dir, s2_2b, "slide", "slide_s128.json", data_root=s2_root, batch=6, extra=["--stride", "128"])
    analyze_mode(gpu, code_dir, s2_2b, "rich", "rich.json", data_root=s2_root, batch=6)
    analyze_mode(gpu, code_dir, s2_2b, "symmetry", "symmetry.json", data_root=s2_root, batch=6)

    cdd_2b = runs / "alter_cdd_2b_s17"
    analyze_mode(gpu, code_dir, cdd_2b, "efficiency", "efficiency.json", batch=6)
    analyze_mode(gpu, code_dir, cdd_2b, "rich", "rich.json", data_root=cdd_root, batch=6)
    analyze_mode(gpu, code_dir, cdd_2b, "symmetry", "symmetry.json", data_root=cdd_root, batch=6)
    analyze_mode(gpu, code_dir, cdd_2b, "hypotheses", "hypotheses_all.json", data_root=cdd_root, batch=6, extra=["--indices", "all"])

    for bname, btype, bds, do_slide in (
        ("bl_levir_changeformer_s17", "changeformer", lv_root, True),
        ("bl_sysu_fcsiamdiff_s17", "fc_siam_diff", sy_root, False),
        ("bl_sysu_changevit_s17", "changevit_s", sy_root, False),
        ("bl_sysu_bit_s17", "bit", sy_root, False),
        ("bl_sysu_changeformer_s17", "changeformer", sy_root, False),
        ("bl_whu_changeformer_s17", "changeformer", whu_root, False),
        ("bl_whu_changevit_s17", "changevit_s", whu_root, False),
    ):
        analyze_mode(gpu, code_dir, runs / bname, "efficiency", "efficiency.json", batch=8, baseline=btype)
        analyze_mode(gpu, code_dir, runs / bname, "rich", "rich.json", data_root=bds, batch=8, baseline=btype)
        analyze_mode(gpu, code_dir, runs / bname, "symmetry", "symmetry.json", data_root=bds, batch=8, baseline=btype)
        if do_slide:
            analyze_mode(
                gpu,
                code_dir,
                runs / bname,
                "slide",
                "slide_s128.json",
                data_root=bds,
                batch=8,
                baseline=btype,
                extra=["--stride", "128"],
            )
    run_step(gpu, [sys.executable, "tools/extract_qualitative_pack.py", "--max-vram-tier", "2b"], code_dir)


def node_a_4b_single(gpu: int, code_dir: Path, runs: Path, ds: Path) -> None:
    sy_root = str(ds / "SYSU-CD")
    abl4 = runs / "alter_abl_sysu_4b_s17"
    analyze_mode(gpu, code_dir, abl4, "efficiency", "efficiency.json", batch=4)
    analyze_mode(gpu, code_dir, abl4, "rich", "rich.json", data_root=sy_root, batch=4)
    analyze_mode(gpu, code_dir, abl4, "symmetry", "symmetry.json", data_root=sy_root, batch=4)


def _gpu_free_mib(phys_idx: int) -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
        for ln in out.splitlines():
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) == 2 and int(parts[0]) == phys_idx:
                return int(parts[1])
    except Exception:
        pass
    return 0


def node_a_8b_single(gpu: int, code_dir: Path, runs: Path, ds: Path) -> None:
    # 1. Idempotently sweep any 2B/B9 runs that finished after ana_node_a_2b_1gpu:
    node_a_2b_single(gpu, code_dir, runs, ds)
    # 2. Export full 8B+2B+B9 qualitative & mechanistic PNG pack FIRST ahead of shutdown:
    run_step(gpu, [sys.executable, "tools/extract_qualitative_pack.py", "--max-vram-tier", "all"], code_dir)
    # 3. Clean unshared 4B efficiency probe:
    analyze_mode(gpu, code_dir, runs / "alter_abl_sysu_4b_s17", "efficiency", "efficiency_unshared.json", batch=6)

    lv17 = runs / "alter_levir_8b_s17"
    whu8 = runs / "alter_whu_8b_s17"
    sy8 = runs / "alter_sysu_8b_s17"
    other_gpu = 1 - gpu
    if _gpu_free_mib(other_gpu) >= 18000:
        log(gpu, f"Sibling GPU {other_gpu} has >=18000 MiB free; running 8B robustness dual-GPU parallel!")
        errs: list[str] = []

        def stream_a() -> None:
            try:
                analyze_mode(gpu, code_dir, whu8, "robustness", "robustness.json", data_root=str(ds / "WHU-CD"), batch=6)
                analyze_mode(gpu, code_dir, lv17, "crossdata", "cross_S2Looking.json", data_root=str(ds / "S2Looking"), batch=6)
                analyze_mode(gpu, code_dir, lv17, "robustness", "robustness.json", data_root=str(ds / "LEVIR-CD"), batch=6)
            except Exception as exc:
                errs.append(f"GPU{gpu}: {exc!r}")

        def stream_b() -> None:
            try:
                analyze_mode(other_gpu, code_dir, sy8, "robustness", "robustness.json", data_root=str(ds / "SYSU-CD"), batch=6)
            except Exception as exc:
                errs.append(f"GPU{other_gpu}: {exc!r}")

        ta = threading.Thread(target=stream_a, daemon=False)
        tb = threading.Thread(target=stream_b, daemon=False)
        ta.start()
        tb.start()
        ta.join()
        tb.join()
        if errs:
            raise RuntimeError("; ".join(errs))
    else:
        analyze_mode(gpu, code_dir, whu8, "robustness", "robustness.json", data_root=str(ds / "WHU-CD"), batch=4)
        analyze_mode(gpu, code_dir, lv17, "crossdata", "cross_S2Looking.json", data_root=str(ds / "S2Looking"), batch=4)
        analyze_mode(gpu, code_dir, lv17, "robustness", "robustness.json", data_root=str(ds / "LEVIR-CD"), batch=4)
        analyze_mode(gpu, code_dir, sy8, "robustness", "robustness.json", data_root=str(ds / "SYSU-CD"), batch=4)


def node_b_8b_single(gpu: int, code_dir: Path, runs: Path, ds: Path) -> None:
    # 1. Export full 8B+2B+B9 qualitative & mechanistic PNG pack FIRST ahead of shutdown:
    run_step(gpu, [sys.executable, "tools/extract_qualitative_pack.py", "--max-vram-tier", "all"], code_dir)

    # 2. Sweep B9 baselines + cdd_2b in reverse order to complement concurrent node_b_2b_single on sibling GPU:
    lv_root = str(ds / "LEVIR-CD")
    cdd_root = str(ds / "CDD")
    sy_root = str(ds / "SYSU-CD")
    whu_root = str(ds / "WHU-CD")
    s2_root = str(ds / "S2Looking")
    for bname, btype, bds, do_slide in reversed((
        ("bl_levir_changeformer_s17", "changeformer", lv_root, True),
        ("bl_sysu_fcsiamdiff_s17", "fc_siam_diff", sy_root, False),
        ("bl_sysu_changevit_s17", "changevit_s", sy_root, False),
        ("bl_sysu_bit_s17", "bit", sy_root, False),
        ("bl_sysu_changeformer_s17", "changeformer", sy_root, False),
        ("bl_whu_changeformer_s17", "changeformer", whu_root, False),
        ("bl_whu_changevit_s17", "changevit_s", whu_root, False),
    )):
        analyze_mode(gpu, code_dir, runs / bname, "efficiency", "efficiency.json", batch=8, baseline=btype)
        analyze_mode(gpu, code_dir, runs / bname, "rich", "rich.json", data_root=bds, batch=8, baseline=btype)
        analyze_mode(gpu, code_dir, runs / bname, "symmetry", "symmetry.json", data_root=bds, batch=8, baseline=btype)
        if do_slide:
            analyze_mode(
                gpu,
                code_dir,
                runs / bname,
                "slide",
                "slide_s128.json",
                data_root=bds,
                batch=8,
                baseline=btype,
                extra=["--stride", "128"],
            )
    cdd_2b = runs / "alter_cdd_2b_s17"
    analyze_mode(gpu, code_dir, cdd_2b, "hypotheses", "hypotheses_all.json", data_root=cdd_root, batch=8, extra=["--indices", "all"])
    analyze_mode(gpu, code_dir, cdd_2b, "symmetry", "symmetry.json", data_root=cdd_root, batch=8)
    analyze_mode(gpu, code_dir, cdd_2b, "rich", "rich.json", data_root=cdd_root, batch=8)
    analyze_mode(gpu, code_dir, cdd_2b, "efficiency", "efficiency.json", batch=8)
    s2_2b = runs / "alter_s2looking_2b_s17"
    analyze_mode(gpu, code_dir, s2_2b, "symmetry", "symmetry.json", data_root=s2_root, batch=8)
    analyze_mode(gpu, code_dir, s2_2b, "rich", "rich.json", data_root=s2_root, batch=8)
    analyze_mode(gpu, code_dir, s2_2b, "efficiency", "efficiency.json", batch=8)
    # 3. Re-run 2b/all qualitative pack idempotently in case any run finished mid-sweep:
    run_step(gpu, [sys.executable, "tools/extract_qualitative_pack.py", "--max-vram-tier", "all"], code_dir)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--target",
        choices=["node_b", "node_a", "node_b_final", "node_a_final", "node_a_2b", "node_b_2b", "node_a_4b", "node_a_8b_single", "node_b_8b_single"],
        required=True,
    )
    ap.add_argument("--runs-dir", default=os.path.join(os.environ.get("ALTER_ROOT", "."), "runs"))
    ap.add_argument("--data-base", default=os.path.join(os.environ.get("ALTER_ROOT", "."), "data", "processed"))
    args = ap.parse_args()

    code_dir = Path(__file__).resolve().parents[1]
    runs = Path(args.runs_dir)
    ds = Path(args.data_base)

    single_dispatch = {
        "node_a_2b": node_a_2b_single,
        "node_b_2b": node_b_2b_single,
        "node_a_4b": node_a_4b_single,
        "node_a_8b_single": node_a_8b_single,
        "node_b_8b_single": node_b_8b_single,
    }
    if args.target in single_dispatch:
        phys_gpu = int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0")
        single_dispatch[args.target](phys_gpu, code_dir, runs, ds)
        print(f"SINGLE-GPU ANALYSIS SUCCEEDED FOR {args.target} ON GPU {phys_gpu}", flush=True)
        return 0

    dispatch = {
        "node_b": (node_b_gpu0, node_b_gpu1),
        "node_a": (node_a_gpu0, node_a_gpu1),
        "node_b_final": (node_b_final_gpu0, node_b_final_gpu1),
        "node_a_final": (node_a_final_gpu0, node_a_final_gpu1),
    }
    fn0, fn1 = dispatch[args.target]
    errs: list[str] = []

    def wrap(gpu: int, fn) -> None:
        try:
            fn(code_dir, runs, ds)
        except Exception as exc:
            log(gpu, f"STREAM ERROR: {exc!r}")
            errs.append(f"GPU{gpu}: {exc!r}")

    t0 = threading.Thread(target=wrap, args=(0, fn0), daemon=False)
    t1 = threading.Thread(target=wrap, args=(1, fn1), daemon=False)
    t0.start()
    t1.start()
    t0.join()
    t1.join()

    if errs:
        print("COMPLETED WITH ERRORS:", "; ".join(errs), flush=True)
        return 1
    print(f"ALL DUAL-GPU ANALYSES SUCCEEDED FOR {args.target}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
