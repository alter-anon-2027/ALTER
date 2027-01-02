"""Machine-verified single-source-of-truth aggregator for all 108 ALTER & baseline runs.

Reads raw test_metrics.json and analysis/*.json from work/runs_v2/<node>/ and outputs:
  - research/ALTER_MASTER_STATS.json
  - research/ALTER_MASTER_STATS.md
Every number reported in CLAIMS_FROM_RESULTS.md and the manuscripts is cross-checked against this file.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(os.environ.get("ALTER_ROOT", Path(__file__).resolve().parents[1])).resolve()
ROOT = Path(os.environ.get("ALTER_RUNS_DIR", REPO / "runs"))


def find_run(name: str) -> Path | None:
    if not ROOT.exists():
        return None
    for sub in sorted(p for p in ROOT.iterdir() if p.is_dir()):
        p = sub / name
        if (p / "test_metrics.json").exists():
            return p
    return None


def load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def summarize_seeds(run_names: list[str], is_scd: bool = False) -> dict[str, Any]:
    dirs = [find_run(rn) for rn in run_names]
    if any(d is None for d in dirs):
        missing = [rn for rn, d in zip(run_names, dirs) if d is None]
        raise FileNotFoundError(f"Missing runs: {missing}")
    tms = [load_json(d / "test_metrics.json") for d in dirs]  # type: ignore[arg-type]
    out: dict[str, Any] = {"runs": run_names, "n": len(run_names), "per_seed": {}}
    if not is_scd:
        metrics = ["precision", "recall", "f1", "iou", "oa", "kappa"]
        for rn, d, tm in zip(run_names, dirs, tms):
            assert d is not None
            sl_p = d / "analysis" / "slide_s128.json"
            rc_p = d / "analysis" / "rich.json"
            sy_p = d / "analysis" / "symmetry.json"
            row: dict[str, Any] = {m: tm[m] * 100.0 for m in metrics}
            if sl_p.exists():
                slm = load_json(sl_p)["metrics"]
                row["slide_f1"] = slm["f1"] * 100.0
                row["slide_iou"] = slm["iou"] * 100.0
                row["slide_p"] = slm["precision"] * 100.0
                row["slide_r"] = slm["recall"] * 100.0
            if rc_p.exists():
                rcm = load_json(rc_p)["metrics"]
                row["bf1_2px"] = rcm["bf1_2px"] * 100.0
                row["ece_15bin"] = rcm["ece_15bin"]
                row["brier"] = rcm["brier"]
            if sy_p.exists():
                sym = load_json(sy_p)
                row["swap_ppm"] = sym["bf16_disagree_ppm"]
                row["fp32_max_diff"] = sym.get("fp32_max_abs_logit_diff")
            out["per_seed"][rn] = row

        all_keys = sorted({k for r in out["per_seed"].values() for k in r if r[k] is not None})
        stats = {}
        for k in all_keys:
            vals = [out["per_seed"][rn][k] for rn in run_names if out["per_seed"][rn].get(k) is not None]
            arr = np.array(vals, dtype=np.float64)
            stats[k] = {
                "mean": float(arr.mean()),
                "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                "pop_std": float(arr.std(ddof=0)),
                "n": len(vals),
            }
        out["stats"] = stats
    else:
        for rn, d, tm in zip(run_names, dirs, tms):
            assert d is not None
            if "scd" in tm:
                sc, sc37, bc = tm["scd"], tm.get("scd37", {}), tm["bcd"]
                row = {
                    "sek": sc["sek"] * 100.0,
                    "f_scd": sc["f_scd"] * 100.0,
                    "miou": sc["miou"] * 100.0,
                    "oa_scd": sc["oa"] * 100.0,
                    "bcd_f1": bc["f1"] * 100.0,
                    "bcd_iou": bc["iou"] * 100.0,
                    "bcd_p": bc["precision"] * 100.0,
                    "bcd_r": bc["recall"] * 100.0,
                    "sek_37": sc37.get("sek", 0.0) * 100.0,
                    "f_scd37": sc37.get("f_scd", 0.0) * 100.0,
                    "miou_trans": sc37.get("miou_transition", 0.0) * 100.0,
                }
            elif "scd_sek" in tm:
                row = {
                    "sek": tm["scd_sek"] * 100.0,
                    "f_scd": tm["scd_fscd"] * 100.0,
                    "miou": tm["scd_miou"] * 100.0,
                    "oa_scd": tm["scd_oa"] * 100.0,
                    "bcd_f1": tm["f1"] * 100.0,
                    "bcd_iou": tm["iou"] * 100.0,
                    "bcd_p": tm["precision"] * 100.0,
                    "bcd_r": tm["recall"] * 100.0,
                    "sek_37": tm.get("scd37_sek", 0.0) * 100.0,
                    "f_scd37": tm.get("scd37_fscd", 0.0) * 100.0,
                    "miou_trans": tm.get("scd37_miou_transition", 0.0) * 100.0,
                }
            else:
                row = {
                    k: float(v) * 100.0
                    for k, v in tm.items()
                    if isinstance(v, (int, float)) and "seconds" not in k and "iter" not in k
                }
            rc_p = d / "analysis" / "rich.json"
            if rc_p.exists():
                rcm = load_json(rc_p)["metrics"]
                row["bf1_2px"] = rcm["bf1_2px"] * 100.0
                row["ece_15bin"] = rcm["ece_15bin"]
            out["per_seed"][rn] = row
        all_keys = sorted({k for r in out["per_seed"].values() for k in r if r[k] is not None})
        stats = {}
        for k in all_keys:
            vals = [out["per_seed"][rn][k] for rn in run_names if out["per_seed"][rn].get(k) is not None]
            arr = np.array(vals, dtype=np.float64)
            stats[k] = {
                "mean": float(arr.mean()),
                "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                "pop_std": float(arr.std(ddof=0)),
                "n": len(vals),
            }
        out["stats"] = stats
    return out


def main() -> int:
    master: dict[str, Any] = {
        "bcd_benchmarks": {},
        "second_scd": {},
        "ablations": {},
        "prompt_second": {},
        "joint_unified": {},
        "label_efficiency": {},
        "robustness": {},
        "efficiency": {},
        "hypotheses": {},
        "correspondence": {},
    }

    # 1. 5 BCD Benchmarks
    bcd_specs = {
        "LEVIR-CD": {
            "alter_8b": ["alter_levir_8b_s17", "alter_levir_8b_s23", "alter_levir_8b_s29"],
            "alter_2b": ["alter_levir_2b_s17", "alter_levir_2b_s23", "alter_levir_2b_s29"],
            "alter_nollm": ["alter_nor_levir_2b_s17"],
            "baselines": [
                "bl_levir_mambabcd_s17",
                "bl_levir_changevit_s17",
                "bl_levir_change3d_s17",
                "bl_levir_bit_s17",
                "bl_levir_snunet_s17",
                "bl_levir_changeformer_s17",
                "bl_levir_fcsiamdiff_s17",
            ],
        },
        "WHU-CD": {
            "alter_8b": ["alter_whu_8b_s17", "alter_whu_8b_s23", "alter_whu_8b_s29"],
            "alter_2b": ["alter_whu_2b_s17", "alter_whu_2b_s23", "alter_whu_2b_s29"],
            "alter_nollm": ["alter_nor_whu_2b_s17"],
            "baselines": [
                "bl_whu_mambabcd_s17",
                "bl_whu_changevit_s17",
                "bl_whu_change3d_s17",
                "bl_whu_bit_s17",
                "bl_whu_snunet_s17",
                "bl_whu_changeformer_s17",
                "bl_whu_fcsiamdiff_s17",
            ],
        },
        "SYSU-CD": {
            "alter_8b": ["alter_sysu_8b_s17", "alter_sysu_8b_s23", "alter_sysu_8b_s29"],
            "alter_8b_10k": ["alter_abl_sysu_8b_s17"],
            "alter_4b_10k": ["alter_abl_sysu_4b_s17"],
            "alter_2b_10k": ["alter_abl_sysu_ref_s17", "alter_abl_sysu_ref_s23", "alter_abl_sysu_ref_s29"],
            "alter_2b_30k_twoscale": ["alter_sysu_2b_twoscale_s17"],
            "alter_2b_30k": ["alter_sysu_2b_s17", "alter_sysu_2b_s23", "alter_sysu_2b_s29"],
            "alter_nollm_30k": ["alter_nor_sysu_2b_s17"],
            "alter_nollm_10k": ["alter_abl_sysu_nor_s17"],
            "baselines": [
                "bl_sysu_mambabcd_s17",
                "bl_sysu_change3d_s17",
                "bl_sysu_changevit_s17",
                "bl_sysu_snunet_s17",
                "bl_sysu_bit_s17",
                "bl_sysu_changeformer_s17",
                "bl_sysu_fcsiamdiff_s17",
            ],
        },
        "CDD": {
            "alter_8b": ["alter_cdd_8b_s17", "alter_cdd_8b_s23", "alter_cdd_8b_s29"],
            "alter_2b": ["alter_cdd_2b_s17"],
            "alter_nollm": ["alter_nor_cdd_2b_s17"],
            "baselines": [
                "bl_cdd_mambabcd_s17",
                "bl_cdd_changevit_s17",
                "bl_cdd_change3d_s17",
                "bl_cdd_bit_s17",
            ],
        },
        "S2Looking": {
            "alter_8b": ["alter_s2looking_8b_s17", "alter_s2looking_8b_s23", "alter_s2looking_8b_s29"],
            "alter_2b": ["alter_s2looking_2b_s17"],
            "alter_nollm": ["alter_nor_s2looking_2b_s17"],
            "baselines": [
                "bl_s2looking_mambabcd_s17",
                "bl_s2looking_change3d_s17",
                "bl_s2looking_bit_s17",
                "bl_s2looking_changevit_s17",
            ],
        },
    }

    for ds, groups in bcd_specs.items():
        ds_entry: dict[str, Any] = {}
        for gk, rlist in groups.items():
            if gk == "baselines":
                ds_entry["baselines"] = {rn: summarize_seeds([rn]) for rn in rlist if find_run(rn)}
            else:
                avail = [rn for rn in rlist if find_run(rn)]
                if avail:
                    ds_entry[gk] = summarize_seeds(avail)
        master["bcd_benchmarks"][ds] = ds_entry

    # 2. SECOND SCD
    scd_groups = {
        "alter_8b": ["alter_second_8b_s17", "alter_second_8b_s23", "alter_second_8b_s29"],
        "alter_2b": ["alter_second_2b_s17"],
        "alter_nollm": ["alter_nor_second_2b_s17"],
        "mambascd": ["bl_second_mambascd_s17"],
        "change3d_scd": ["bl_second_change3d_s17"],
    }
    for gk, rlist in scd_groups.items():
        avail = [rn for rn in rlist if find_run(rn)]
        if avail:
            master["second_scd"][gk] = summarize_seeds(avail, is_scd=True)

    # 3. Component & Sensitivity Ablations (SYSU-CD 10k + S2Looking 20k)
    sysu_abls = [
        "alter_abl_sysu_8b_s17",
        "alter_abl_sysu_4b_s17",
        "alter_abl_sysu_ref_s17",
        "alter_abl_sysu_ref_s23",
        "alter_abl_sysu_tf_s17",
        "alter_abl_sysu_nor_s17",
        "alter_abl_sysu_stockmllm_s17",
        "alter_abl_sysu_seqpos_s17",
        "alter_abl_sysu_causal_s17",
        "alter_abl_sysu_sufprompt_s17",
        "alter_abl_sysu_nocorr_s17",
        "alter_abl_sysu_unwincorr_s17",
        "alter_abl_sysu_convhead_s17",
        "alter_abl_sysu_randq_s17",
        "alter_abl_sysu_changeonly_s17",
        "alter_abl_sysu_noroute_s17",
        "alter_abl_sysu_llmonly_s17",
        "alter_abl_sysu_nodetail_s17",
        "alter_abl_sysu_notokres_s17",
        "alter_abl_sysu_rank0_s17",
        "alter_abl_sysu_rank8_s17",
        "alter_abl_sysu_rank32_s17",
    ]
    s2l_abls = [
        "alter_abl_s2l_ref_s17",
        "alter_abl_s2l_nocorr_s17",
        "alter_abl_s2l_stockmllm_s17",
        "alter_abl_s2l_convhead_s17",
        "alter_abl_s2l_llmonly_s17",
    ]
    master["ablations"]["SYSU-CD"] = {rn: summarize_seeds([rn]) for rn in sysu_abls if find_run(rn)}
    master["ablations"]["S2Looking"] = {rn: summarize_seeds([rn]) for rn in s2l_abls if find_run(rn)}

    # 4. SECOND 7-Prompt + Swapped-Date Time-Reversal CD
    for rn in (
        "alter_prompt_second_8b_s17",
        "alter_prompt_second_2b_s17",
        "alter_prompt_second_suf_2b_s17",
        "alter_prompt_second_nor_2b_s17",
    ):
        d = find_run(rn)
        if d:
            master["prompt_second"][rn] = load_json(d / "test_metrics.json")

    # 5. Unified 4-Benchmark Natural-Language Joint Training + Zero-Shot CLCD / CDD
    for rn in ("alter_joint_2b_s17", "alter_joint_nor_2b_s17"):
        d = find_run(rn)
        if d:
            master["joint_unified"][rn] = load_json(d / "test_metrics.json")

    # 6. Label Efficiency (LEVIR-CD 5%, 10%, 25%, 50%, 100%)
    for frac in ("05", "10", "25", "50", "100"):
        a = find_run(f"alter_lfrac_levir_{frac}_s17")
        b = find_run(f"alter_lfrac_levir_{frac}_nor_s17")
        if a and b:
            master["label_efficiency"][frac] = {
                "alter_2b": summarize_seeds([a.name]),
                "no_llm": summarize_seeds([b.name]),
            }

    # 7. Efficiency Profiles (representative ALTER 8B/4B/2B/no-LLM + reproduced baselines)
    eff_runs = [
        "alter_levir_8b_s17",
        "alter_abl_sysu_4b_s17",
        "alter_levir_2b_s17",
        "alter_nor_levir_2b_s17",
        "alter_abl_sysu_tf_s17",
        "alter_second_8b_s17",
        "alter_second_2b_s17",
        "bl_levir_mambabcd_s17",
        "bl_levir_change3d_s17",
        "bl_levir_changevit_s17",
        "bl_levir_bit_s17",
        "bl_levir_snunet_s17",
        "bl_levir_changeformer_s17",
        "bl_levir_fcsiamdiff_s17",
        "bl_second_mambascd_s17",
        "bl_second_change3d_s17",
    ]
    for rn in eff_runs:
        d = find_run(rn)
        if d and (d / "analysis" / "efficiency.json").exists():
            master["efficiency"][rn] = load_json(d / "analysis" / "efficiency.json")

    # 8. Spatial Registration & Photometric Robustness
    for p in sorted(ROOT.glob("*/*/analysis/robustness.json")):
        rn = p.parents[1].name
        rows = load_json(p)["rows"]
        master["robustness"][rn] = {k: v["f1"] * 100.0 for k, v in rows.items()}

    # 9. DR-LHC 3-Group Hypothesis Specialization
    for p in sorted(ROOT.glob("*/*/analysis/hypotheses_all.json")):
        rn = p.parents[1].name
        hd = load_json(p)
        master["hypotheses"][rn] = {
            grp: {
                "pixels": hd[grp]["pixels"],
                "won_change": hd[grp]["won_by_change_set"] * 100.0,
                "won_static_nuis": hd[grp].get("won_by_static_nuis", 0.0) * 100.0,
                "won_active_nuis": hd[grp].get("won_by_active_nuis", 0.0) * 100.0,
                "won_nuis_total": hd[grp]["won_by_nuisance_set"] * 100.0,
                "per_hypothesis": [x * 100.0 for x in hd[grp]["per_hypothesis"]],
            }
            for grp in ("change", "pseudo_change", "stable")
        }

    # 10. Cross-Temporal Attention Correspondence (shift=0px and shift=16px)
    for p in sorted(ROOT.glob("*/*/analysis/corr_shift*.json")):
        rn = p.parents[1].name
        cd = load_json(p)
        master["correspondence"].setdefault(rn, {})[p.stem] = cd

    out_json = REPO / "research" / "ALTER_MASTER_STATS.json"
    out_json.write_text(json.dumps(master, indent=2), encoding="utf-8", newline="\n")

    # Render readable Markdown digest
    md = ["# ALTER Master Verified Statistics (108 Runs)", ""]
    md.append("## 1. Five Binary CD Benchmarks (`mean ± sample_std` in %)")
    for ds, entry in master["bcd_benchmarks"].items():
        md.append(f"\n### {ds}")
        md.append("| Group / Run | n | Tiled F1 | Tiled IoU | Slide F1 | Slide IoU | BF1@2px | ECE | Swap ppm |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for gk, val in entry.items():
            if gk == "baselines":
                for brn, bval in val.items():
                    st = bval["stats"]
                    sf1 = f"{st['slide_f1']['mean']:.2f}" if "slide_f1" in st else "-"
                    siou = f"{st['slide_iou']['mean']:.2f}" if "slide_iou" in st else "-"
                    bf = f"{st['bf1_2px']['mean']:.2f}" if "bf1_2px" in st else "-"
                    ec = f"{st['ece_15bin']['mean']:.5f}" if "ece_15bin" in st else "-"
                    sw = f"{st['swap_ppm']['mean']:.2f}" if "swap_ppm" in st else "-"
                    md.append(
                        f"| `{brn}` | 1 | {st['f1']['mean']:.2f} | {st['iou']['mean']:.2f} | {sf1} | {siou} | {bf} | {ec} | {sw} |"
                    )
            else:
                st = val["stats"]
                n = val["n"]
                f1s = f"{st['f1']['mean']:.2f} ± {st['f1']['std']:.2f}" if n > 1 else f"{st['f1']['mean']:.2f}"
                ious = f"{st['iou']['mean']:.2f} ± {st['iou']['std']:.2f}" if n > 1 else f"{st['iou']['mean']:.2f}"
                sf1 = (
                    (
                        f"{st['slide_f1']['mean']:.2f} ± {st['slide_f1']['std']:.2f}"
                        if st["slide_f1"]["n"] > 1
                        else f"{st['slide_f1']['mean']:.2f}"
                    )
                    if "slide_f1" in st
                    else "-"
                )
                siou = (
                    (
                        f"{st['slide_iou']['mean']:.2f} ± {st['slide_iou']['std']:.2f}"
                        if st["slide_iou"]["n"] > 1
                        else f"{st['slide_iou']['mean']:.2f}"
                    )
                    if "slide_iou" in st
                    else "-"
                )
                bf = (
                    (
                        f"{st['bf1_2px']['mean']:.2f} ± {st['bf1_2px']['std']:.2f}"
                        if st["bf1_2px"]["n"] > 1
                        else f"{st['bf1_2px']['mean']:.2f}"
                    )
                    if "bf1_2px" in st
                    else "-"
                )
                ec = f"{st['ece_15bin']['mean']:.5f}" if "ece_15bin" in st else "-"
                sw = (
                    (
                        f"{st['swap_ppm']['mean']:.2f} ± {st['swap_ppm']['std']:.2f}"
                        if st["swap_ppm"]["n"] > 1
                        else f"{st['swap_ppm']['mean']:.2f}"
                    )
                    if "swap_ppm" in st
                    else "-"
                )
                md.append(f"| **{gk}** | {n} | {f1s} | {ious} | {sf1} | {siou} | {bf} | {ec} | {sw} |")

    md.append("\n## 2. SECOND Semantic Change Detection (`mean ± sample_std` in %)")
    md.append("| Group | n | SeK | F_scd | mIoU | OA | BCD F1 | BCD IoU | SeK_37 | mIoU_trans |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for gk, val in master["second_scd"].items():
        st = val["stats"]
        n = val["n"]
        fmt = lambda k: (f"{st[k]['mean']:.2f} ± {st[k]['std']:.2f}" if n > 1 else f"{st[k]['mean']:.2f}") if k in st else "-"
        md.append(
            f"| **{gk}** | {n} | {fmt('sek')} | {fmt('f_scd')} | {fmt('miou')} | {fmt('oa_scd')} | {fmt('bcd_f1')} | {fmt('bcd_iou')} | {fmt('sek_37')} | {fmt('miou_trans')} |"
        )

    md.append("\n## 3. Single-Factor Component & Sensitivity Ablations")
    for ads in ("SYSU-CD", "S2Looking"):
        md.append(f"\n### {ads} Ablations")
        md.append("| Run | Tiled F1 | Tiled IoU | Slide F1 | BF1@2px | ECE | Swap ppm | fp32 max |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for rn, val in master["ablations"][ads].items():
            st = val["stats"]
            ps = val["per_seed"][rn]
            sf1 = f"{st['slide_f1']['mean']:.2f}" if "slide_f1" in st else "-"
            bf = f"{st['bf1_2px']['mean']:.2f}" if "bf1_2px" in st else "-"
            ec = f"{st['ece_15bin']['mean']:.5f}" if "ece_15bin" in st else "-"
            sw = f"{st['swap_ppm']['mean']:.2f}" if "swap_ppm" in st else "-"
            fp = f"{ps['fp32_max_diff']:.5f}" if ps.get("fp32_max_diff") is not None else "-"
            md.append(f"| `{rn}` | {st['f1']['mean']:.2f} | {st['iou']['mean']:.2f} | {sf1} | {bf} | {ec} | {sw} | {fp} |")

    md.append("\n## 4. SECOND 7-Prompt Open-Instruction & Causal Time-Reversal CD (F1 %)")
    md.append(
        "| Run | Seen-6 Mean | any | bldg | veg | wat_gnd | growth | demol | play (0-shot) | Swap G->D | Swap G->G | Swap D->G | Swap D->D |"
    )
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    skeys = [
        "any_change",
        "building_change",
        "vegetation_change",
        "water_ground_change",
        "building_growth",
        "building_demolition",
    ]
    for rn, tm in master["prompt_second"].items():
        ms = tm["matched_seen"]
        vals = [ms[k]["f1"] * 100.0 for k in skeys]
        hz = tm.get("holdout_zero_shot", {})
        pf1 = (hz.get("metrics", hz).get("f1", 0.0)) * 100.0
        dsc = tm.get("directional_swap_consistency", {})
        gd = dsc.get("swapped_growth_on_demolition_f1", 0.0) * 100.0
        gg = dsc.get("swapped_growth_on_growth_f1", 0.0) * 100.0
        dg = dsc.get("swapped_demolition_on_growth_f1", 0.0) * 100.0
        dd = dsc.get("swapped_demolition_on_demolition_f1", 0.0) * 100.0
        md.append(
            f"| `{rn}` | **{sum(vals)/len(vals):.2f}** | "
            + " | ".join(f"{v:.2f}" for v in vals)
            + f" | {pf1:.2f} | {gd:.2f} | {gg:.2f} | {dg:.2f} | {dd:.2f} |"
        )

    md.append("\n## 5. Unified 4-Benchmark Natural-Language Joint Training & Zero-Shot Transfer (F1 %)")
    md.append("| Run | LEVIR | WHU | SYSU | S2Looking | In-Domain Mean | CDD (0-shot) | CLCD cropland (0-shot) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for rn, tm in master["joint_unified"].items():
        pd = tm["per_dataset"]
        ind = [pd[d]["f1"] * 100.0 for d in ("LEVIR-CD", "WHU-CD", "SYSU-CD", "S2Looking")]
        md.append(
            f"| `{rn}` | "
            + " | ".join(f"{v:.2f}" for v in ind)
            + f" | **{sum(ind)/4:.2f}** | {pd['CDD']['f1']*100:.2f} | {pd['CLCD']['f1']*100:.2f} |"
        )

    md.append("\n## 6. LEVIR-CD Label Efficiency (10k Schedule, Tiled F1 %)")
    md.append("| Label Fraction | ALTER-2B | ALTER-no-LLM | ΔF1 |")
    md.append("|---|---:|---:|---:|")
    for frac, d in master["label_efficiency"].items():
        fa = d["alter_2b"]["stats"]["f1"]["mean"]
        fb = d["no_llm"]["stats"]["f1"]["mean"]
        md.append(f"| `{int(frac)}%` | {fa:.2f} | {fb:.2f} | {fa - fb:+.2f} |")

    md.append("\n## 7. Model Complexity, Throughput, and Memory Footprint (256x256 Pair, RTX 4090D 24GB)")
    md.append("| Run | Total Params (M) | Trainable Params (M) | GFLOPs/pair | Latency b=1 (ms) | Peak VRAM b=1 (GB) | Throughput b=8 (pairs/s) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    for rn, ef in master["efficiency"].items():
        pt = ef["params_total"] / 1e6
        ptr = ef["params_trainable"] / 1e6
        gf_val = ef.get("gflops_per_pair")
        gf_str = f"{gf_val:.1f}" if isinstance(gf_val, (int, float)) and gf_val > 0 else "—"
        lat = ef["latency_ms_b1_mean"]
        mem = ef["peak_mem_gb_b1"]
        tps = ef["pairs_per_s_b8"]
        md.append(f"| `{rn}` | {pt:.2f} | {ptr:.2f} | {gf_str} | {lat:.1f} | {mem:.2f} | {tps:.1f} |")

    md.append("\n## 8. Registration Misalignment & Photometric Shift Robustness (F1 %)")
    md.append("| Run | Clean | Shift 2px | Shift 4px | Shift 8px | Shift 16px | Bright 0.7 | Bright 1.3 | Gamma 0.6 | Gamma 1.6 |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for rn, rb in master["robustness"].items():
        cols = ["clean", "shift_2px", "shift_4px", "shift_8px", "shift_16px", "brightness_0.7", "brightness_1.3", "gamma_0.6", "gamma_1.6"]
        md.append(f"| `{rn}` | " + " | ".join(f"{rb.get(c, 0.0):.2f}" for c in cols) + " |")

    md.append("\n## 9. DR-LHC 3-Group Hypothesis Winning-Rate Specialization (%)")
    md.append("| Run | Change->Chg | Pseudo->ActiveNuis | Pseudo->StaticNuis | Stable->StaticNuis | Stable->ActiveNuis |")
    md.append("|---|---:|---:|---:|---:|---:|")
    for rn, hp in master["hypotheses"].items():
        md.append(
            f"| `{rn}` | {hp['change']['won_change']:.2f} | {hp['pseudo_change']['won_active_nuis']:.2f} | "
            f"{hp['pseudo_change']['won_static_nuis']:.2f} | {hp['stable']['won_static_nuis']:.2f} | {hp['stable']['won_active_nuis']:.2f} |"
        )

    md.append("\n## 10. Cross-Temporal Attention Correspondence Probe (Within-1-Token %, Chance = 3.52%)")
    md.append("| Run | Shift | L0 Top1 | L0 Win1 | L_mid Top1 | L_mid Win1 | L_last Top1 | L_last Win1 |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for rn, cd in master["correspondence"].items():
        for sk in ("corr_shift0", "corr_shift16"):
            if sk not in cd:
                continue
            lays = cd[sk]["layers"]
            lkeys = sorted(lays.keys(), key=lambda s: int(s.split("_")[1]))
            l0, lm, ll = lays[lkeys[0]], lays[lkeys[len(lkeys) // 2]], lays[lkeys[-1]]
            sh = cd[sk]["shift_px"]
            md.append(
                f"| `{rn}` | {sh}px | {l0['top1_expected']*100:.2f} | {l0['top1_within1']*100:.2f} | "
                f"{lm['top1_expected']*100:.2f} | {lm['top1_within1']*100:.2f} | "
                f"{ll['top1_expected']*100:.2f} | {ll['top1_within1']*100:.2f} |"
            )

    out_md = REPO / "research" / "ALTER_MASTER_STATS.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {out_json} and {out_md} ({len(md)} lines).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
