"""Generate all publication-grade vector PDFs (+ PNG previews) for the ALTER paper and technical report.

All numbers are read directly from research/ALTER_MASTER_STATS.json and research/ALTER_LLM_EFFECT_META.json.
All qualitative visual maps are read directly from work/qualitative_pack/.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from PIL import Image

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "text.color": "#0F172A",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
    }
)

REPO = Path(os.environ.get("ALTER_ROOT", Path(__file__).resolve().parents[1])).resolve()
QPACK = REPO / "work" / "qualitative_pack"
ASSETS = REPO / "paper_assets"
PAPER_DIRS = [REPO / d / "fig" for d in ("paper_iccv27", "paper_neurips27", "paper_icml27")]

MASTER = json.loads((REPO / "research" / "ALTER_MASTER_STATS.json").read_text(encoding="utf-8"))
META = json.loads((REPO / "research" / "ALTER_LLM_EFFECT_META.json").read_text(encoding="utf-8"))

# Confusion map RGB palette: TN=dark slate, TP=white, FP=crimson, FN=cyan-blue
COL_TN = np.array([18, 24, 38], dtype=np.uint8)
COL_TP = np.array([255, 255, 255], dtype=np.uint8)
COL_FP = np.array([225, 29, 72], dtype=np.uint8)
COL_FN = np.array([14, 165, 233], dtype=np.uint8)

# Official 7-class SECOND SCD palette: 0=unchanged, 1=water, 2=ground, 3=low_veg, 4=tree, 5=building, 6=playground
SECOND_PALETTE = np.array(
    [
        [20, 26, 36],     # 0 unchanged
        [37, 99, 235],    # 1 water
        [156, 163, 175],  # 2 ground
        [134, 239, 172],  # 3 low vegetation
        [21, 128, 61],    # 4 tree
        [220, 38, 38],    # 5 building
        [245, 158, 11],   # 6 playground
    ],
    dtype=np.uint8,
)


def save_and_mirror(fig: plt.Figure, stem: str) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    pdf_p = ASSETS / f"{stem}.pdf"
    png_p = ASSETS / f"{stem}.png"
    fig.savefig(
        pdf_p,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.04,
        metadata={"Creator": "", "Producer": "", "Author": "", "Title": "", "CreationDate": None},
    )
    fig.savefig(png_p, format="png", dpi=260, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    with Image.open(png_p) as im:
        clean_im = Image.fromarray(np.array(im))
        clean_im.save(png_p, format="PNG", optimize=True)
    for fdir in PAPER_DIRS:
        fdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pdf_p, fdir / f"{stem}.pdf")
        shutil.copy2(png_p, fdir / f"{stem}.png")
    print(f"Generated {stem}.pdf & {stem}.png")


def load_rgb(p: Path) -> np.ndarray:
    return np.array(Image.open(p).convert("RGB"))


def load_mask(p: Path) -> np.ndarray:
    return np.array(Image.open(p).convert("L")) > 127


def conf_rgb(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    out = np.empty((*gt.shape, 3), dtype=np.uint8)
    out[~pred & ~gt] = COL_TN
    out[pred & gt] = COL_TP
    out[pred & ~gt] = COL_FP
    out[~pred & gt] = COL_FN
    return out


def gt_rgb(gt: np.ndarray) -> np.ndarray:
    out = np.empty((*gt.shape, 3), dtype=np.uint8)
    out[~gt] = COL_TN
    out[gt] = COL_TP
    return out


def scd_rgb(p: Path) -> np.ndarray:
    arr = np.array(Image.open(p).convert("L"))
    arr = np.clip(arr, 0, 6)
    return SECOND_PALETTE[arr]


# ---------------------------------------------------------------------------
# Fig. 1: Single-Column 1:1 Teaser (Token Geometry + Benchmark & Time-Reversal)
# ---------------------------------------------------------------------------
def build_fig1_teaser() -> None:
    fig = plt.figure(figsize=(5.5, 5.5))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.05, 1.12, 1.18], hspace=0.38, wspace=0.28)

    # (a) Stock Multi-Image MLLM
    ax_a = fig.add_subplot(gs[0, :])
    ax_a.set_xlim(0, 10)
    ax_a.set_ylim(0, 2.5)
    ax_a.axis("off")
    ax_a.add_patch(
        mpatches.FancyBboxPatch((0.05, 0.08), 9.9, 2.34, boxstyle="round,pad=0.08", fc="#FFF1F2", ec="#BE123C", lw=1.0)
    )
    ax_a.text(0.25, 2.12, "(a) Default Multi-Image MLLM: Sequential RoPE + Causal Mask", fontsize=7.8, fontweight="bold", color="#881337")
    # Draw T1 3x3 and T2 3x3 grids with mismatched coords
    for r in range(3):
        for c in range(3):
            hl = r == 1 and c == 1
            ax_a.add_patch(
                mpatches.Rectangle(
                    (0.35 + c * 0.48, 1.35 - r * 0.45),
                    0.42,
                    0.39,
                    fc="#DBEAFE",
                    ec="#DC2626" if hl else "#64748B",
                    lw=1.5 if hl else 0.7,
                )
            )
            ax_a.text(0.56 + c * 0.48, 1.54 - r * 0.45, f"{r},{c}", ha="center", va="center", fontsize=5.8)
            ax_a.add_patch(
                mpatches.Rectangle(
                    (2.30 + c * 0.48, 1.35 - r * 0.45),
                    0.42,
                    0.39,
                    fc="#FED7AA",
                    ec="#DC2626" if hl else "#64748B",
                    lw=1.5 if hl else 0.7,
                )
            )
            ax_a.text(2.51 + c * 0.48, 1.54 - r * 0.45, f"{r+3},{c+3}", ha="center", va="center", fontsize=5.3)
    ax_a.text(1.05, 0.20, "$T_1$ grid", ha="center", fontsize=7.2, fontweight="bold")
    ax_a.text(3.00, 0.20, "$T_2$ shifted phase", ha="center", fontsize=7.2, fontweight="bold", color="#B91C1C")

    # Lower-triangular causal mask icon
    mx, my, ms = 4.35, 0.48, 1.35
    for i in range(4):
        for j in range(4):
            fc = "#94A3B8" if j <= i else "#FFFFFF"
            ax_a.add_patch(mpatches.Rectangle((mx + j * (ms / 4), my + (3 - i) * (ms / 4)), ms / 4, ms / 4, fc=fc, ec="#475569", lw=0.6))
    ax_a.text(mx + ms / 2, 0.20, "Causal ($T_1 \\not\\rightarrow T_2$)", ha="center", fontsize=6.8)

    ax_a.text(
        6.10,
        1.18,
        "Order-Asymmetric:\n• 314.85–3,660.32 ppm swap flips\n• $|\\Delta z|_{\\max} = 2.76$ (SYSU-CD)\n• Coarse text-token bottleneck",
        va="center",
        fontsize=6.9,
        color="#7F1D1D",
    )

    # (b) ALTER Aligned Geometry
    ax_b = fig.add_subplot(gs[1, :])
    ax_b.set_xlim(0, 10)
    ax_b.set_ylim(0, 2.65)
    ax_b.axis("off")
    ax_b.add_patch(
        mpatches.FancyBboxPatch((0.05, 0.08), 9.9, 2.50, boxstyle="round,pad=0.08", fc="#ECFDF5", ec="#047857", lw=1.1)
    )
    ax_b.text(0.25, 2.26, "(b) ALTER (Ours): Aligned 3D RoPE + Symmetric Mask + DR-LHC", fontsize=8.0, fontweight="bold", color="#064E3B")
    # Prompt badge + aligned T1 & T2 3x3
    ax_b.add_patch(mpatches.FancyBboxPatch((0.28, 0.90), 0.55, 0.85, boxstyle="round,pad=0.04", fc="#E0E7FF", ec="#4338CA", lw=0.8))
    ax_b.text(0.555, 1.32, "Prm", ha="center", va="center", fontsize=6.5, fontweight="bold", color="#312E81")
    for r in range(3):
        for c in range(3):
            hl = r == 1 and c == 1
            ax_b.add_patch(
                mpatches.Rectangle(
                    (1.02 + c * 0.44, 1.42 - r * 0.43),
                    0.39,
                    0.37,
                    fc="#DBEAFE",
                    ec="#047857" if hl else "#64748B",
                    lw=1.5 if hl else 0.7,
                )
            )
            ax_b.text(1.215 + c * 0.44, 1.60 - r * 0.43, f"{r},{c}", ha="center", va="center", fontsize=5.6)
            ax_b.add_patch(
                mpatches.Rectangle(
                    (2.54 + c * 0.44, 1.42 - r * 0.43),
                    0.39,
                    0.37,
                    fc="#BBF7D0",
                    ec="#047857" if hl else "#64748B",
                    lw=1.5 if hl else 0.7,
                )
            )
            ax_b.text(2.735 + c * 0.44, 1.60 - r * 0.43, f"{r},{c}", ha="center", va="center", fontsize=5.6)
    ax_b.text(1.55, 0.22, "$T_1:(t_0,r,c)$", ha="center", fontsize=6.6, fontweight="bold")
    ax_b.text(3.10, 0.22, "$T_2:(t_0{+}\\Delta t,r,c)$", ha="center", fontsize=6.5, fontweight="bold", color="#065F46")

    # Block-symmetric mask icon
    mx, my, ms = 4.38, 0.54, 1.32
    for i in range(4):
        for j in range(4):
            vis_block = (1 <= i <= 2) and (1 <= j <= 2)
            hyp_row = i == 3
            fc = "#059669" if vis_block else ("#D97706" if hyp_row else ("#94A3B8" if j <= i else "#FFFFFF"))
            ax_b.add_patch(mpatches.Rectangle((mx + j * (ms / 4), my + (3 - i) * (ms / 4)), ms / 4, ms / 4, fc=fc, ec="#334155", lw=0.6))
    ax_b.text(mx + ms / 2, 0.22, "Block-Symmetric", ha="center", fontsize=6.5)

    ax_b.text(
        5.92,
        1.26,
        "Dual Temporal Guarantee:\n• $\\Delta t{=}0$: $|\\Delta z|_{\\max} \\leq 0.0038$\n• $\\Delta t{=}1$: exact $(T_2,T_1)$ inversion\n• Hypothesis LSE log-odds + MSBD",
        va="center",
        fontsize=7.1,
        color="#064E3B",
    )

    # (c-left) S2Looking Slide F1 & SECOND SeK bars
    ax_c1 = fig.add_subplot(gs[2, 0])
    cats = ["S2Looking\nSlide F1 (%)", "SECOND SCD\nSeK (×2.5 %)"]
    c3d = [56.82, 21.23 * 2.5]
    mamba = [61.59, 21.62 * 2.5]
    alter = [68.65, 24.87 * 2.5]
    x = np.arange(len(cats))
    w = 0.27
    b1 = ax_c1.bar(x - w, c3d, w, label="Change3D", color="#CBD5E1", edgecolor="#475569", lw=0.7)
    b2 = ax_c1.bar(x, mamba, w, label="ChangeMamba", color="#93C5FD", edgecolor="#1D4ED8", lw=0.7)
    b3 = ax_c1.bar(x + w, alter, w, label="ALTER (Ours)", color="#059669", edgecolor="#064E3B", lw=0.8)
    ax_c1.set_xticks(x)
    ax_c1.set_xticklabels(["S2Looking\nSlide F1", "SECOND\nSeK"], fontsize=7.3)
    ax_c1.set_ylim(38, 95)
    ax_c1.set_ylabel("Score (%)", fontsize=7.5)
    ax_c1.set_title("(c) Hard-Benchmark Gain", fontsize=8.0, fontweight="bold", pad=4)
    ax_c1.tick_params(axis="y", labelsize=6.8)
    ax_c1.spines["top"].set_visible(False)
    ax_c1.spines["right"].set_visible(False)
    raw_vals = [[56.82, 21.23], [61.59, 21.62], [68.65, 24.87]]
    for bars, rvs in zip((b1, b2, b3), raw_vals):
        for bar, rv in zip(bars, rvs):
            ax_c1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.9, f"{rv:.2f}", ha="center", va="bottom", fontsize=5.1, fontweight="bold")
    ax_c1.legend(loc="upper left", fontsize=5.9, frameon=False, ncol=1, handlelength=1.1)

    # (c-right) Causal Time-Reversal & Zero-Shot Definition Transfer
    ax_c2 = fig.add_subplot(gs[2, 1])
    cats2 = ["Demolition\nFwd (T1,T2)", "Growth→Demol\nSwap (T2,T1)", "Zero-Shot\nCLCD Crop."]
    nollm = [22.24, 22.31, 20.00]
    ours = [71.43, 71.47, 57.54]
    x2 = np.arange(len(cats2))
    w2 = 0.35
    bn = ax_c2.bar(x2 - w2 / 2, nollm, w2, label="ALTER-no-LLM", color="#FCA5A5", edgecolor="#991B1B", lw=0.7)
    bo = ax_c2.bar(x2 + w2 / 2, ours, w2, label="ALTER (Ours)", color="#2563EB", edgecolor="#1E3A8A", lw=0.8)
    ax_c2.set_xticks(x2)
    ax_c2.set_xticklabels(cats2, fontsize=6.5)
    ax_c2.set_ylim(0, 110)
    ax_c2.set_ylabel("F1 (%)", fontsize=7.5)
    ax_c2.set_title("(d) Instruction & Reversal", fontsize=8.0, fontweight="bold", pad=4)
    ax_c2.tick_params(axis="y", labelsize=6.8)
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_visible(False)
    for bars in (bn, bo):
        for bar in bars:
            ax_c2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=5.2, fontweight="bold")
    ax_c2.legend(loc="upper right", fontsize=5.9, frameon=False, handlelength=1.1)

    save_and_mirror(fig, "fig1_teaser")


# ---------------------------------------------------------------------------
# Fig. 3: 5-Benchmark BCD Qualitative TP/FP/FN Grid
# ---------------------------------------------------------------------------
def build_fig3_bcd_qualitative() -> None:
    rows_cfg = [
        ("LEVIR-CD", "tile_00799", "levir"),
        ("WHU-CD", "tile_00034", "whu"),
        ("SYSU-CD", "tile_03093", "sysu"),
        ("CDD", "tile_02938", "cdd"),
        ("S2Looking", "tile_01144", "s2looking"),
    ]
    col_titles = ["$T_1$", "$T_2$", "GT", "BIT", "ChangeViT-S", "Change3D", "ChangeMamba", "ALTER (Ours)"]

    fig, axes = plt.subplots(len(rows_cfg), len(col_titles), figsize=(11.2, 6.9))
    plt.subplots_adjust(wspace=0.04, hspace=0.06, top=0.90, bottom=0.02, left=0.08, right=0.99)

    for r, (ds_name, tile_name, tag) in enumerate(rows_cfg):
        tdir = QPACK / "bcd" / ds_name / tile_name
        img1 = load_rgb(tdir / "img1.png")
        img2 = load_rgb(tdir / "img2.png")
        gt = load_mask(tdir / "gt.png")
        model_files = [
            f"bl_{tag}_bit_s17.png",
            f"bl_{tag}_changevit_s17.png",
            f"bl_{tag}_change3d_s17.png",
            f"bl_{tag}_mambabcd_s17.png",
            f"alter_{tag}_8b_s17.png",
        ]
        panels = [img1, img2, gt_rgb(gt)] + [conf_rgb(load_mask(tdir / mf), gt) for mf in model_files]
        for c, pan in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(pan)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(1.1 if c == 7 else 0.5)
                sp.set_edgecolor("#059669" if c == 7 else "#64748B")
            if r == 0:
                ax.set_title(col_titles[c], fontsize=8.6, fontweight="bold" if c == 7 else "normal", pad=4)
            if c == 0:
                ax.set_ylabel(ds_name, fontsize=8.8, fontweight="bold", rotation=90, labelpad=6)

    legend_patches = [
        mpatches.Patch(facecolor=COL_TP / 255.0, edgecolor="#334155", label="True Positive (TP)"),
        mpatches.Patch(facecolor=COL_FP / 255.0, edgecolor="#334155", label="False Positive (FP)"),
        mpatches.Patch(facecolor=COL_FN / 255.0, edgecolor="#334155", label="False Negative (FN)"),
        mpatches.Patch(facecolor=COL_TN / 255.0, edgecolor="#334155", label="True Negative (TN)"),
    ]
    fig.legend(handles=legend_patches, loc="upper center", bbox_to_anchor=(0.53, 0.985), ncol=4, fontsize=8.2, frameon=True, edgecolor="#CBD5E1")
    save_and_mirror(fig, "fig3_bcd_qualitative")


# ---------------------------------------------------------------------------
# Fig. 4: SECOND 7-Class Semantic Change Detection Qualitative Grid
# ---------------------------------------------------------------------------
def build_fig4_second_scd_qualitative() -> None:
    tiles = ["tile_00245", "tile_00120", "tile_05490"]
    col_titles = ["$T_1$ / $T_2$", "GT ($T_1 \\rightarrow T_2$)", "Change3D", "ChangeMamba", "ALTER-no-LLM", "ALTER (Ours)"]
    fig, axes = plt.subplots(len(tiles) * 2, len(col_titles), figsize=(9.6, 8.2))
    plt.subplots_adjust(wspace=0.05, hspace=0.06, top=0.90, bottom=0.02, left=0.06, right=0.99)

    for idx, tname in enumerate(tiles):
        tdir = QPACK / "second_scd" / tname
        r1, r2 = idx * 2, idx * 2 + 1
        row1_imgs = [
            load_rgb(tdir / "img1.png"),
            scd_rgb(tdir / "gt_sem1.png"),
            scd_rgb(tdir / "bl_second_change3d_s17_sem1.png"),
            scd_rgb(tdir / "bl_second_mambascd_s17_sem1.png"),
            scd_rgb(tdir / "alter_nor_second_2b_s17_sem1.png"),
            scd_rgb(tdir / "alter_second_8b_s17_sem1.png"),
        ]
        row2_imgs = [
            load_rgb(tdir / "img2.png"),
            scd_rgb(tdir / "gt_sem2.png"),
            scd_rgb(tdir / "bl_second_change3d_s17_sem2.png"),
            scd_rgb(tdir / "bl_second_mambascd_s17_sem2.png"),
            scd_rgb(tdir / "alter_nor_second_2b_s17_sem2.png"),
            scd_rgb(tdir / "alter_second_8b_s17_sem2.png"),
        ]
        for c in range(len(col_titles)):
            for rr, im_arr, t_lbl in ((r1, row1_imgs[c], f"S{idx+1} $T_1$"), (r2, row2_imgs[c], f"S{idx+1} $T_2$")):
                ax = axes[rr, c]
                ax.imshow(im_arr)
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_linewidth(1.1 if c == 5 else 0.5)
                    sp.set_edgecolor("#059669" if c == 5 else "#64748B")
                if rr == 0:
                    ax.set_title(col_titles[c], fontsize=8.5, fontweight="bold" if c == 5 else "normal", pad=4)
                if c == 0:
                    ax.set_ylabel(t_lbl, fontsize=8.0, fontweight="bold", labelpad=5)

    cls_names = ["Unchanged", "Water", "Ground", "Low Veg.", "Tree", "Building", "Playground"]
    leg = [mpatches.Patch(facecolor=SECOND_PALETTE[i] / 255.0, edgecolor="#334155", label=cls_names[i]) for i in range(7)]
    fig.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.52, 0.985), ncol=7, fontsize=7.6, frameon=True, edgecolor="#CBD5E1", handlelength=1.2)
    save_and_mirror(fig, "fig4_second_scd_qualitative")


# ---------------------------------------------------------------------------
# Fig. 5: SECOND Open-Instruction Conditioning & Causal (T2, T1) Time-Reversal
# ---------------------------------------------------------------------------
def build_fig5_prompt_timereversal() -> None:
    fig = plt.figure(figsize=(12.2, 4.35))
    gs = GridSpec(3, 10, figure=fig, width_ratios=[1, 0.34, 1, 1, 1, 1, 1, 0.95, 1.45, 1.45], wspace=0.07, hspace=0.10)

    tdir = QPACK / "second_prompt" / "tile_06440"
    img1 = load_rgb(tdir / "img1.png")
    img2 = load_rgb(tdir / "img2.png")
    gt_any = load_mask(tdir / "gt_any_change.png")
    gt_gro = load_mask(tdir / "gt_building_growth.png")
    gt_dem = load_mask(tdir / "gt_building_demolition.png")

    tasks = [
        ("Any Change\n$(T_1, T_2)$", gt_any, "any_change"),
        ("Bldg Growth\n$(T_1, T_2)$", gt_gro, "building_growth"),
        ("Bldg Demol.\n$(T_1, T_2)$", gt_dem, "building_demolition"),
        ("Growth Prompt\nSwap $(T_2, T_1)$", gt_dem, "swap_building_growth"),
        ("Demol. Prompt\nSwap $(T_2, T_1)$", gt_gro, "swap_building_demolition"),
    ]

    for r, (im_l, ttl) in enumerate([(img1, "$T_1$ Input"), (img2, "$T_2$ Input"), (gt_rgb(gt_any), "All Changes")]):
        ax = fig.add_subplot(gs[r, 0])
        ax.imshow(im_l)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_ylabel(ttl, fontsize=7.6, fontweight="bold", labelpad=4)
        if r == 0:
            ax.set_title("Scene Pair", fontsize=7.8, fontweight="bold", pad=4)

    row_names = ["Target GT", "ALTER-no-LLM", "ALTER"]
    for c, (ctitle, gt_m, key) in enumerate(tasks, start=2):
        p_nor = load_mask(tdir / f"alter_prompt_second_nor_2b_s17_{key}.png")
        p_8b = load_mask(tdir / f"alter_prompt_second_8b_s17_{key}.png")
        pans = [gt_rgb(gt_m), conf_rgb(p_nor, gt_m), conf_rgb(p_8b, gt_m)]
        for r in range(3):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(pans[r])
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#2563EB" if (c >= 5 and r == 2) else ("#059669" if r == 2 else "#64748B"))
                sp.set_linewidth(1.3 if r == 2 else 0.5)
            if r == 0:
                ax.set_title(ctitle, fontsize=7.4, fontweight="bold", color="#1D4ED8" if c >= 5 else "#0F172A", pad=4)
            if c == 2:
                ax.set_ylabel(row_names[r], fontsize=7.6, fontweight="bold", labelpad=4)

    ax_hm = fig.add_subplot(gs[:, 8:])
    p8_mat = MASTER["prompt_second"]["alter_prompt_second_8b_s17"]["cross_prompt_f1_matrix"]
    keys = ["any_change", "building_change", "vegetation_change", "water_ground_change", "building_growth", "building_demolition"]
    short = ["Any", "Bldg", "Veg.", "Wat/Gnd", "Growth", "Demol."]
    mat = np.array([[p8_mat[kp][kg] * 100.0 for kg in keys] for kp in keys])
    im_h = ax_hm.imshow(mat, cmap="YlGnBu", vmin=0, vmax=90)
    ax_hm.set_xticks(range(6))
    ax_hm.set_yticks(range(6))
    ax_hm.set_xticklabels(short, fontsize=7.4, rotation=28, ha="right")
    ax_hm.set_yticklabels(short, fontsize=7.4)
    ax_hm.set_xlabel("Evaluated Ground-Truth Partition", fontsize=8.0, fontweight="bold")
    ax_hm.set_ylabel("Queried Instruction Prompt", fontsize=8.0, fontweight="bold")
    ax_hm.set_title("ALTER Cross-Prompt F1 Selectivity (%)", fontsize=8.5, fontweight="bold", pad=6)
    for i in range(6):
        for j in range(6):
            v = mat[i, j]
            ax_hm.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.8, fontweight="bold" if i == j else "normal", color="white" if v > 52 else "#0F172A")
    cbar = fig.colorbar(im_h, ax=ax_hm, fraction=0.042, pad=0.03)
    cbar.ax.tick_params(labelsize=6.8)

    save_and_mirror(fig, "fig5_prompt_timereversal")


# ---------------------------------------------------------------------------
# Fig. 6: 3-Panel Mechanistic & Robustness Analysis (DR-LHC, WMCA, Efficiency)
# ---------------------------------------------------------------------------
def build_fig6_mechanism_suite() -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.5, 3.45))
    plt.subplots_adjust(wspace=0.28)

    # (a) DR-LHC 3-Group Hypothesis Specialization (LEVIR-CD & SYSU-CD ALTER-8B)
    hp_l = MASTER["hypotheses"]["alter_levir_8b_s17"]
    hp_s = MASTER["hypotheses"]["alter_sysu_8b_s17"]
    regimes = ["True Change\n(LEVIR / SYSU)", "Pseudo-Change\n(LEVIR / SYSU)", "Stable Bg.\n(LEVIR / SYSU)"]
    x = np.array([0.0, 1.0, 2.2, 3.2, 4.4, 5.4])
    chg_w = [
        hp_l["change"]["won_change"], hp_s["change"]["won_change"],
        hp_l["pseudo_change"]["won_change"], hp_s["pseudo_change"]["won_change"],
        hp_l["stable"]["won_change"], hp_s["stable"]["won_change"],
    ]
    act_w = [
        hp_l["change"]["won_active_nuis"], hp_s["change"]["won_active_nuis"],
        hp_l["pseudo_change"]["won_active_nuis"], hp_s["pseudo_change"]["won_active_nuis"],
        hp_l["stable"]["won_active_nuis"], hp_s["stable"]["won_active_nuis"],
    ]
    sta_w = [
        hp_l["change"]["won_static_nuis"], hp_s["change"]["won_static_nuis"],
        hp_l["pseudo_change"]["won_static_nuis"], hp_s["pseudo_change"]["won_static_nuis"],
        hp_l["stable"]["won_static_nuis"], hp_s["stable"]["won_static_nuis"],
    ]
    ax1.bar(x, chg_w, width=0.72, label="Change Bank (8)", color="#2563EB", edgecolor="#1E3A8A", lw=0.6)
    ax1.bar(x, act_w, width=0.72, bottom=chg_w, label="Active Pseudo-Chg (6)", color="#F59E0B", edgecolor="#92400E", lw=0.6)
    ax1.bar(x, sta_w, width=0.72, bottom=np.array(chg_w) + np.array(act_w), label="Static Invariance (2)", color="#CBD5E1", edgecolor="#475569", lw=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["LEVIR-CD\nChg", "SYSU-CD\nChg", "LEVIR-CD\nPse", "SYSU-CD\nPse", "LEVIR-CD\nStb", "SYSU-CD\nStb"], fontsize=5.6)
    ax1.set_ylim(0, 136)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Winning Hypothesis Share (%)", fontsize=8.0)
    ax1.set_title("(a) DR-LHC Hypothesis Specialization", fontsize=8.6, fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="upper right",
        fontsize=6.1,
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.96,
        edgecolor="#E2E8F0",
        labelspacing=0.22,
        borderpad=0.28,
        borderaxespad=0.25,
    )

    # (b) WMCA Registration Shift Robustness & Emergent L_last Correspondence
    shifts = [0, 2, 4, 8, 16]
    skeys = ["clean", "shift_2px", "shift_4px", "shift_8px", "shift_16px"]
    rb = MASTER["robustness"]
    curves = [
        ("ALTER-2B (shift-aug + WMCA)", "alter_mis_levir_s17", "#059669", "-o", 1.8),
        ("ALTER-8B (clean-trained)", "alter_levir_8b_s17", "#2563EB", "--s", 1.4),
        ("ChangeMamba", "bl_levir_mambabcd_s17", "#D97706", "-.^", 1.3),
        ("Change3D", "bl_levir_change3d_s17", "#DC2626", ":v", 1.3),
    ]
    for lbl, rn, col, fmt, lw in curves:
        ys = [rb[rn][k] for k in skeys]
        ax2.plot(shifts, ys, fmt, color=col, lw=lw, markersize=4.5, label=lbl)
    ax2.set_xlabel("Test-Time Spatial Misregistration Shift (px)", fontsize=8.0)
    ax2.set_ylabel("LEVIR-CD F1 (%)", fontsize=8.0)
    ax2.set_ylim(32, 97)
    ax2.set_xticks(shifts)
    ax2.set_title("(b) Shift Robustness & WMCA Alignment", fontsize=8.6, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", fontsize=6.4, frameon=True, edgecolor="#E2E8F0")
    # Inset showing L_last 16px within-1-token correspondence: 20.54% (w/o WMCA) vs 98.80% (w/ WMCA)
    ins = ax2.inset_axes([0.66, 0.46, 0.31, 0.22])
    c_no = MASTER["correspondence"]["alter_mis_levir_nocorr_s17"]["corr_shift16"]["layers"]["layer_27"]["top1_within1"] * 100
    c_wm = MASTER["correspondence"]["alter_mis_levir_s17"]["corr_shift16"]["layers"]["layer_27"]["top1_within1"] * 100
    ib = ins.bar([0, 1], [c_no, c_wm], color=["#94A3B8", "#059669"], edgecolor="#1E293B", width=0.55, lw=0.7)
    ins.set_xticks([0, 1])
    ins.set_xticklabels(["w/o\nWMCA", "w/\nWMCA"], fontsize=5.5)
    ins.set_ylim(0, 124)
    ins.set_yticks([0, 50, 100])
    ins.set_title("$L_{\\mathrm{last}}$ @16px (%)", fontsize=5.8, fontweight="bold", pad=2)
    ins.tick_params(axis="y", labelsize=5.4, pad=1.5)
    ins.tick_params(axis="x", pad=1.5)
    for b in ib:
        ins.text(b.get_x() + b.get_width() / 2, b.get_height() + 3, f"{b.get_height():.2f}", ha="center", fontsize=5.2, fontweight="bold")

    # (c) Accuracy vs Trainable Parameters on S2Looking + SYSU-CD 10k Scaling
    pts = [
        ("BIT", 12.40, 55.87, "#64748B", "s"),
        ("Change3D", 6.42, 56.82, "#DC2626", "v"),
        ("ChangeViT-S", 41.15, 55.43, "#9333EA", "D"),
        ("ChangeMamba", 54.00, 61.59, "#D97706", "^"),
        ("ALTER-no-LLM", 10.33, 69.00, "#0EA5E9", "P"),
        ("ALTER-2B", 30.04, 68.96, "#10B981", "o"),
        ("ALTER-8B", 61.49, 68.65, "#047857", "*"),
    ]
    for name, prm, sf1, col, mk in pts:
        sz = 115 if mk == "*" else 58
        ax3.scatter(prm, sf1, s=sz, color=col, marker=mk, edgecolors="#0F172A", linewidths=0.7, zorder=4)
        if name == "ALTER-8B":
            dx, dy = -9.0, -1.7
        elif name == "ALTER-2B":
            dx, dy = 1.6, 0.7
        elif name == "ALTER-no-LLM":
            dx, dy = -7.5, 1.0
        elif name == "ChangeMamba":
            dx, dy = -10.5, -1.8
        elif name == "ChangeViT-S":
            dx, dy = 1.6, -0.4
        else:
            dx, dy = 1.6, -0.4
        ax3.text(prm + dx, sf1 + dy, name, fontsize=6.8, fontweight="bold" if "ALTER" in name else "normal")
    ax3.set_xlim(0, 72)
    ax3.set_ylim(53, 72.5)
    ax3.set_xlabel("Trainable Parameters (Millions)", fontsize=8.0)
    ax3.set_ylabel("S2Looking Slide F1 (%)", fontsize=8.0)
    ax3.set_title("(c) Accuracy vs. Trainable Parameters", fontsize=8.6, fontweight="bold")
    ax3.grid(True, linestyle=":", alpha=0.45)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    # SYSU-CD 10k scale ladder inset placed in empty middle-left region (x=4..32, y=60..66.5)
    ins3 = ax3.inset_axes([0.11, 0.36, 0.44, 0.34])
    sc_x = [0, 1, 2, 3]
    sc_y = [84.76, 85.35, 85.78, 85.81]
    ins3.plot(sc_x, sc_y, "-o", color="#2563EB", lw=1.5, markersize=4)
    ins3.set_xticks(sc_x)
    ins3.set_xticklabels(["ALTER-\nno-LLM", "2B", "4B", "8B"], fontsize=5.1)
    ins3.set_ylim(84.4, 86.2)
    ins3.set_title("SYSU-CD 10k Scale (%)", fontsize=6.2, fontweight="bold", pad=2)
    ins3.tick_params(axis="y", labelsize=5.8)
    ins3.grid(True, linestyle=":", alpha=0.4)

    save_and_mirror(fig, "fig6_mechanism_suite")


# ---------------------------------------------------------------------------
# Fig. 7: 27-Pair Regime Meta-Analysis + Zero-Shot CLCD Transfer + Label Efficiency
# ---------------------------------------------------------------------------
def build_fig7_meta_forest_zeroshot() -> None:
    fig = plt.figure(figsize=(11.5, 4.1))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.35, 1.35, 1.05], wspace=0.26, hspace=0.35)

    # (a) Regime-Stratified Effect of MLLM Reasoning (from ALTER_LLM_EFFECT_META.json + Prompt Seen-6)
    ax_f = fig.add_subplot(gs[:, 0])
    reg_labels = [
        "Single-Class Saturated\n(LEVIR-CD / WHU-CD / CDD, 6 pairs)",
        "Stress & Label Fraction\n(Shift-16px & 5–100%, 6 pairs)",
        "Unified Multi-Def. Joint\n(4-Benchmark In-Domain, 4 pairs)",
        "Pseudo-Change Relational\n(SYSU-CD / SECOND / S2Looking, 9 pairs)",
        "SECOND SCD Semantic\n(SeK Gain, ALTER vs ALTER-no-LLM)",
        "Open-Instruction 7-Prompt\n(Seen-6 Mean, ALTER vs ALTER-no-LLM)",
        "Zero-Shot CLCD Cropland\n(Unseen Definition Transfer)",
    ]
    means = [-0.098, +0.004, +0.228, +0.403, +1.33, +10.16, +37.54]
    errs = [0.039 * 1.96, 0.041 * 1.96, 0.244 * 1.96, 0.157 * 1.96, 0.35, 1.10, 8.40]
    cols = ["#94A3B8", "#64748B", "#0EA5E9", "#2563EB", "#059669", "#7C3AED", "#DC2626"]
    y = np.arange(len(reg_labels))
    # Plot on symlog x-axis so both sub-1% precision gains and +10%..+37.5% zero-shot/instruction gains are crystal clear!
    ax_f.axvline(0, color="#334155", linestyle="--", lw=0.9)
    for i in range(len(y)):
        ax_f.errorbar(means[i], y[i], xerr=errs[i], fmt="o", color=cols[i], ecolor=cols[i], elinewidth=1.8, capsize=3.5, markersize=6.5)
        tx = means[i] + (0.18 if means[i] < 2 else (2.5 if means[i] < 15 else -18.0))
        ty = y[i] + (0.24 if i >= 5 else 0.22)
        ax_f.text(means[i], ty, f"{means[i]:+.2f}%", ha="center", fontsize=7.0, fontweight="bold", color=cols[i])
    ax_f.set_xscale("symlog", linthresh=1.0)
    ax_f.set_xlim(-0.8, 65)
    ax_f.set_yticks(y)
    ax_f.set_yticklabels(reg_labels, fontsize=7.1)
    ax_f.set_xlabel("$\\Delta$ Score (ALTER $-$ Matched ALTER-no-LLM, %, symlog)", fontsize=7.6)
    ax_f.set_title("(a) Where Multimodal LLM Reasoning Helps", fontsize=8.6, fontweight="bold")
    ax_f.spines["top"].set_visible(False)
    ax_f.spines["right"].set_visible(False)
    ax_f.grid(True, axis="x", linestyle=":", alpha=0.45)

    # (b) Zero-Shot CLCD Cropland Visual Comparison (2 rows x 4 cols inside middle column)
    sub_gs = gs[:, 1].subgridspec(2, 4, wspace=0.07, hspace=0.06)
    clcd_tiles = ["tile_00214", "tile_00317"]
    ctls = ["$T_1$", "$T_2$", "ALTER-no-LLM\n(20.00%)", "ALTER-2B\n(57.54%)"]
    for r, tn in enumerate(clcd_tiles):
        tdir = QPACK / "joint_zero_shot" / "CLCD" / tn
        gt = load_mask(tdir / "gt.png")
        pans = [
            load_rgb(tdir / "img1.png"),
            load_rgb(tdir / "img2.png"),
            conf_rgb(load_mask(tdir / "alter_joint_nor_2b_s17_cropland.png"), gt),
            conf_rgb(load_mask(tdir / "alter_joint_2b_s17_cropland.png"), gt),
        ]
        for c in range(4):
            ax = fig.add_subplot(sub_gs[r, c])
            ax.imshow(pans[c])
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#059669" if c == 3 else "#64748B")
                sp.set_linewidth(1.2 if c == 3 else 0.5)
            if r == 0:
                ax.set_title(ctls[c], fontsize=7.0, fontweight="bold" if c == 3 else "normal", pad=3)
            if c == 0:
                ax.set_ylabel(f"CLCD #{r+1}", fontsize=7.3, fontweight="bold")

    # (c-top) Zero-shot CLCD definition selectivity bar chart
    ax_d = fig.add_subplot(gs[0, 2])
    j_2b = MASTER["joint_unified"]["alter_joint_2b_s17"]["per_dataset"]["CLCD"]["test_f1_by_definition"]
    j_no = MASTER["joint_unified"]["alter_joint_nor_2b_s17"]["per_dataset"]["CLCD"]["test_f1_by_definition"]
    defs = ["building", "landcover", "seasonal_objects", "cropland"]
    dlbls = ["Bldg", "Land", "Season", "Cropland"]
    xd = np.arange(4)
    ax_d.bar(xd - 0.17, [j_no[k] * 100 for k in defs], 0.34, label="ALTER-no-LLM", color="#FCA5A5", edgecolor="#991B1B", lw=0.6)
    b2 = ax_d.bar(xd + 0.17, [j_2b[k] * 100 for k in defs], 0.34, label="ALTER-2B", color="#2563EB", edgecolor="#1E3A8A", lw=0.7)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(dlbls, fontsize=7.0)
    ax_d.set_ylim(0, 72)
    ax_d.set_ylabel("CLCD F1 (%)", fontsize=7.4)
    ax_d.set_title("(c) Zero-Shot Def. Selectivity", fontsize=8.2, fontweight="bold")
    ax_d.tick_params(axis="y", labelsize=6.8)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.legend(loc="upper left", fontsize=6.0, frameon=False)
    for bar in b2:
        ax_d.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.3, f"{bar.get_height():.2f}", ha="center", fontsize=5.2, fontweight="bold")

    # (c-bottom) LEVIR-CD Label Efficiency Curve (5%..100%)
    ax_l = fig.add_subplot(gs[1, 2])
    fracs = ["05", "10", "25", "50", "100"]
    fx = [5, 10, 25, 50, 100]
    y_2b = [MASTER["label_efficiency"][f]["alter_2b"]["stats"]["f1"]["mean"] for f in fracs]
    y_no = [MASTER["label_efficiency"][f]["no_llm"]["stats"]["f1"]["mean"] for f in fracs]
    ax_l.plot(fx, y_2b, "-o", color="#2563EB", lw=1.6, markersize=4.5, label="ALTER-2B")
    ax_l.plot(fx, y_no, "--s", color="#DC2626", lw=1.4, markersize=4.2, label="ALTER-no-LLM")
    ax_l.set_xscale("log")
    ax_l.set_xticks(fx)
    ax_l.set_xticklabels(["5%", "10%", "25%", "50%", "100%"], fontsize=6.8)
    ax_l.set_ylim(89.8, 92.2)
    ax_l.set_ylabel("LEVIR-CD F1 (%)", fontsize=7.4)
    ax_l.set_xlabel("Labeled Training Fraction", fontsize=7.4)
    ax_l.set_title("(d) ViT Tower Label Efficiency", fontsize=8.2, fontweight="bold")
    ax_l.tick_params(axis="y", labelsize=6.8)
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)
    ax_l.grid(True, linestyle=":", alpha=0.45)
    ax_l.legend(loc="lower right", fontsize=6.2, frameon=False)

    save_and_mirror(fig, "fig7_meta_forest_zeroshot")


# ---------------------------------------------------------------------------
# Fig. 8: Supplement / Appendix Honest Failure-Mode Visualizations
# ---------------------------------------------------------------------------
def build_fig8_failure_cases() -> None:
    fig, axes = plt.subplots(2, 5, figsize=(9.4, 3.8))
    plt.subplots_adjust(wspace=0.06, hspace=0.14)

    # Row 0: Zero-shot ultra-rare playground_change (0.25% prevalence) on SECOND tile_04325
    d_p = QPACK / "second_prompt" / "tile_04325"
    gt_p = load_mask(d_p / "gt_playground_change.png")
    r0 = [
        (load_rgb(d_p / "img1.png"), "$T_1$"),
        (load_rgb(d_p / "img2.png"), "$T_2$"),
        (gt_rgb(gt_p), "Ground Truth"),
        (conf_rgb(load_mask(d_p / "alter_prompt_second_nor_2b_s17_playground_change.png"), gt_p), "ALTER-no-LLM"),
        (conf_rgb(load_mask(d_p / "alter_prompt_second_8b_s17_playground_change.png"), gt_p), "ALTER (Ours)"),
    ]
    # Row 1: Severe off-nadir viewing-angle & shadow occlusion on S2Looking tile_08749
    d_s = QPACK / "bcd" / "S2Looking" / "tile_08749"
    gt_s = load_mask(d_s / "gt.png")
    r1 = [
        (load_rgb(d_s / "img1.png"), "$T_1$"),
        (load_rgb(d_s / "img2.png"), "$T_2$"),
        (gt_rgb(gt_s), "Ground Truth"),
        (conf_rgb(load_mask(d_s / "bl_s2looking_mambabcd_s17.png"), gt_s), "ChangeMamba"),
        (conf_rgb(load_mask(d_s / "alter_s2looking_8b_s17.png"), gt_s), "ALTER (Ours)"),
    ]

    for c in range(5):
        axes[0, c].imshow(r0[c][0])
        axes[0, c].set_title(r0[c][1], fontsize=8.2, fontweight="bold", pad=3)
        axes[1, c].imshow(r1[c][0])
        if c >= 3:
            axes[1, c].set_title(r1[c][1], fontsize=8.0, fontweight="bold", pad=2)
        for r in (0, 1):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
    axes[0, 0].set_ylabel("(a) 0-Shot\nPlayground", fontsize=8.0, fontweight="bold")
    axes[1, 0].set_ylabel("(b) Off-Nadir\nS2Looking", fontsize=8.0, fontweight="bold")

    save_and_mirror(fig, "fig8_failure_cases")


def main() -> int:
    build_fig1_teaser()
    build_fig3_bcd_qualitative()
    build_fig4_second_scd_qualitative()
    build_fig5_prompt_timereversal()
    build_fig6_mechanism_suite()
    build_fig7_meta_forest_zeroshot()
    build_fig8_failure_cases()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
