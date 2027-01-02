# ALTER: Aligned Language-Model Temporal Reasoning for Change Detection

**Canonical Anonymous Artifact Repository:** https://github.com/alter-anon-2027/ALTER

**Anonymous Reproducibility Artifact — Generation-Free, Order-Symmetric & Time-Reversal-Equivariant Dense Bi-Temporal Reasoning with Multimodal LLMs**

This repository provides the anonymized source code, frozen preset configurations, dataset split manifests, verified 108-run quantitative evaluation ledgers, paired image-bootstrap significance tests, standalone technical report (`ALTER_Technical_Report.pdf`), and pure-CPU algebraic & statistical verification suite (`verify_artifact.py`) for **ALTER** (**A**ligned **L**anguage-model **Te**mporal **R**easoner).

---

## 1. Quickstart: Pure-CPU Verification (`< 15s`)

Run the standalone CPU verification script (requires no GPU and no multi-gigabyte Qwen3-VL checkpoint download):

```bash
python verify_artifact.py
```

`verify_artifact.py` executes four end-to-end verification gates:
1. **Algebraic Proposition 1 & Proposition 2 CPU Verification**: Imports `reglob.models.reglob` (`ReGLoBCD`, `ReGLoBConfig`, `apply_alter_preset`, `CHANGE_ANCHORS`, `NUISANCE_ANCHORS`, `SCD_CLASS_ANCHORS`), runs a lightweight CPU mock-Qwen3 3D M-RoPE + CMRB block-symmetric mask + WMCA (`r=2`) + DR-LHC (`8` change vs. `2+6` static/pseudo-change anchors) + MSBD forward pass in `fp32`, and asserts:
   - Exact swap invariance $\max |f(I_1, I_2) - f(I_2, I_1)| < 10^{-5}$ at $\Delta t = 0$,
   - Directional temporal rotary phase inversion ($+1 \mapsto -1$) and 2D spatial flip equivariance at $\Delta t = 1$,
   - Exact numerical equivalence of $\operatorname{LSE}_{\mathcal{K}_c} S_k - \operatorname{LSE}_{\mathcal{K}_n} S_k$ and conditional $z_{\text{nuis}}$ to categorical marginal posterior log-odds.
2. **108-Run Master Ledger & Meta-Analysis Audit**: Cross-checks `research/ALTER_MASTER_STATS.json`, `research/ALTER_LLM_EFFECT_META.json`, and `research/ALTER_SIGNIFICANCE.json` against all reported three-seed headline metrics and DerSimonian–Laird heterogeneity statistics ($Q = 256.97$, $I^2 = 89.88\%$).
3. **Syntax & Zero-Leak Anonymity Gate**: Byte-compiles every staged `.py` file in memory and scans all repository files and `ALTER_Technical_Report.pdf` to confirm zero de-anonymizing metadata or machine paths.
4. **SHA-256 Integrity Check**: Verifies every tracked file against `SHA256SUMS.txt`.

---

## 2. Architecture Overview

Given co-registered acquisitions $(I_1, I_2) \in [-1, 1]^{H \times W \times 3}$ and a natural-language task specification $P$, **ALTER** predicts dense binary or instruction-conditioned change logits (and per-date semantic transition logits for SCD) in a single generation-free forward pass:

1. **Prompt-Conditioned Time-Aligned Bi-Temporal RoPE (`PC-TABR`)**: Places $P$ ahead of both delimited visual token grids (`[Prompt, B1, B2, Suffix, Q]`) and assigns co-located spatial tokens identical 2D spatial 3D M-RoPE coordinates $(b_1 + (m-1)\Delta t,\ b_1 + r,\ b_1 + c)$ with switchable temporal offset $\Delta t \in \{0, 1\}$.
2. **Cross-Modal Reasoning Block (`CMRB`)**: Replaces lower-triangular causal visual masking with a block-symmetric visual visibility mask and fuses LayerNorm-calibrated multi-depth LLM hidden taps $(\lfloor L/3 \rfloor, \lfloor 2L/3 \rfloor, L-1)$ onto a pre-LLM visual skip via learnable gates (**Proposition 1**).
3. **Windowed Multi-Scale Correspondence Alignment (`WMCA`)**: Extracts $5 \times 5$ Chebyshev-windowed ($r=2$) cross-temporal LLM self-attention to align $1/16$ features and warp finer maps via sub-token displacement flows ($98.80\%$ within-1-token $L_{\text{last}}$ correspondence under $16\,\text{px}$ shift).
4. **Discrepancy-Routed Latent Hypothesis Competition (`DR-LHC`)**: Computes pixel change log-odds (**Proposition 2**) as $\operatorname{LSE}_{\mathcal{K}_c} S_k(x) - \operatorname{LSE}_{\mathcal{K}_n} S_k(x)$ between $K_c = 8$ semantic change anchors and $K_n = 8$ negative anchors ($K_{\text{stat}} = 2$ static + $K_{\text{pse}} = 6$ active pseudo-change anchors), regularized by self-supervised RGB quantile discrepancy routing and within-bank orthogonality.
5. **Multi-Scale Boundary-Preserving Decoder (`MSBD`)**: Fuses WMCA-aligned $1/16$ LLM states, $1/8$ multi-block ViT maps (including the final ViT block), and $1/4$ & $1/2$ Siamese Detail-Stem features with dilated context refinement.

---

## 3. Summary of Verified Results (`research/ALTER_MASTER_STATS.json`)

| Benchmark | Metric | ALTER (8B, 3-seed mean ± SD) | Best External Baseline |
|---|---|---:|---:|
| **LEVIR-CD** | Slide F1 / IoU (%) | **92.10 ± 0.05** / **85.36 ± 0.09** | 90.74 / 83.05 (ChangeMamba) |
| **WHU-CD** | F1 / IoU (%) | **95.31 ± 0.22** / **91.05 ± 0.41** | 94.48 / 89.53 (ChangeMamba) |
| **SYSU-CD** | F1 / IoU (%) | **85.27 ± 0.27** / **74.32 ± 0.41** | 82.62 / 70.39 (Change3D) |
| **CDD** | F1 / IoU (%) | **97.06 ± 0.01** / **94.30 ± 0.02** | 96.85 / 93.89 (ChangeMamba) |
| **S2Looking** | Slide F1 / IoU (%) | **68.65 ± 0.33** / **52.27 ± 0.38** | 61.59 / 44.50 (ChangeMamba) |
| **SECOND SCD** | SeK / $F_{\text{scd}}$ / mIoU (%) | **24.87 ± 0.17** / **65.14 ± 0.18** / **73.78 ± 0.06** | 21.62 / 62.07 / 72.11 (ChangeMamba) |
| **SECOND 7-Prompt** | Seen-6 Mean F1 (%) | **73.64** (8B) / **73.55** (2B) | 63.48 (ALTER-no-LLM control) |
| **Zero-Shot CLCD** | Unseen Cropland F1 (%) | **57.54** (Unified ALTER-2B) | 20.00 (ALTER-no-LLM control) |

---

## 4. Directory Structure

```text
.
├── ALTER_Technical_Report.pdf      # Standalone anonymized proofs, compute ledger, & extended appendices
├── README.md                       # Documentation & reproduction instructions
├── requirements.txt                # Python package dependencies
├── verify_artifact.py              # Pure-CPU algebraic, statistical, syntax, & checksum verifier (<15s)
├── SHA256SUMS.txt                  # SHA-256 checksums for every file in this repository
├── configs/                        # Default and explicit ALTER preset YAML configurations
│   ├── alter_8b_bcd.yaml
│   ├── alter_8b_second_scd.yaml
│   ├── alter_8b_second_7prompt.yaml
│   ├── alter_2b_joint_4bench.yaml
│   ├── alter_nollm_fast.yaml
│   └── default.yaml
├── data/                           # Dataset registry, normalization contract, & frozen split manifests
│   ├── datasets.json
│   ├── normalization_contract.json
│   └── manifests/
├── reglob/                         # Core ALTER / ReGLoB PyTorch implementation
│   ├── models/                     # PC-TABR, CMRB, WMCA, DR-LHC, MSBD, Qwen3-VL backbone, LoRA
│   ├── data/                       # Bi-temporal & semantic change dataset loaders
│   ├── losses.py                   # BCE+Dice, routing, orthogonality, & SCD transition losses
│   ├── metrics.py                  # Confusion matrices, SeK, F_scd, BF1@2px, ECE, Swap ppm
│   ├── baselines.py                # Unified-protocol external baseline wrappers
│   ├── train.py                    # Main BCD & SECOND SCD distributed trainer
│   ├── train_joint.py              # Unified 4-benchmark joint trainer & zero-shot holdout evaluator
│   ├── train_prompt_cd.py          # SECOND 7-prompt & causal time-reversal trainer/evaluator
│   └── analyze.py                  # Sliding-window, symmetry, robustness, & correspondence probes
├── src/metrics/                    # Standalone change-detection & efficiency metric utilities
├── tools/                          # Master ledger aggregation, paired bootstrap, & DerSimonian-Laird meta-analysis
└── research/                       # Verified 108-run master JSON/CSV ledgers & 157 paired bootstrap tests
```

---

## 5. Full GPU Reproduction Instructions

### Environment Setup
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export ALTER_ROOT=.
```

### Dataset Preparation
Prepare standard benchmark splits (`train/`, `val/`, `test/` with `A/`, `B/`, `label/`, or `label1/` & `label2/` for `SECOND`) under `data/processed/<DATASET>` matching the frozen manifests in `data/manifests/` and `data/datasets.json`.

### Training & Evaluation Commands
```bash
# 1. ALTER (8B) Binary Change Detection (e.g., SYSU-CD, 2x 24GB GPUs, effective batch size 8)
torchrun --nproc_per_node=2 -m reglob.train \
  --preset alter --m-model-path Qwen/Qwen3-VL-8B-Instruct \
  --data-root data/processed/SYSU-CD --out runs/alter_sysu_8b_s17 \
  --iters 30000 --batch 4 --lr 4e-5 --lr-decoder 4e-4 --seed 17

# 2. ALTER (8B) Multi-Class Semantic Change Detection on SECOND
torchrun --nproc_per_node=2 -m reglob.train \
  --preset alter --m-model-path Qwen/Qwen3-VL-8B-Instruct --m-task scd \
  --data-root data/processed/SECOND --out runs/alter_second_8b_s17 \
  --iters 30000 --batch 4 --lr 4e-5 --lr-decoder 4e-4 --seed 17

# 3. ALTER (8B) SECOND 7-Prompt Open-Instruction & Causal (T2, T1) Time-Reversal CD
torchrun --nproc_per_node=2 -m reglob.train_prompt_cd \
  --preset alter --m-model-path Qwen/Qwen3-VL-8B-Instruct \
  --data-root data/processed/SECOND --out runs/alter_prompt_second_8b_s17 \
  --iters 24000 --batch 4 --lr 4e-5 --lr-decoder 4e-4 --seed 17

# 4. Unified 4-Benchmark Joint ALTER-2B & Zero-Shot CLCD Cropland Transfer
REGLOB_DATA_ROOT=data/processed torchrun --nproc_per_node=2 -m reglob.train_joint \
  --preset alter --model-path Qwen/Qwen3-VL-2B-Instruct \
  --tasks LEVIR-CD=building,WHU-CD=building,SYSU-CD=landcover,S2Looking=building \
  --holdout CLCD=cropland,CDD=seasonal_objects \
  --out runs/alter_joint_2b_s17 --iters 40000 --batch 4 --lr 5e-5 --lr-decoder 4e-4 --seed 17

# 5. Vision-Only Lightweight Deployment Tier (ALTER-no-LLM, 10.33M trainable, 45.11 ms)
torchrun --nproc_per_node=2 -m reglob.train \
  --preset alter --m-model-path Qwen/Qwen3-VL-2B-Instruct \
  --m-reasoner none --m-corr-source vit \
  --data-root data/processed/WHU-CD --out runs/alter_nollm_whu_s17 \
  --iters 20000 --batch 4 --lr 2e-4 --lr-decoder 4e-4 --seed 17

# 6. Post-hoc 1024x1024 Sliding-Window & fp32 Temporal-Order Symmetry Audit
python -m reglob.analyze slide --ckpt runs/alter_s2looking_8b_s17/best.pt --data-root data/processed/S2Looking --stride 128
python -m reglob.analyze symmetry --ckpt runs/alter_s2looking_8b_s17/best.pt --data-root data/processed/S2Looking
```
