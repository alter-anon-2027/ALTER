"""Standalone pure-CPU reproducibility & anonymity verifier for ALTER (<15s, no GPU or HF download required)."""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
import types
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def _rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class _Mock3DRotary(nn.Module):
    """Exact 3D M-RoPE rotary embedding partitioning head_dim across (t, h, w) coordinates."""

    def __init__(self, head_dim: int = 16) -> None:
        super().__init__()
        assert head_dim % 2 == 0
        self.head_dim = head_dim
        half = head_dim // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32) / half))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: Tensor, position_ids: Tensor) -> Tuple[Tensor, Tensor]:
        # position_ids: (3, B, L) -> assign 2 rotary pairs to t, 3 to h, 3 to w (for head_dim=16 -> half=8)
        half = self.head_dim // 2
        t_len = max(1, half // 4)
        h_len = (half - t_len) // 2
        w_len = half - t_len - h_len
        t_ang = position_ids[0].float().unsqueeze(-1) * self.inv_freq[:t_len]
        h_ang = position_ids[1].float().unsqueeze(-1) * self.inv_freq[t_len : t_len + h_len]
        w_ang = position_ids[2].float().unsqueeze(-1) * self.inv_freq[t_len + h_len :]
        ang = torch.cat([t_ang, h_ang, w_ang], dim=-1)  # (B, L, half)
        emb = torch.cat([ang, ang], dim=-1)  # (B, L, head_dim)
        return emb.cos(), emb.sin()


class _MockQwenSelfAttn(nn.Module):
    def __init__(self, dim: int = 64, heads: int = 4) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.num_key_value_groups = 1
        self.scaling = self.head_dim ** -0.5
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)

    def forward(self, h: Tensor, position_embeddings: Tuple[Tensor, Tensor], attention_mask: Optional[Tensor]) -> Tensor:
        b, l, d = h.shape
        cos, sin = position_embeddings
        q = self.q_norm(self.q_proj(h).view(b, l, self.heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(h).view(b, l, self.heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(h).view(b, l, self.heads, self.head_dim).transpose(1, 2)
        c, s = cos.unsqueeze(1), sin.unsqueeze(1)
        q = q * c + _rotate_half(q) * s
        k = k * c + _rotate_half(k) * s
        scores = (q @ k.transpose(-1, -2)) * self.scaling
        if attention_mask is not None:
            scores = scores.masked_fill(~attention_mask, float("-inf"))
        attn = scores.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b, l, d)
        return self.o_proj(out)


class _MockSwiGLUMLP(nn.Module):
    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, dim * 2, bias=False)
        self.up_proj = nn.Linear(dim, dim * 2, bias=False)
        self.down_proj = nn.Linear(dim * 2, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _MockDecoderLayer(nn.Module):
    def __init__(self, dim: int = 64, heads: int = 4) -> None:
        super().__init__()
        self.input_layernorm = nn.LayerNorm(dim)
        self.self_attn = _MockQwenSelfAttn(dim, heads)
        self.post_attention_layernorm = nn.LayerNorm(dim)
        self.mlp = _MockSwiGLUMLP(dim)

    def forward(self, x: Tensor, position_embeddings: Tuple[Tensor, Tensor], attention_mask: Optional[Tensor] = None) -> Tensor:
        x = x + self.self_attn(self.input_layernorm(x), position_embeddings, attention_mask)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class _MockViTBlock(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attn.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))


class _MockMerger(nn.Module):
    def __init__(self, vit_dim: int = 32, merge: int = 2, llm_dim: int = 64) -> None:
        super().__init__()
        in_d = vit_dim * merge * merge
        self.linear_fc1 = nn.Linear(in_d, llm_dim)
        self.act = nn.GELU()
        self.linear_fc2 = nn.Linear(llm_dim, llm_dim)

    def forward(self, x: Tensor) -> Tensor:
        # x is flattened (N * gh * gw, vit_dim) in merge-block order -> group every 4 tokens into 1 merged token
        x_g = x.view(-1, self.linear_fc1.in_features)
        return self.linear_fc2(self.act(self.linear_fc1(x_g)))


class _MockTokenizer:
    def __call__(self, text: str, add_special_tokens: bool = False, return_tensors: str = "pt"):
        ids = [((ord(ch) * 131 + idx * 17) % 500) + 4 for idx, ch in enumerate(text[:48] or "x")]
        return types.SimpleNamespace(input_ids=torch.tensor([ids], dtype=torch.long))


def _build_mock_qwen_classes(vit_depth: int = 4, llm_layers: int = 6, vit_dim: int = 32, llm_dim: int = 64):
    from reglob.models.qwen_backbone import QwenVLBackbone

    class MockQwenVLBackbone(nn.Module):
        _cross_attention = staticmethod(QwenVLBackbone._cross_attention)
        _vit_block = staticmethod(QwenVLBackbone._vit_block)
        encode_frames = QwenVLBackbone.encode_frames
        reason = QwenVLBackbone.reason
        embed_text = QwenVLBackbone.embed_text
        release_embedding_table = QwenVLBackbone.release_embedding_table

        def __init__(
            self,
            model_path: str,
            vit_taps: Sequence[int] = (1, 2, 3),
            llm_taps: Sequence[int] = (-1,),
            num_llm_layers: Optional[int] = None,
            gradient_checkpointing: bool = False,
            dtype: torch.dtype = torch.float32,
        ) -> None:
            super().__init__()
            torch.manual_seed(2027)
            self.patch = 8
            self.merge = 2
            self.temporal_patch = 2
            self.vit_dim = vit_dim
            self.vit_heads = 4
            self.llm_dim = llm_dim
            self.deepstack_indexes = [1, 2]
            self.gradient_checkpointing = False
            self.num_llm_layers = llm_layers if num_llm_layers is None else int(num_llm_layers)
            self.llm_taps = sorted({t if t >= 0 else self.num_llm_layers + t for t in llm_taps})
            self.vit_taps = list(vit_taps)
            self._pos_cache = {}
            self._embed_tokens = nn.Embedding(512, llm_dim)

            self.visual = nn.Module()
            self.visual.patch_embed = nn.Linear(3 * self.temporal_patch * self.patch * self.patch, vit_dim)
            self.visual.blocks = nn.ModuleList([_MockViTBlock(vit_dim) for _ in range(vit_depth)])
            self.visual.merger = _MockMerger(vit_dim, self.merge, llm_dim)
            self.visual.deepstack_merger_list = nn.ModuleList([_MockMerger(vit_dim, self.merge, llm_dim) for _ in self.deepstack_indexes])

            self.lm = nn.Module()
            self.lm.rotary_emb = _Mock3DRotary(head_dim=llm_dim // 4)
            self.lm.layers = nn.ModuleList([_MockDecoderLayer(llm_dim, heads=4) for _ in range(self.num_llm_layers)])
            self.lm.norm = nn.LayerNorm(llm_dim)
            for p in self.parameters():
                p.requires_grad_(False)

        def _vision_positions(self, gh: int, gw: int, device: torch.device):
            # Isotropic zero spatial bias in mock ViT so 2D horizontal/vertical spatial equivariance can also be verified exactly
            l = gh * gw
            hd = self.vit_dim // self.vit_heads
            pos = torch.zeros(l, self.vit_dim, device=device)
            cos = torch.ones(l, hd, device=device)
            sin = torch.zeros(l, hd, device=device)
            return pos, cos, sin

    mock_hf_cfg = types.SimpleNamespace(
        vision_config=types.SimpleNamespace(deepstack_visual_indexes=[1, 2], depth=vit_depth, hidden_size=vit_dim, num_heads=4, patch_size=8, spatial_merge_size=2, temporal_patch_size=2),
        text_config=types.SimpleNamespace(num_hidden_layers=llm_layers, hidden_size=llm_dim),
    )
    return MockQwenVLBackbone, mock_hf_cfg


def check_1_propositions_cpu() -> Dict[str, object]:
    MockBB, mock_hf_cfg = _build_mock_qwen_classes()
    # Provide lightweight AutoConfig stub if transformers is not yet loaded, avoiding multi-second cold import under python -B
    had_tf = "transformers" in sys.modules
    orig_tf = sys.modules.get("transformers")
    stub_tf = types.ModuleType("transformers")
    stub_tf.AutoConfig = types.SimpleNamespace(from_pretrained=lambda *a, **kw: mock_hf_cfg)
    stub_tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **kw: _MockTokenizer())
    sys.modules["transformers"] = stub_tf

    import reglob.models.qwen_backbone as qb
    from reglob.models.reglob import (
        CHANGE_ANCHORS,
        NUISANCE_ANCHORS,
        ReGLoBCD,
        ReGLoBConfig,
        SCD_CLASS_ANCHORS,
        apply_alter_preset,
    )

    assert len(CHANGE_ANCHORS) == 8, f"Expected 8 CHANGE_ANCHORS, got {len(CHANGE_ANCHORS)}"
    assert len(NUISANCE_ANCHORS) == 8, f"Expected 8 NUISANCE_ANCHORS (2 static + 6 pseudo), got {len(NUISANCE_ANCHORS)}"
    assert len(SCD_CLASS_ANCHORS) == 6, f"Expected 6 SCD_CLASS_ANCHORS, got {len(SCD_CLASS_ANCHORS)}"

    orig_bb = qb.QwenVLBackbone
    qb.QwenVLBackbone = MockBB
    try:
        # 1a. Proposition 1 (Delta_t = 0): exact swap invariance f(I1, I2) == f(I2, I1)
        cfg0 = apply_alter_preset(
            ReGLoBConfig(
                model_path="mock-qwen3-vl",
                task="bcd",
                decoder_dim=32,
                vit_scale=1.0,
                lora_rank=4,
                gradient_checkpointing=False,
            )
        )
        assert cfg0.temporal_offset == 0 and cfg0.prompt_first and cfg0.corr_windowed and cfg0.corr_radius == 2 and cfg0.nuisance_routing
        torch.manual_seed(42)
        model0 = ReGLoBCD(cfg0, tokenizer=_MockTokenizer()).float().eval()
        i1 = torch.randn(1, 3, 64, 64, dtype=torch.float32)
        i2 = torch.randn(1, 3, 64, 64, dtype=torch.float32)
        with torch.no_grad():
            out12 = model0(i1, i2)
            out21 = model0(i2, i1)
        swap_max_diff = float((out12["logits"] - out21["logits"]).abs().max().item())
        assert swap_max_diff < 1e-5, f"Proposition 1 (Delta_t=0) violated: max|f(I1,I2)-f(I2,I1)| = {swap_max_diff}"

        # 1b. Proposition 1 (Delta_t = 1): directional temporal rotary phase inversion (+1 -> -1) & spatial equivariance
        cfg1 = apply_alter_preset(
            ReGLoBConfig(
                model_path="mock-qwen3-vl",
                task="bcd",
                decoder_dim=32,
                vit_scale=1.0,
                lora_rank=4,
                gradient_checkpointing=False,
            )
        )
        cfg1.temporal_offset = 1
        torch.manual_seed(42)
        model1 = ReGLoBCD(cfg1, tokenizer=_MockTokenizer()).float().eval()
        pos, mask, f1s, f2s, _, _ = model1._positions_and_mask(4, 4, torch.device("cpu"))
        dt_vec = (pos[0, f2s] - pos[0, f1s]).tolist()
        dh_vec = (pos[1, f2s] - pos[1, f1s]).tolist()
        dw_vec = (pos[2, f2s] - pos[2, f1s]).tolist()
        assert all(v == 1 for v in dt_vec), f"Expected +1 temporal phase offset at Delta_t=1, got {dt_vec[:4]}"
        assert all(v == 0 for v in dh_vec) and all(v == 0 for v in dw_vec), "Spatial M-RoPE coordinates must stay co-aligned at Delta_t=1"
        with torch.no_grad():
            d1_12 = model1(i1, i2)["logits"]
            d1_21 = model1(i2, i1)["logits"]
        directional_asymmetry = float((d1_12 - d1_21).abs().max().item())
        assert directional_asymmetry > 1e-4, f"Expected non-zero directional sensitivity at Delta_t=1, got {directional_asymmetry}"

        # Verify 2D spatial translation/permutation equivariance of the PC-TABR + WMCA token geometry
        pos0, mask0, f1_0, f2_0, _, _ = model0._positions_and_mask(4, 4, torch.device("cpu"))
        assert torch.equal(pos0[:, f1_0], pos0[:, f2_0]), "At Delta_t=0, frame-1 and frame-2 3D M-RoPE tensors must be identical"
        # Conjugating mask0 by B1<->B2 block swap leaves mask0 strictly unchanged
        l_b = (f2_0.start - f1_0.start)
        perm = torch.arange(mask0.shape[0])
        b1_idx = torch.arange(f1_0.start - model0.e_vs.shape[0], f1_0.start - model0.e_vs.shape[0] + l_b)
        b2_idx = b1_idx + l_b
        perm[b1_idx] = b2_idx
        perm[b2_idx] = b1_idx
        assert torch.equal(mask0[perm][:, perm], mask0), "CMRB block-symmetric mask failed Pi_swap conjugation symmetry"

        # 1c. Proposition 2 (DR-LHC): exact equivalence of LSE_c - LSE_n and conditional z_nuis to categorical posterior log-odds
        scores = out12["hypothesis_scores"]  # (1, 16, H/4, W/4)
        assert scores.shape[1] == 16
        probs = scores.softmax(dim=1)
        p_chg = probs[:, :8].sum(dim=1, keepdim=True)
        p_non = probs[:, 8:16].sum(dim=1, keepdim=True)
        exact_log_odds = torch.log(p_chg / p_non)
        lse_diff = torch.logsumexp(scores[:, :8], dim=1, keepdim=True) - torch.logsumexp(scores[:, 8:16], dim=1, keepdim=True)
        prop2_llr_err = float((exact_log_odds - lse_diff).abs().max().item())
        assert prop2_llr_err < 1e-5, f"Proposition 2 LLR mismatch: {prop2_llr_err}"

        p_stat_cond = probs[:, 8:10].sum(dim=1, keepdim=True) / p_non
        p_pse_cond = probs[:, 10:16].sum(dim=1, keepdim=True) / p_non
        exact_nuis_log_odds = torch.log(p_pse_cond / p_stat_cond)
        prop2_nuis_err = float((exact_nuis_log_odds - out12["nuisance_logits"]).abs().max().item())
        assert prop2_nuis_err < 1e-5, f"Proposition 2 conditional nuisance log-odds mismatch: {prop2_nuis_err}"
    finally:
        qb.QwenVLBackbone = orig_bb
        if had_tf and orig_tf is not None:
            sys.modules["transformers"] = orig_tf
        else:
            sys.modules.pop("transformers", None)

    return {
        "anchors_count": len(CHANGE_ANCHORS) + len(NUISANCE_ANCHORS) + len(SCD_CLASS_ANCHORS),
        "delta_t0_swap_max_abs_diff": swap_max_diff,
        "delta_t1_directional_max_abs_diff": directional_asymmetry,
        "prop2_llr_max_abs_err": prop2_llr_err,
        "prop2_nuis_max_abs_err": prop2_nuis_err,
    }


def check_2_master_ledger() -> Dict[str, object]:
    ms = json.loads((ROOT / "research" / "ALTER_MASTER_STATS.json").read_text(encoding="utf-8"))
    meta = json.loads((ROOT / "research" / "ALTER_LLM_EFFECT_META.json").read_text(encoding="utf-8"))
    sig = json.loads((ROOT / "research" / "ALTER_SIGNIFICANCE.json").read_text(encoding="utf-8"))

    expected_bcd = {
        "LEVIR-CD": ("slide_f1", 92.10, 0.05),
        "WHU-CD": ("f1", 95.31, 0.22),
        "SYSU-CD": ("f1", 85.27, 0.27),
        "CDD": ("f1", 97.06, 0.01),
        "S2Looking": ("slide_f1", 68.65, 0.33),
    }
    verified_headlines = {}
    for ds, (metric_key, exp_mean, exp_sd) in expected_bcd.items():
        st = ms["bcd_benchmarks"][ds]["alter_8b"]["stats"][metric_key]
        assert st["n"] == 3, f"{ds} expected 3 seeds, got {st['n']}"
        assert round(st["mean"], 2) == exp_mean, f"{ds} {metric_key} mean mismatch: {st['mean']} vs {exp_mean}"
        assert round(st["std"], 2) == exp_sd, f"{ds} {metric_key} std mismatch: {st['std']} vs {exp_sd}"
        verified_headlines[ds] = f"{st['mean']:.2f}+-{st['std']:.2f}"

    sek = ms["second_scd"]["alter_8b"]["stats"]["sek"]
    assert round(sek["mean"], 2) == 24.87 and round(sek["std"], 2) == 0.17, f"SECOND SeK mismatch: {sek}"
    verified_headlines["SECOND_SeK"] = f"{sek['mean']:.2f}+-{sek['std']:.2f}"

    clcd_f1 = 100.0 * float(ms["joint_unified"]["alter_joint_2b_s17"]["per_dataset"]["CLCD"]["f1"])
    assert round(clcd_f1, 2) == 57.54, f"Zero-shot CLCD F1 mismatch: {clcd_f1}"
    verified_headlines["CLCD_zero_shot_F1"] = round(clcd_f1, 2)

    comb = meta["combined"]
    assert comb["n_pairs"] == 27 and comb["n_positive"] == 13
    assert round(comb["cochran_q"], 2) == 256.97, f"Cochran Q mismatch: {comb['cochran_q']}"
    assert round(comb["higgins_i2_pct"], 2) == 89.88, f"I^2 mismatch: {comb['higgins_i2_pct']}"
    assert len(sig) == 157, f"Expected 157 paired bootstrap significance entries, got {len(sig)}"

    return {
        "headlines": verified_headlines,
        "meta_q": round(comb["cochran_q"], 2),
        "meta_i2_pct": round(comb["higgins_i2_pct"], 2),
        "bootstrap_tests": len(sig),
    }


def check_3_syntax_and_anonymity() -> Dict[str, object]:
    py_files = sorted(p for p in ROOT.rglob("*.py") if ".git" not in p.parts and "__pycache__" not in p.parts)
    for pf in py_files:
        compile(pf.read_bytes(), str(pf), "exec")

    pdf_path = ROOT / "ALTER_Technical_Report.pdf"
    assert pdf_path.is_file() and pdf_path.stat().st_size > 50_000, "Missing or empty ALTER_Technical_Report.pdf"

    path_rx = re.compile(
        r"(?:[a-z]:[/\\]users[/\\]|/(?:Users|home)/[a-z0-9_.-]+/|users\.noreply\.github\.com)",
        re.I,
    )

    def _scan_text(text: str, label: str) -> None:
        mp = path_rx.search(text)
        assert mp is None, f"Host user path {mp.group(0)!r} found in {label}"

    scanned_files = 0
    for f in sorted(ROOT.rglob("*")):
        if not f.is_file() or ".git" in f.parts or "__pycache__" in f.parts:
            continue
        rel = f.relative_to(ROOT).as_posix()
        _scan_text(rel, f"filename:{rel}")
        if f.suffix.lower() == ".pdf":
            raw_pdf = f.read_bytes()
            for banner in (b"PTEX.Fullbanner", b"MiKTeX", b"TeX Live"):
                assert banner not in raw_pdf, f"Residual TeX banner {banner.decode('ascii')} in {rel}"
            try:
                import pymupdf as fitz

                with fitz.open(str(f)) as doc:
                    meta = doc.metadata or {}
                    for mk, mv in meta.items():
                        if mk not in ("format", "encryption"):
                            assert not (mv and str(mv).strip()), f"Non-empty PDF metadata {mk} in {rel}"
                    txt_parts = []
                    for pg in doc:
                        txt_parts.append(pg.get_text("text"))
                        for lnk in pg.get_links():
                            uri = lnk.get("uri", "")
                            if uri:
                                _scan_text(uri, f"{rel}:uri")
                    txt = "\n".join(txt_parts)
            except ImportError:
                txt = raw_pdf.decode("latin1", errors="ignore")
        else:
            txt = f.read_bytes().decode("utf-8", errors="ignore")
        _scan_text(txt, rel)
        scanned_files += 1

    return {"py_compiled": len(py_files), "files_scanned": scanned_files, "pdf_bytes": pdf_path.stat().st_size}


def check_4_sha256sums() -> Dict[str, object]:
    sha_file = ROOT / "SHA256SUMS.txt"
    if not sha_file.is_file():
        return {"verified_entries": 0, "status": "skipped_missing"}
    lines = [ln.strip() for ln in sha_file.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    verified = 0
    for ln in lines:
        parts = ln.split("  ", 1)
        if len(parts) != 2:
            continue
        exp_hash, rel_path = parts
        target = ROOT / rel_path
        assert target.is_file(), f"SHA256SUMS entry missing on disk: {rel_path}"
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual == exp_hash, f"SHA-256 mismatch for {rel_path}: expected {exp_hash}, got {actual}"
        verified += 1
    return {"verified_entries": verified}


def main() -> int:
    t0 = time.perf_counter()
    c1 = check_1_propositions_cpu()
    c2 = check_2_master_ledger()
    c3 = check_3_syntax_and_anonymity()
    c4 = check_4_sha256sums()
    elapsed = round(time.perf_counter() - t0, 3)
    report = {
        "artifact": "ALTER-Anonymous-Artifact",
        "elapsed_seconds": elapsed,
        "check_1_propositions_cpu": c1,
        "check_2_master_ledger": c2,
        "check_3_syntax_and_anonymity": c3,
        "check_4_sha256sums": c4,
        "status": "ALL_CHECKS_PASSED",
    }
    print(json.dumps(report, indent=2))
    print("ALL_CHECKS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
