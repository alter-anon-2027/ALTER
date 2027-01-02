"""ReGLoB-CD v2: Reasoning-Grounded Language-model Bi-temporal Change Detection.

The two co-registered images are read by a multimodal LLM (Qwen3-VL-8B, whose
language model is Qwen3-8B) as one two-frame visual sequence. No text is
generated. Three tightly coupled components turn the LLM into a dense change
reasoner:

C1  Temporally aligned bi-temporal sequence reasoning (TABR).
    Co-located tokens of the two frames share their (h, w) rotary positions and
    differ only by a temporal phase, and visual tokens attend to each other
    bidirectionally, so every LLM layer performs an order-symmetric,
    position-aware cross-temporal comparison (``position_mode``,
    ``attention_mode``).

C2  Language-anchored hypothesis competition (LHC).
    Learnable change hypotheses and nuisance (pseudo-change) hypotheses,
    initialised from the LLM embeddings of short natural-language
    descriptions, are appended to the sequence. Their final states act as mask
    kernels and the change log-odds of a pixel is
    LSE_{k in change} s_k - LSE_{k in nuisance} s_k, so a visual difference is
    called a change only when a change hypothesis explains it better than every
    nuisance hypothesis (``query_mode``).

C3  Reasoning-to-pixel decoding (RPD).
    LLM states of both frames (1/16), ViT patch features of both frames (1/8)
    and a light Siamese convolutional detail stem (1/2, 1/4) are fused top-down
    into a pixel embedding, followed by a boundary-preserving half-resolution
    refinement (``decoder_mode``).

Every component has a deletion or replacement switch used by the ablations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .lora import apply_lora

CHANGE_ANCHORS: Tuple[str, ...] = (
    "a newly constructed building",
    "a demolished or removed building",
    "an expanded or rebuilt building",
    "new roads or paved ground",
    "vegetation cleared into bare land",
    "new vegetation or farmland",
    "a change of water extent",
    "construction site turning into structures",
)
NUISANCE_ANCHORS: Tuple[str, ...] = (
    "the same unchanged building",
    "unchanged background land cover",
    "seasonal color change of vegetation",
    "different shadows and sun illumination",
    "different sensor color and contrast",
    "slight misalignment of the same objects",
    "parallax of tall objects seen from another angle",
    "haze, cloud or noise in one image",
)
# SECOND label ids 1..6 (torchange / Bi-SRNet order): water, ground, low vegetation, tree, building, playground
SCD_CLASS_ANCHORS: Tuple[str, ...] = (
    "water",
    "non-vegetated ground surface",
    "low vegetation",
    "tree",
    "building",
    "playground or sports field",
)


@dataclass
class ReGLoBConfig:
    model_path: str = "Qwen/Qwen3-VL-8B-Instruct"
    reasoner: str = "qwen"  # qwen | none | transformer
    position_mode: str = "aligned"  # aligned | sequential
    temporal_offset: int = 1
    attention_mode: str = "symmetric"  # symmetric | causal
    query_mode: str = "hypothesis"  # hypothesis | hypothesis_random | change_only | conv
    decoder_mode: str = "full"  # full | no_detail | llm_only | llm_compare (detail paths fused without differences)
    vit_scale: float = 2.0
    vit_taps: Optional[Tuple[int, ...]] = None  # default: the model's DeepStack layers ((8,16,24) for 8B, (5,11,17) for 2B/4B)
    llm_taps: Optional[Tuple[int, ...]] = None  # default: (L//2 - 1, last) -> (17, 35) for the 36-layer Qwen3-8B
    num_llm_layers: Optional[int] = None
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.05
    vit_lora: bool = True
    decoder_dim: int = 256
    prompt: str = "The two images show the same place at two different times. Find every region with a real {target} change, ignoring illumination, season, viewpoint and registration differences."
    target: str = "land-cover"
    task: str = "bcd"  # bcd | scd
    num_semantic_classes: int = 6
    gradient_checkpointing: bool = True
    small_transformer_layers: int = 4
    small_transformer_dim: int = 1024
    # correspondence-aligned decoding (opt-in): the cross-temporal attention of one LLM layer defines a
    # soft correspondence used to align the two dates before every decoder comparison
    corr_align: bool = False
    corr_layer: Optional[int] = None  # default: the first (mid-depth) LLM tap
    corr_radius: int = 3  # local window (tokens) for the displacement field
    corr_source: str = "llm"  # llm: cross-temporal LLM attention | vit: cosine similarity of ViT tokens (control)
    # language-defined multi-benchmark training (opt-in): one natural-language change definition per task.
    # The LLM reasoner receives the definition as its instruction; models without the LLM instead get a
    # learned per-task embedding added to the hypothesis kernels (the fair non-language control).
    task_definitions: Optional[Tuple[str, ...]] = None
    # ALTER v3 architectural switches (all default to False so every v2 checkpoint loads identically):
    #   prompt_first     : place the task instruction BEFORE the visual blocks so all visual tokens attend to it
    #   tok_residual     : LayerNorm-calibrated multi-depth LLM taps (L//3, 2L//3, -1) + gated pre-LLM visual skip
    #   include_final_vit: include the final ViT block in vit_taps + dilated multi-scale context in up4
    #   corr_windowed    : probe (L//3, -1) with per-head local-window softmax and LayerScale-gated alignment
    #   nuisance_routing : partition negative anchors into static vs pseudo-change with discrepancy routing + orth
    prompt_first: bool = False
    tok_residual: bool = False
    include_final_vit: bool = False
    corr_windowed: bool = False
    nuisance_routing: bool = False
    symmetric_small_time: bool = False


def apply_alter_preset(cfg: ReGLoBConfig) -> ReGLoBConfig:
    """Apply the ALTER configuration defaults before explicit CLI --m-* overrides."""
    if cfg.task == "bcd":
        cfg.temporal_offset = 0
    else:
        cfg.temporal_offset = 1
    cfg.corr_align = True
    cfg.corr_radius = 2
    cfg.prompt_first = True
    cfg.tok_residual = True
    cfg.include_final_vit = True
    cfg.corr_windowed = True
    cfg.nuisance_routing = True
    cfg.symmetric_small_time = True
    return cfg


def _gn(c: int) -> nn.GroupNorm:
    g = 32
    while c % g:
        g //= 2
    return nn.GroupNorm(g, c)


class ConvBlock(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: int = 3, stride: int = 1) -> None:
        super().__init__(
            nn.Conv2d(cin, cout, k, stride=stride, padding=k // 2, bias=False),
            _gn(cout),
            nn.GELU(),
        )


class BiFuse(nn.Module):
    """Order-symmetric bi-temporal fusion: [a + b, |a - b|] -> conv.

    With ``compare=False`` the difference branch is removed ([a + b, a + b]): the fused feature then
    carries the joint appearance of both dates but no explicit comparison (mechanism ablation).
    """

    def __init__(self, cin: int, cout: int, compare: bool = True) -> None:
        super().__init__()
        self.compare = compare
        self.block = nn.Sequential(ConvBlock(2 * cin, cout, k=1), ConvBlock(cout, cout))

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        s = a + b
        return self.block(torch.cat([s, (a - b).abs() if self.compare else s], dim=1))


class DetailStem(nn.Module):
    """Light Siamese stem giving 1/2 and 1/4 resolution detail features."""

    def __init__(self) -> None:
        super().__init__()
        self.s2 = nn.Sequential(ConvBlock(3, 32, stride=2), ConvBlock(32, 64))
        self.s4 = nn.Sequential(ConvBlock(64, 128, stride=2), ConvBlock(128, 128))

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        f2 = self.s2(x)
        return f2, self.s4(f2)


class MultiScaleContext(nn.Module):
    """Residual 3x3 + dilated depthwise-separable context block for the 1/4 pixel decoder."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.c1 = ConvBlock(d, d, k=3)
        self.dw_dil = nn.Sequential(
            nn.Conv2d(d, d, 3, padding=2, dilation=2, groups=d, bias=False),
            _gn(d),
            nn.GELU(),
            nn.Conv2d(d, d, 1, bias=False),
            _gn(d),
        )
        self.act = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        h = self.c1(x)
        return self.act(h + self.dw_dil(h))


class SmallReasoner(nn.Module):
    """Trainable transformer replacement for the LLM (parameter-matched to LoRA).

    Visual tokens carry fixed 2-D sine-cosine position embeddings of their (row, column) on the token grid,
    shared by the two dates (the counterpart of the aligned rotary positions of the LLM), plus an optional
    date embedding when ``use_time`` is True; hypothesis tokens carry none.
    """

    def __init__(self, dim_in: int, dim: int, layers: int, use_time: bool = True) -> None:
        super().__init__()
        self.dim = dim
        self.inp = nn.Linear(dim_in, dim)
        layer = nn.TransformerEncoderLayer(dim, nhead=16, dim_feedforward=4 * dim, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers)
        self.out = nn.Linear(dim, dim_in)
        self.time = nn.Parameter(torch.zeros(2, dim)) if use_time else None

    @staticmethod
    def pos2d(gh: int, gw: int, dim: int, device: torch.device) -> Tensor:
        q = dim // 4
        omega = 1.0 / (10000 ** (torch.arange(q, device=device, dtype=torch.float32) / q))
        r = torch.arange(gh, device=device, dtype=torch.float32).repeat_interleave(gw)[:, None] * omega
        c = torch.arange(gw, device=device, dtype=torch.float32).repeat(gh)[:, None] * omega
        return torch.cat([r.sin(), r.cos(), c.sin(), c.cos()], dim=1)  # (gh*gw, dim)

    def forward(self, f1: Tensor, f2: Tensor, queries: Tensor, grid: Optional[Tuple[int, int]] = None) -> Tuple[Tensor, Tensor, Tensor]:
        lv = f1.shape[1]
        pe = 0.0
        if grid is not None:
            pe = self.pos2d(grid[0], grid[1], self.dim, f1.device).to(f1.dtype)
        t0 = self.time[0] if self.time is not None else 0.0
        t1 = self.time[1] if self.time is not None else 0.0
        x = torch.cat([self.inp(f1) + t0 + pe, self.inp(f2) + t1 + pe, self.inp(queries)], dim=1)
        x = self.out(self.enc(x))
        return x[:, :lv], x[:, lv : 2 * lv], x[:, 2 * lv :]


def aligned_fuse(fuse: "BiFuse", a: Tensor, b: Tensor, a_in_b: Tensor, b_in_a: Tensor) -> Tensor:
    """Order-symmetric comparison after alignment: [a + b, (|b - a->b| + |a - b->a|) / 2] -> fuse.block.

    Uses the same parameters as the co-located BiFuse; with an identity correspondence it reduces to it.
    """
    return fuse.block(torch.cat([a + b, 0.5 * ((b - a_in_b).abs() + (a - b_in_a).abs())], dim=1))


def warp(feat: Tensor, disp_tok: Tensor) -> Tensor:
    """Sample ``feat`` (B,C,H,W) at x + d(x); d is a displacement field in token units (B,2,gh,gw) [row, col]."""
    b, _, h, w = feat.shape
    gh, gw = disp_tok.shape[-2:]
    d = F.interpolate(disp_tok.float(), size=(h, w), mode="bilinear", align_corners=False)
    dy, dx = d[:, 0] * (h / gh), d[:, 1] * (w / gw)  # pixels at this resolution
    ys = torch.arange(h, device=feat.device, dtype=torch.float32).view(1, h, 1)
    xs = torch.arange(w, device=feat.device, dtype=torch.float32).view(1, 1, w)
    gy = (2 * (ys + dy) + 1) / h - 1
    gx = (2 * (xs + dx) + 1) / w - 1
    grid = torch.stack([gx, gy], dim=-1)  # sampling grid kept in fp32 (sub-pixel precision)
    out = F.grid_sample(feat.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)
    return out.to(feat.dtype)


class ReGLoBCD(nn.Module):
    def __init__(self, cfg: ReGLoBConfig, tokenizer=None) -> None:
        super().__init__()
        self.cfg = cfg
        allowed = {
            "reasoner": ("qwen", "none", "transformer"), "position_mode": ("aligned", "sequential"),
            "attention_mode": ("symmetric", "causal"), "query_mode": ("hypothesis", "hypothesis_random", "change_only", "conv"),
            "decoder_mode": ("full", "no_detail", "llm_only", "llm_compare"), "task": ("bcd", "scd"),
        }
        for k, v in allowed.items():
            if getattr(cfg, k) not in v:
                raise ValueError(f"{k}={getattr(cfg, k)!r} not in {v}")
        if cfg.corr_source not in ("llm", "vit"):
            raise ValueError(f"corr_source={cfg.corr_source!r} not in ('llm', 'vit')")
        if cfg.corr_align and cfg.decoder_mode == "llm_compare":
            raise ValueError("corr_align requires a differencing decoder")
        if cfg.corr_align and cfg.corr_source == "llm" and cfg.reasoner != "qwen":
            raise ValueError("corr_source='llm' requires reasoner='qwen' (use corr_source='vit' without the LLM)")
        from .qwen_backbone import QwenVLBackbone

        from transformers import AutoConfig

        hf = AutoConfig.from_pretrained(cfg.model_path)
        if cfg.vit_taps is None:
            vt = list(hf.vision_config.deepstack_visual_indexes)
            if cfg.include_final_vit:
                vt.append(hf.vision_config.depth - 1)
            cfg.vit_taps = tuple(vt)
        cfg.vit_taps = tuple(sorted(set(cfg.vit_taps)))  # maps are produced in block order
        if cfg.llm_taps is None:
            n_layers = cfg.num_llm_layers or hf.text_config.num_hidden_layers
            if cfg.tok_residual and n_layers >= 6:
                cfg.llm_taps = (n_layers // 3, (2 * n_layers) // 3, -1)
            else:
                cfg.llm_taps = (n_layers // 2 - 1, -1) if n_layers >= 2 else (-1,)
        if min(cfg.vit_taps) < 0 or max(cfg.vit_taps) >= hf.vision_config.depth:
            raise ValueError(f"vit_taps {cfg.vit_taps} exceed ViT depth {hf.vision_config.depth}")
        self.backbone = QwenVLBackbone(
            cfg.model_path,
            vit_taps=cfg.vit_taps,
            llm_taps=cfg.llm_taps if cfg.reasoner == "qwen" else (-1,),
            num_llm_layers=cfg.num_llm_layers if cfg.reasoner == "qwen" else 1,
            gradient_checkpointing=cfg.gradient_checkpointing,
        )
        bb = self.backbone
        dl, dv, d = bb.llm_dim, bb.vit_dim, cfg.decoder_dim
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(cfg.model_path)

        # ---------------- fixed text pieces and language anchors (C2)
        prompt = cfg.prompt.format(target=cfg.target)
        if cfg.prompt_first:
            prefix = "<|im_start|>user\n" + prompt + "\n"
            suffix = "<|im_end|>\n<|im_start|>assistant\n"
        else:
            prefix = "<|im_start|>user\n"
            suffix = prompt + "<|im_end|>\n<|im_start|>assistant\n"
        texts = [prefix, "<|vision_start|>", "<|vision_end|>", suffix]
        if cfg.task == "scd":
            anchors_c, anchors_n = list(CHANGE_ANCHORS), list(NUISANCE_ANCHORS)
            anchors_s = list(SCD_CLASS_ANCHORS[: cfg.num_semantic_classes])
        else:
            anchors_c, anchors_n, anchors_s = list(CHANGE_ANCHORS), list(NUISANCE_ANCHORS), []
        task_defs = list(cfg.task_definitions or [])
        if cfg.prompt_first:
            task_pieces = ["<|im_start|>user\n" + td + "\n" for td in task_defs]
        else:
            task_pieces = [td + "<|im_end|>\n<|im_start|>assistant\n" for td in task_defs]
        emb = bb.embed_text(tokenizer, texts + anchors_c + anchors_n + anchors_s + task_pieces)
        self.register_buffer("e_prefix", emb[0], persistent=False)
        self.register_buffer("e_vs", emb[1], persistent=False)
        self.register_buffer("e_ve", emb[2], persistent=False)
        self.register_buffer("e_suffix", emb[3], persistent=False)
        n_anchor = len(anchors_c) + len(anchors_n) + len(anchors_s)
        self.num_tasks = len(task_defs)
        buf_key = "e_prefix_t" if cfg.prompt_first else "e_suffix_t"
        for t in range(self.num_tasks):
            self.register_buffer(f"{buf_key}{t}", emb[4 + n_anchor + t], persistent=False)
        emb = emb[: 4 + n_anchor]
        anchor_vecs = torch.stack([e.mean(0) for e in emb[4:]])
        self.n_change, self.n_nuis, self.n_sem = len(anchors_c), len(anchors_n), len(anchors_s)
        if cfg.query_mode == "change_only":
            anchor_vecs = torch.cat([anchor_vecs[: self.n_change], anchor_vecs[self.n_change + self.n_nuis :]])
            self.n_nuis = 0
        if cfg.query_mode in ("hypothesis_random",):
            std = float(anchor_vecs.std())
            anchor_vecs = torch.randn_like(anchor_vecs) * std
        self.queries = nn.Parameter(anchor_vecs.clone())
        self.num_queries = self.queries.shape[0]
        bb.release_embedding_table()

        # ---------------- adapters on the frozen backbone
        self.lora_report: Dict[str, int] = {}
        if cfg.reasoner == "qwen" and cfg.lora_rank > 0:
            self.lora_report.update(
                apply_lora(bb.lm, r"layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$", cfg.lora_rank, cfg.lora_alpha, cfg.lora_dropout)
            )
        if cfg.vit_lora and cfg.lora_rank > 0:
            # DeepStack mergers only feed the LLM; they get adapters only when the LLM reasoner is used
            ds = r"|deepstack_merger_list\.\d+\.linear_fc(1|2)" if cfg.reasoner == "qwen" else ""
            self.lora_report.update(
                apply_lora(bb.visual, r"(blocks\.\d+\.attn\.(qkv|proj)|merger\.linear_fc(1|2)" + ds + r")$", cfg.lora_rank, cfg.lora_alpha, cfg.lora_dropout)
            )
        if cfg.reasoner == "transformer":
            use_time = not (cfg.symmetric_small_time and cfg.temporal_offset == 0)
            self.small = SmallReasoner(dl, cfg.small_transformer_dim, cfg.small_transformer_layers, use_time=use_time)

        # ---------------- reasoning-to-pixel decoder (C3)
        n_llm_taps = len(self.backbone.llm_taps) if cfg.reasoner == "qwen" else 1
        if cfg.tok_residual:
            self.tok_proj = nn.Sequential(nn.LayerNorm(dl), nn.Linear(dl, d))
            if cfg.reasoner in ("qwen", "transformer"):
                self.llm_proj = nn.ModuleList(nn.Sequential(nn.LayerNorm(dl), nn.Linear(dl, d)) for _ in range(n_llm_taps))
                self.llm_gates = nn.Parameter(torch.full((n_llm_taps, d), 0.1))
        else:
            self.llm_proj = nn.ModuleList(nn.Linear(dl, d) for _ in range(n_llm_taps))
        self.llm_fuse = BiFuse(d, d)
        self.aux_head = nn.Conv2d(d, 1, 1) if cfg.task != "scd" else None
        cmp = cfg.decoder_mode != "llm_compare"  # explicit date differences in the detail paths
        if cfg.decoder_mode != "llm_only":
            self.vit_proj = nn.ModuleList(nn.Conv2d(dv, d, 1) for _ in cfg.vit_taps)
            self.vit_fuse = BiFuse(d, d, compare=cmp)
            self.up8 = ConvBlock(d, d)
        if cfg.decoder_mode in ("full", "llm_compare"):
            self.stem = DetailStem()
            self.c4_fuse = BiFuse(128, d, compare=cmp)
            self.c2_fuse = BiFuse(64, 64, compare=cmp)
            self.refine = nn.Sequential(ConvBlock(d // 4 + 64 + 1, 64), ConvBlock(64, 64), nn.Conv2d(64, 1, 1))
            self.reduce_p = nn.Conv2d(d, d // 4, 1)
        self.up4 = MultiScaleContext(d) if cfg.include_final_vit else nn.Sequential(ConvBlock(d, d), ConvBlock(d, d))
        self.query_mlp = nn.Sequential(nn.LayerNorm(dl), nn.Linear(dl, 1024), nn.GELU(), nn.Linear(1024, d))
        self.query_bias = nn.Parameter(torch.zeros(self.num_queries))
        if cfg.corr_align and cfg.corr_source == "vit":
            self.corr_log_tau = nn.Parameter(torch.tensor(math.log(10.0)))
        if cfg.corr_align and cfg.corr_windowed:
            if cfg.decoder_mode != "llm_only":
                self.corr_flow_gate = nn.Parameter(torch.tensor(0.1))
            self.corr_tok_gate = nn.Parameter(torch.tensor(0.1))
        if self.num_tasks and cfg.reasoner != "qwen":
            # one offset per (task, hypothesis): a shift shared by all hypotheses would cancel in the
            # change-vs-nuisance log-sum-exp difference and could not encode a task
            self.task_embed = nn.Embedding(self.num_tasks, self.num_queries * d)
            nn.init.zeros_(self.task_embed.weight)
        if cfg.query_mode == "conv":
            self.conv_head = nn.Conv2d(d, 1, 1)
        if cfg.task == "scd":
            self.sem_fuse = nn.Sequential(ConvBlock(d, d), ConvBlock(d, d))

    # ------------------------------------------------------------------
    def trainable_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def _prefix(self, task: Optional[int]) -> Tensor:
        if self.num_tasks and self.cfg.prompt_first:
            if task is None or not 0 <= int(task) < self.num_tasks:
                raise ValueError(f"task must be in [0, {self.num_tasks}) for a multi-task model, got {task}")
            return getattr(self, f"e_prefix_t{int(task)}")
        return self.e_prefix

    def _suffix(self, task: Optional[int]) -> Tensor:
        if self.num_tasks and not self.cfg.prompt_first:
            if task is None or not 0 <= int(task) < self.num_tasks:
                raise ValueError(f"task must be in [0, {self.num_tasks}) for a multi-task model, got {task}")
            return getattr(self, f"e_suffix_t{int(task)}")
        return self.e_suffix

    def _positions_and_mask(self, gh: int, gw: int, device: torch.device, ls: Optional[int] = None, lp: Optional[int] = None):
        cfg = self.cfg
        lp = self.e_prefix.shape[0] if lp is None else lp
        k = self.num_queries
        ls = self.e_suffix.shape[0] if ls is None else ls
        lvs, lve = self.e_vs.shape[0], self.e_ve.shape[0]
        lv = gh * gw
        rows = torch.arange(gh, device=device).repeat_interleave(gw)
        cols = torch.arange(gw, device=device).repeat(gh)
        t_ids, h_ids, w_ids = [], [], []

        def text(start: int, n: int) -> int:
            r = torch.arange(start, start + n, device=device)
            t_ids.append(r), h_ids.append(r), w_ids.append(r)
            return start + n

        def frame(base: int, toff: int) -> None:
            t_ids.append(torch.full((lv,), base + toff, device=device))
            h_ids.append(base + rows)
            w_ids.append(base + cols)

        span = max(gh, gw)
        nxt = text(0, lp)
        nxt = text(nxt, lvs)
        base1 = nxt
        frame(base1, 0)
        nxt = text(base1 + span, lve)
        if cfg.position_mode == "aligned":
            # second frame shares (h, w) with the first and differs in t only
            text(base1 - lvs + cfg.temporal_offset, lvs)
            frame(base1, cfg.temporal_offset)
            nxt = text(base1 + max(span, cfg.temporal_offset + 1), lve)
        elif cfg.position_mode == "sequential":
            nxt = text(nxt, lvs)
            base2 = nxt
            frame(base2, 0)
            nxt = text(base2 + span, lve)
        else:
            raise ValueError(cfg.position_mode)
        nxt = text(nxt, ls)
        text(nxt, k)
        pos = torch.stack([torch.cat(t_ids), torch.cat(h_ids), torch.cat(w_ids)])  # (3, L)

        # segment layout
        s_vis = lp
        f1 = slice(lp + lvs, lp + lvs + lv)
        f2_start = lp + lvs + lv + lve + lvs
        f2 = slice(f2_start, f2_start + lv)
        e_vis = f2.stop + lve
        L = e_vis + ls + k
        causal = torch.ones(L, L, dtype=torch.bool, device=device).tril()
        if cfg.attention_mode == "causal":
            mask = causal
        elif cfg.attention_mode == "symmetric":
            mask = causal.clone()
            mask[s_vis:e_vis, s_vis:e_vis] = True  # bidirectional among visual tokens
            mask[L - k :, :] = True  # hypotheses read everything, incl. each other
        else:
            raise ValueError(cfg.attention_mode)
        return pos, mask, f1, f2, slice(s_vis, e_vis), L

    def _build_sequence(self, tok1: Tensor, tok2: Tensor, suffix: Optional[Tensor] = None, prefix: Optional[Tensor] = None) -> Tensor:
        b = tok1.shape[0]
        dt = tok1.dtype

        def rep(x: Tensor) -> Tensor:
            return x.to(dt).unsqueeze(0).expand(b, -1, -1)

        q = self.queries.to(dt).unsqueeze(0).expand(b, -1, -1)
        pre = self.e_prefix if prefix is None else prefix
        suf = self.e_suffix if suffix is None else suffix
        return torch.cat([rep(pre), rep(self.e_vs), tok1, rep(self.e_ve), rep(self.e_vs), tok2, rep(self.e_ve), rep(suf), q], dim=1)

    def forward(self, img1: Tensor, img2: Tensor, task: Optional[int] = None) -> Dict[str, Tensor]:
        cfg = self.cfg
        prefix = self._prefix(task)
        suffix = self._suffix(task)
        b, _, H, W = img1.shape
        x = torch.cat([img1, img2], 0)
        xv = x
        if cfg.vit_scale != 1.0:
            xv = F.interpolate(x, scale_factor=cfg.vit_scale, mode="bilinear", align_corners=False)
        vis = self.backbone.encode_frames(xv)
        gh, gw = vis["grid"]
        tokens = vis["tokens"]
        tok1, tok2 = tokens[:b], tokens[b:]

        rr = torch.arange(gh, device=x.device).repeat_interleave(gw).float()
        cc = torch.arange(gw, device=x.device).repeat(gh).float()
        local = ((rr[:, None] - rr[None]).abs() <= cfg.corr_radius) & ((cc[:, None] - cc[None]).abs() <= cfg.corr_radius)

        # ------------------------------------------------ C1 + C2 reasoning
        if cfg.reasoner == "qwen":
            pos, mask, f1s, f2s, vslice, L = self._positions_and_mask(gh, gw, x.device, ls=suffix.shape[0], lp=prefix.shape[0])
            seq = self._build_sequence(tok1, tok2, suffix=suffix, prefix=prefix)
            pos = pos.unsqueeze(1).expand(3, b, L)
            ds = None
            if vis["deepstack"]:
                ds = []
                for feat in vis["deepstack"]:
                    d1, d2 = feat[:b], feat[b:]
                    z1 = torch.zeros(b, self.e_ve.shape[0] + self.e_vs.shape[0], d1.shape[-1], device=d1.device, dtype=d1.dtype)
                    zp = torch.zeros(b, self.e_vs.shape[0], d1.shape[-1], device=d1.device, dtype=d1.dtype)
                    ze = torch.zeros(b, self.e_ve.shape[0], d1.shape[-1], device=d1.device, dtype=d1.dtype)
                    ds.append(torch.cat([zp, d1, z1, d2, ze], dim=1))
            probe_layer = None
            if cfg.corr_align and cfg.corr_source == "llm":
                if cfg.corr_layer is not None:
                    probe_layer = cfg.corr_layer
                elif cfg.corr_windowed and self.backbone.num_llm_layers >= 4:
                    probe_layer = (self.backbone.num_llm_layers // 3, self.backbone.num_llm_layers - 1)
                else:
                    probe_layer = self.backbone.llm_taps[0]
            out = self.backbone.reason(
                seq, pos, mask[None, None], vslice, ds,
                probe_layer=probe_layer,
                probe=(f1s, f2s) if (cfg.corr_align and cfg.corr_source == "llm") else None,
                probe_local_mask=local if (cfg.corr_align and cfg.corr_windowed) else None,
            )
            taps = out["taps"]
            h1 = [t[:, f1s] for t in taps]
            h2 = [t[:, f2s] for t in taps]
            qstate = taps[-1][:, L - self.num_queries :]
        elif cfg.reasoner == "transformer":
            q = self.queries.to(tok1.dtype).unsqueeze(0).expand(b, -1, -1)
            a, c, qq = self.small(tok1.float(), tok2.float(), q.float(), grid=(gh, gw))
            h1, h2, qstate = [a], [c], qq
        else:  # none: no cross-temporal reasoning before decoding
            h1, h2 = [tok1], [tok2]
            qstate = self.queries.unsqueeze(0).expand(b, -1, -1)

        def to_map(t: Tensor) -> Tensor:
            return t.transpose(1, 2).reshape(b, -1, gh, gw)

        if cfg.tok_residual:
            g1 = self.tok_proj(tok1.float())
            g2 = self.tok_proj(tok2.float())
            if cfg.reasoner in ("qwen", "transformer"):
                for idx_t, (proj_t, ha, hb) in enumerate(zip(self.llm_proj, h1, h2)):
                    gate = self.llm_gates[idx_t]
                    g1 = g1 + gate * proj_t(ha.float())
                    g2 = g2 + gate * proj_t(hb.float())
        else:
            g1 = sum(p(h.float()) for p, h in zip(self.llm_proj, h1))
            g2 = sum(p(h.float()) for p, h in zip(self.llm_proj, h2))
        g1, g2 = to_map(g1), to_map(g2)
        d21 = d12 = None
        if cfg.corr_align:
            if cfg.corr_source == "llm":
                a21, a12 = out["cross"]  # (B, N, N): frame-2 queries over frame-1 keys, and the reverse
            else:  # control: correspondence from cosine similarity of the (pre-LLM) ViT tokens
                n1 = F.normalize(tok1.float(), dim=-1)
                n2 = F.normalize(tok2.float(), dim=-1)
                tau = self.corr_log_tau.exp()
                s21 = tau * n2 @ n1.transpose(1, 2)
                s12 = tau * n1 @ n2.transpose(1, 2)
                if cfg.corr_windowed:
                    s21 = s21.masked_fill(~local[None], float("-inf"))
                    s12 = s12.masked_fill(~local[None], float("-inf"))
                a21, a12 = s21.softmax(-1), s12.softmax(-1)
            pos_tok = torch.stack([rr, cc], -1)  # (N, 2)

            def disp(a: Tensor) -> Tensor:
                al = a * local
                al = al / al.sum(-1, keepdim=True).clamp_min(1e-6)
                d = al @ pos_tok - pos_tok  # (B, N, 2) expected displacement, token units
                return d.transpose(1, 2).reshape(b, 2, gh, gw)

            t1, t2 = g1.flatten(2).transpose(1, 2), g2.flatten(2).transpose(1, 2)  # (B, N, d)
            need_flow = cfg.decoder_mode != "llm_only"
            d21 = d12 = None
            if cfg.corr_windowed:
                tok_s = torch.tanh(self.corr_tok_gate)
                w1_raw = (a21 @ t1).transpose(1, 2).reshape_as(g1)
                w1 = g1 + tok_s * (w1_raw - g1)
                if cfg.attention_mode == "causal":
                    w2 = g2
                else:
                    w2_raw = (a12 @ t2).transpose(1, 2).reshape_as(g2)
                    w2 = g2 + tok_s * (w2_raw - g2)
                if need_flow:
                    flow_s = torch.tanh(self.corr_flow_gate)
                    d21 = flow_s * disp(a21)
                    d12 = torch.zeros_like(d21) if cfg.attention_mode == "causal" else flow_s * disp(a12)
            else:
                w1 = (a21 @ t1).transpose(1, 2).reshape_as(g1)  # date-1 content matched by each date-2 token
                if cfg.attention_mode == "causal":
                    # date-1 tokens may not attend to date 2: no date-2 -> date-1 alignment (co-located comparison)
                    w2 = g2
                else:
                    w2 = (a12 @ t2).transpose(1, 2).reshape_as(g2)
                if need_flow:
                    d21 = disp(a21)
                    d12 = torch.zeros_like(d21) if cfg.attention_mode == "causal" else disp(a12)
            c_l = aligned_fuse(self.llm_fuse, g1, g2, w1, w2)
        else:
            c_l = self.llm_fuse(g1, g2)
        aux = self.aux_head(c_l) if self.aux_head is not None else None

        # ------------------------------------------------ C3 decoding
        s8, s4, s2 = (H // 8, W // 8), (H // 4, W // 4), (H // 2, W // 2)
        p = c_l
        sem_parts = [g1, g2]
        if cfg.decoder_mode != "llm_only":
            vmaps = vis["vit_maps"]
            v = [sum(proj(m[i * b : (i + 1) * b].float()) for proj, m in zip(self.vit_proj, vmaps)) for i in range(2)]
            v = [F.interpolate(t, size=s8, mode="bilinear", align_corners=False) for t in v]
            p = F.interpolate(p, size=s8, mode="bilinear", align_corners=False)
            if cfg.corr_align:
                p = self.up8(p + aligned_fuse(self.vit_fuse, v[0], v[1], warp(v[0], d21), warp(v[1], d12)))
            else:
                p = self.up8(p + self.vit_fuse(v[0], v[1]))
            sem_parts = [F.interpolate(g, size=s8, mode="bilinear", align_corners=False) + vv for g, vv in zip(sem_parts, v)]
        p = F.interpolate(p, size=s4, mode="bilinear", align_corners=False)
        if cfg.decoder_mode in ("full", "llm_compare"):
            d2, d4 = self.stem(x.float())
            if cfg.corr_align:
                p = p + aligned_fuse(self.c4_fuse, d4[:b], d4[b:], warp(d4[:b], d21), warp(d4[b:], d12))
            else:
                p = p + self.c4_fuse(d4[:b], d4[b:])
        pix = self.up4(p)

        e = self.query_mlp(qstate.float())  # (B, K, d)
        if self.num_tasks and cfg.reasoner != "qwen":
            e = e + self.task_embed.weight[int(task)].view(1, self.num_queries, -1)
        scores = torch.einsum("bkd,bdhw->bkhw", e, pix) / (pix.shape[1] ** 0.5) + self.query_bias.view(1, -1, 1, 1)
        nc, nn_ = self.n_change, self.n_nuis
        if cfg.query_mode == "conv":
            z = self.conv_head(pix)
        elif nn_ > 0:
            z = torch.logsumexp(scores[:, :nc], 1, keepdim=True) - torch.logsumexp(scores[:, nc : nc + nn_], 1, keepdim=True)
        else:  # change-only ablation: offset so that the initial log-odds is 0, as with competition
            z = torch.logsumexp(scores[:, :nc], 1, keepdim=True) - math.log(nc)
        if cfg.decoder_mode in ("full", "llm_compare"):
            zh = F.interpolate(z, size=s2, mode="bilinear", align_corners=False)
            ph = F.interpolate(self.reduce_p(pix), size=s2, mode="bilinear", align_corners=False)
            c2 = (aligned_fuse(self.c2_fuse, d2[:b], d2[b:], warp(d2[:b], d21), warp(d2[b:], d12)) if cfg.corr_align
                  else self.c2_fuse(d2[:b], d2[b:]))
            zh = zh + self.refine(torch.cat([ph, c2, zh], 1))
            z = zh
        logits = F.interpolate(z, size=(H, W), mode="bilinear", align_corners=False)
        result = {
            "logits": logits,
            "aux_logits": logits if aux is None else F.interpolate(aux, size=(H, W), mode="bilinear", align_corners=False),
            "hypothesis_scores": scores,
        }
        if cfg.nuisance_routing and cfg.query_mode != "conv" and nn_ >= 4:
            # Partition negative anchors into static invariance (first 2) vs active pseudo-changes (remaining 6)
            n_stat = 2
            z_nuis = torch.logsumexp(scores[:, nc + n_stat : nc + nn_], 1, keepdim=True) - torch.logsumexp(scores[:, nc : nc + n_stat], 1, keepdim=True)
            ec = F.normalize(e[:, :nc], dim=-1)
            eye_c = torch.eye(nc, device=e.device)
            orth_c = ((ec @ ec.transpose(-1, -2) - eye_c) * (1.0 - eye_c)).pow(2).sum(dim=(-1, -2)) / max(nc * (nc - 1), 1)
            en = F.normalize(e[:, nc : nc + nn_], dim=-1)
            eye_n = torch.eye(nn_, device=e.device)
            orth_n = ((en @ en.transpose(-1, -2) - eye_n) * (1.0 - eye_n)).pow(2).sum(dim=(-1, -2)) / max(nn_ * (nn_ - 1), 1)
            result["nuisance_logits"] = z_nuis
            result["kernel_orth_loss"] = (orth_c + orth_n).mean()
        if cfg.task == "scd":
            es = e[:, nc + nn_ :]
            sem = []
            for g in sem_parts:
                sp = self.sem_fuse(F.interpolate(g, size=s4, mode="bilinear", align_corners=False))
                s = torch.einsum("bkd,bdhw->bkhw", es, sp) / (sp.shape[1] ** 0.5)
                sem.append(F.interpolate(s, size=(H, W), mode="bilinear", align_corners=False))
            result["sem1"], result["sem2"] = sem
        return result
