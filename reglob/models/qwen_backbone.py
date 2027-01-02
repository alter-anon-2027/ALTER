"""Qwen3-VL backbone used as a dense bi-temporal change reasoner.

This module loads a Qwen3-VL checkpoint (default: Qwen3-VL-8B-Instruct, whose
language model is Qwen3-8B), removes the text-generation head, and exposes two
functions:

* ``encode_frames``: a batched re-implementation of the Qwen3-VL ViT forward
  pass that also returns intermediate (pre-merge) patch features and the
  DeepStack features. It is numerically identical to the reference
  implementation for equal-size images, but runs all images in one batched
  attention call instead of a Python loop over ``cu_seqlens`` chunks.
* ``reason``: a custom forward pass through the Qwen3-8B decoder layers on an
  arbitrary embedded sequence, with caller-supplied 3-D (t, h, w) rotary
  position ids and a caller-supplied attention mask. No tokens are generated;
  hidden states are returned for dense decoding.

Nothing in this file is task specific.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint


def qwen_patchify(images: Tensor, patch: int = 16, temporal_patch: int = 2, merge: int = 2) -> Tensor:
    """Flatten normalized images exactly like ``Qwen2VLImageProcessorFast``.

    images: (N, C, H, W) already normalized with mean=std=0.5 (range [-1, 1]).
    Returns (N * gh * gw, C * temporal_patch * patch * patch) in merge-block order
    (row blocks, column blocks, intra-block row, intra-block column).
    """
    n, c, h, w = images.shape
    if h % (patch * merge) or w % (patch * merge):
        raise ValueError(f"image size {h}x{w} must be divisible by {patch * merge}")
    gh, gw = h // patch, w // patch
    x = images.unsqueeze(1).expand(n, temporal_patch, c, h, w)
    x = x.reshape(n, 1, temporal_patch, c, gh // merge, merge, patch, gw // merge, merge, patch)
    x = x.permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
    return x.reshape(n * gh * gw, c * temporal_patch * patch * patch)


def merge_order_to_map(tokens: Tensor, gh: int, gw: int, merge: int = 2) -> Tensor:
    """(N, gh*gw, D) tokens in merge-block order -> (N, D, gh, gw) spatial map."""
    n, _, d = tokens.shape
    x = tokens.view(n, gh // merge, gw // merge, merge, merge, d)
    x = x.permute(0, 5, 1, 3, 2, 4)
    return x.reshape(n, d, gh, gw)


def _rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class QwenVLBackbone(nn.Module):
    def __init__(
        self,
        model_path: str,
        vit_taps: Sequence[int] = (8, 16, 24),
        llm_taps: Sequence[int] = (-1,),
        num_llm_layers: Optional[int] = None,
        gradient_checkpointing: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        from transformers import AutoConfig, Qwen3VLForConditionalGeneration

        config = AutoConfig.from_pretrained(model_path)
        full = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path, dtype=dtype, attn_implementation="sdpa", low_cpu_mem_usage=True
        )
        self.config = config
        self.visual = full.model.visual
        self.lm = full.model.language_model
        # The 151,936 x 4,096 input embedding table is only needed to embed the
        # fixed prompt and the language anchors. They are embedded once by the
        # caller through ``embed_text`` and the table is then released.
        self._embed_tokens: Optional[nn.Embedding] = self.lm.embed_tokens
        self.lm.embed_tokens = None
        del full.lm_head
        del full

        layers = len(self.lm.layers)
        self.num_llm_layers = layers if num_llm_layers is None else int(num_llm_layers)
        if not 1 <= self.num_llm_layers <= layers:
            raise ValueError(f"num_llm_layers must be in [1, {layers}]")
        if self.num_llm_layers < layers:
            self.lm.layers = self.lm.layers[: self.num_llm_layers]
        taps = sorted({t if t >= 0 else self.num_llm_layers + t for t in llm_taps})
        if not taps or taps[0] < 0 or taps[-1] >= self.num_llm_layers:
            raise ValueError(f"llm_taps {tuple(llm_taps)} invalid for {self.num_llm_layers} decoder layers")
        self.llm_taps = taps
        self.vit_taps = list(vit_taps)
        self.gradient_checkpointing = gradient_checkpointing
        vcfg = config.vision_config
        self.patch = vcfg.patch_size
        self.merge = vcfg.spatial_merge_size
        self.temporal_patch = vcfg.temporal_patch_size
        self.vit_dim = vcfg.hidden_size
        self.vit_heads = vcfg.num_heads
        self.llm_dim = config.text_config.hidden_size
        self.deepstack_indexes = list(vcfg.deepstack_visual_indexes)
        self._pos_cache: Dict[Tuple[int, int, str], Tuple[Tensor, Tensor, Tensor]] = {}
        for p in self.parameters():
            p.requires_grad_(False)

    # ------------------------------------------------------------------ text
    @torch.no_grad()
    def embed_text(self, tokenizer, texts: Sequence[str]) -> List[Tensor]:
        if self._embed_tokens is None:
            raise RuntimeError("the token embedding table was already released")
        out = []
        dev = self._embed_tokens.weight.device
        for t in texts:
            ids = tokenizer(t, add_special_tokens=False, return_tensors="pt").input_ids[0].to(dev)
            out.append(self._embed_tokens(ids).float().cpu())
        return out

    def release_embedding_table(self) -> None:
        self._embed_tokens = None

    # ---------------------------------------------------------------- vision
    @torch._dynamo.disable
    def _vision_positions(self, gh: int, gw: int, device: torch.device):
        key = (gh, gw, str(device))
        if key not in self._pos_cache:
            grid = torch.tensor([[1, gh, gw]], device=device)
            with torch.no_grad():
                pos = self.visual.fast_pos_embed_interpolate(grid)  # (L, Dv)
                rot = self.visual.rot_pos_emb(grid)  # (L, hd/2)
            emb = torch.cat((rot, rot), dim=-1)
            self._pos_cache[key] = (pos.detach(), emb.cos().float(), emb.sin().float())
        return self._pos_cache[key]

    @staticmethod
    def _vit_block(blk: nn.Module, x: Tensor, cos: Tensor, sin: Tensor, heads: int) -> Tensor:
        n, l, d = x.shape
        h = blk.norm1(x)
        qkv = blk.attn.qkv(h).view(n, l, 3, heads, d // heads)
        q, k, v = qkv.unbind(2)
        qf, kf = q.float(), k.float()
        c, s = cos.unsqueeze(-2), sin.unsqueeze(-2)
        q = (qf * c + _rotate_half(qf) * s).to(v.dtype)
        k = (kf * c + _rotate_half(kf) * s).to(v.dtype)
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        x = x + blk.attn.proj(o.transpose(1, 2).reshape(n, l, d))
        return x + blk.mlp(blk.norm2(x))

    def encode_frames(self, images: Tensor) -> Dict[str, object]:
        """images: (N, 3, H, W) normalized to [-1, 1]."""
        n, _, h, w = images.shape
        gh, gw = h // self.patch, w // self.patch
        dtype = next(self.visual.parameters()).dtype
        patches = qwen_patchify(images.to(dtype), self.patch, self.temporal_patch, self.merge)
        x = self.visual.patch_embed(patches).view(n, gh * gw, self.vit_dim)
        pos, cos, sin = self._vision_positions(gh, gw, images.device)
        x = x + pos.to(x.dtype).unsqueeze(0)
        taps: List[Tensor] = []
        deepstack: List[Tensor] = []
        for idx, blk in enumerate(self.visual.blocks):
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(self._vit_block, blk, x, cos, sin, self.vit_heads, use_reentrant=False)
            else:
                x = self._vit_block(blk, x, cos, sin, self.vit_heads)
            if idx in self.deepstack_indexes:
                merger = self.visual.deepstack_merger_list[self.deepstack_indexes.index(idx)]
                deepstack.append(merger(x.reshape(-1, self.vit_dim)).view(n, -1, self.llm_dim))
            if idx in self.vit_taps:
                taps.append(merge_order_to_map(x, gh, gw, self.merge))
        merged = self.visual.merger(x.reshape(-1, self.vit_dim)).view(n, -1, self.llm_dim)
        return {"tokens": merged, "deepstack": deepstack, "vit_maps": taps, "grid": (gh // self.merge, gw // self.merge)}

    # ------------------------------------------------------------- reasoning
    def reason(
        self,
        embeds: Tensor,
        position_ids: Tensor,
        attention_mask: Optional[Tensor],
        visual_slice: slice,
        deepstack: Optional[List[Tensor]] = None,
        probe_layer: Optional[int | Sequence[int]] = None,
        probe: Optional[Tuple[slice, slice]] = None,
        probe_local_mask: Optional[Tensor] = None,
    ) -> Dict[str, List[Tensor]]:
        """Run the Qwen3-8B decoder layers on an embedded sequence.

        embeds: (B, L, D) ; position_ids: (3, B, L) long ; attention_mask:
        (B or 1, 1, L, L) bool with True meaning "may attend".
        deepstack: list of (B, Lv, D) features added to the visual positions
        after the first ``len(deepstack)`` layers, as in Qwen3-VL.
        probe_layer / probe=(frame1_slice, frame2_slice): additionally return the
        head-averaged cross-temporal attention of the requested layer(s), renormalised
        over the other frame's tokens (or over ``probe_local_mask`` per head when given):
        A21 (frame-2 queries over frame-1 keys) and A12.
        Returns hidden states after each requested tap layer (final norm is
        applied to the last layer only).
        """
        x = embeds
        cos, sin = self.lm.rotary_emb(x, position_ids)
        outs: List[Tensor] = []
        last = self.num_llm_layers - 1
        probe_set = set()
        if probe is not None and probe_layer is not None:
            raw_layers = [probe_layer] if isinstance(probe_layer, int) else list(probe_layer)
            probe_set = {l if l >= 0 else self.num_llm_layers + l for l in raw_layers}
        cross_list: List[Tuple[Tensor, Tensor]] = []
        unckpt = max(0, int(os.environ.get("REGLOB_UNCKPT_LLM_LAYERS", "0")))
        ckpt_until = max(0, self.num_llm_layers - unckpt)
        for idx, layer in enumerate(self.lm.layers):
            if idx in probe_set:
                cross_list.append(self._cross_attention(layer, x, cos, sin, probe[0], probe[1], probe_local_mask))
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled() and idx < ckpt_until:
                x = checkpoint(layer, x, (cos, sin), attention_mask, use_reentrant=False)
            else:
                x = layer(x, position_embeddings=(cos, sin), attention_mask=attention_mask)
            if deepstack is not None and idx < len(deepstack):
                x = torch.cat(
                    [x[:, : visual_slice.start], x[:, visual_slice] + deepstack[idx].to(x.dtype), x[:, visual_slice.stop :]],
                    dim=1,
                )
            if idx in self.llm_taps:
                outs.append(self.lm.norm(x) if idx == last else x)
        res: Dict[str, object] = {"taps": outs}
        if cross_list:
            a21 = sum(c[0] for c in cross_list) / len(cross_list)
            a12 = sum(c[1] for c in cross_list) / len(cross_list)
            res["cross"] = (a21, a12)
        return res

    @staticmethod
    def _cross_attention(
        layer: nn.Module,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        f1: slice,
        f2: slice,
        local_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        att = layer.self_attn
        h = layer.input_layernorm(x)
        shp = (*h.shape[:-1], -1, att.head_dim)
        q = att.q_norm(att.q_proj(h).view(shp)).transpose(1, 2)
        k = att.k_norm(att.k_proj(h).view(shp)).transpose(1, 2)
        c, s = cos.unsqueeze(1), sin.unsqueeze(1)
        q = q * c + _rotate_half(q) * s
        k = k * c + _rotate_half(k) * s
        k = k.repeat_interleave(att.num_key_value_groups, dim=1)
        q1, q2, k1, k2 = q[:, :, f1].float(), q[:, :, f2].float(), k[:, :, f1].float(), k[:, :, f2].float()
        s21 = (q2 @ k1.transpose(-1, -2)) * att.scaling
        s12 = (q1 @ k2.transpose(-1, -2)) * att.scaling
        if local_mask is not None:
            m = local_mask[None, None]
            s21 = s21.masked_fill(~m, float("-inf"))
            s12 = s12.masked_fill(~m, float("-inf"))
        a21 = s21.softmax(-1).mean(1)
        a12 = s12.softmax(-1).mean(1)
        return a21, a12
