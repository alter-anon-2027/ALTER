"""Minimal, dependency-free LoRA for frozen linear layers.

Kept local (instead of PEFT) so that the exact adapter placement, rank,
scaling, and trainable-parameter count are explicit and auditable.
"""

from __future__ import annotations

import math
import re
from typing import Dict, Iterable

import torch
from torch import Tensor, nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    @property
    def weight(self) -> Tensor:  # used by code that inspects .weight.dtype
        return self.base.weight

    def forward(self, x: Tensor) -> Tensor:
        out = self.base(x)
        ax = self.dropout(x)
        delta = (ax @ self.lora_a.to(ax.dtype).t()) @ self.lora_b.to(ax.dtype).t()
        return out + (delta * self.scaling).to(out.dtype)


def apply_lora(module: nn.Module, pattern: str, rank: int, alpha: float, dropout: float = 0.0) -> Dict[str, int]:
    """Replace every nn.Linear whose qualified name matches ``pattern``."""
    regex = re.compile(pattern)
    replaced: Dict[str, int] = {}
    targets = [(name, m) for name, m in module.named_modules() if isinstance(m, nn.Linear) and regex.search(name)]
    for name, linear in targets:
        parent_name, _, child = name.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        wrapped = LoRALinear(linear, rank, alpha, dropout).to(linear.weight.device)
        setattr(parent, child, wrapped)
        replaced[name] = rank * (linear.in_features + linear.out_features)
    return replaced


def lora_state_dict(module: nn.Module) -> Dict[str, Tensor]:
    return {k: v.detach().cpu() for k, v in module.state_dict().items() if "lora_" in k}


def count_parameters(params: Iterable[nn.Parameter]) -> int:
    return sum(p.numel() for p in params)
