"""Small, dependency-free forward-cost estimators for controlled models."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def estimate_forward_flops(model: nn.Module, *inputs: Tensor) -> int:
    """Estimate multiply-add FLOPs for one forward pass.

    The estimator covers convolution and linear layers used by the controlled
    baselines. Unsupported operations contribute zero and remain visible in
    the metric protocol label.
    """
    total = 0
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def conv_hook(layer: nn.Conv2d, _args: tuple[object, ...], output: object) -> None:
        nonlocal total
        if not isinstance(output, Tensor):
            return
        batch, channels, height, width = output.shape
        kernel = layer.kernel_size[0] * layer.kernel_size[1]
        per_output = kernel * layer.in_channels // layer.groups
        total += 2 * batch * channels * height * width * per_output

    def linear_hook(layer: nn.Linear, args: tuple[object, ...], _output: object) -> None:
        nonlocal total
        if not args or not isinstance(args[0], Tensor):
            return
        batch = args[0].numel() // layer.in_features
        total += 2 * batch * layer.in_features * layer.out_features

    for layer in model.modules():
        if isinstance(layer, nn.Conv2d):
            handles.append(layer.register_forward_hook(conv_hook))
        elif isinstance(layer, nn.Linear):
            handles.append(layer.register_forward_hook(linear_hook))
    try:
        with torch.no_grad():
            model(*inputs)
    finally:
        for handle in handles:
            handle.remove()
    return int(total)
