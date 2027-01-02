"""External change-detection frameworks, built from their official code.

The official repositories are cloned (fixed commits recorded in
research/V2_BASELINE_SOURCES.md) under $REGLOB_BASELINES_SRC (default
./third_party/baselines_src). Model definitions are imported
unchanged; this file only adapts the output to a single change logit (and
6-class foreground semantic logits for SCD baselines) so that the baselines
run under the exact same data splits, augmentation, leak-free validation
selection, and metric code as ALTER ("reproduced under the unified protocol").
"""

from __future__ import annotations

import importlib
import os
import sys
from types import SimpleNamespace
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from torch import Tensor, nn

ROOT = os.environ.get("REGLOB_BASELINES_SRC", "./third_party/baselines_src")

VSSM_SMALL_KWARGS: Dict[str, Any] = dict(
    patch_size=4,
    in_chans=3,
    num_classes=1000,
    depths=[2, 2, 15, 2],
    dims=96,
    ssm_d_state=1,
    ssm_ratio=2.0,
    ssm_rank_ratio=2.0,
    ssm_dt_rank="auto",
    ssm_act_layer="silu",
    ssm_conv=3,
    ssm_conv_bias=False,
    ssm_drop_rate=0.0,
    ssm_init="v0",
    forward_type="v3noz",
    mlp_ratio=4.0,
    mlp_act_layer="gelu",
    mlp_drop_rate=0.0,
    drop_path_rate=0.3,
    patch_norm=True,
    norm_layer="ln",
    downsample_version="v3",
    patchembed_version="v2",
    gmlp=False,
    use_checkpoint=False,
)


def _compat_shims() -> None:
    # BIT/ChangeFormer import torchvision.models.utils, removed in torchvision >= 0.13
    import types

    if "torchvision.models.utils" not in sys.modules:
        shim = types.ModuleType("torchvision.models.utils")
        shim.load_state_dict_from_url = torch.hub.load_state_dict_from_url
        sys.modules["torchvision.models.utils"] = shim


def _import_from(repo: str, module: str):
    _compat_shims()
    path = os.path.join(ROOT, repo)
    # each repo uses top-level package names such as ``models`` / ``model`` / ``eval_func``; isolate them
    prefixes = ("models", "model", "eval_func", "changedetection")
    for k in [
        k
        for k in list(sys.modules)
        if any(k == p or k.startswith(p + ".") for p in prefixes)
    ]:
        del sys.modules[k]
    sys.path.insert(0, path)
    try:
        return importlib.import_module(module)
    finally:
        sys.path.remove(path)


class TwoClassWrapper(nn.Module):
    """Wrap a network returning 2-class logits (or a list whose last item is the final map)."""

    def __init__(self, net: nn.Module, kind: str) -> None:
        super().__init__()
        self.net = net
        self.kind = kind

    def forward(self, img1: Tensor, img2: Tensor) -> Dict[str, Tensor]:
        out = self.net(img1, img2)
        if isinstance(out, (list, tuple)):
            out = out[-1]
        if self.kind == "prob":
            p = out.float().clamp(1e-6, 1 - 1e-6)
            z = torch.log(p) - torch.log1p(-p)
        elif out.shape[1] == 2:
            z = out[:, 1:2] - out[:, 0:1]
        else:
            z = out
        if z.shape[-2:] != img1.shape[-2:]:
            z = F.interpolate(z, size=img1.shape[-2:], mode="bilinear", align_corners=False)
        return {"logits": z, "aux_logits": z}


class ChangeViTLogit(nn.Module):
    """ChangeViT with the final sigmoid removed (the official loss is BCE+Dice on the same map)."""

    def __init__(self, model_type: str = "small") -> None:
        super().__init__()
        cwd = os.getcwd()
        os.chdir(os.path.join(ROOT, "ChangeViT"))  # its encoder loads checkpoint/<file> relative to the repo
        try:
            mod = _import_from("ChangeViT", "model.trainer")
            self.net = mod.Trainer(model_type)
        finally:
            os.chdir(cwd)
        dec = self.net.decoder

        def forward_logits(fx, fy, _d=dec):
            c2x, c3x, c4x = fx[:-1]
            c2y, c3y, c4y = fy[:-1]
            c5x, c5y = _d.structure_enhance(fx, fy)
            c2 = _d.difference_modeling(c2x, c2y, _d.mlp[0])
            c3 = _d.difference_modeling(c3x, c3y, _d.mlp[1])
            c4 = _d.difference_modeling(c4x, c4y, _d.mlp[2])
            c5 = _d.difference_modeling(c5x, c5y, _d.mlp[3])
            c4f = c4 + _d.up_c5(c5)
            c3f = c3 + _d.up_c4(c4f)
            c2f = c2 + _d.up_c3(c3f)
            return _d.classfier(c2f)

        dec.forward = forward_logits
        self.register_buffer("_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, img1: Tensor, img2: Tensor) -> Dict[str, Tensor]:
        # ChangeViT expects ImageNet-normalized inputs; ours are in [-1, 1]
        mean = self._mean.to(dtype=img1.dtype)
        std = self._std.to(dtype=img1.dtype)
        a = ((img1 + 1) / 2 - mean) / std
        b = ((img2 + 1) / 2 - mean) / std
        z = self.net(a, b)
        if z.shape[-2:] != img1.shape[-2:]:
            z = F.interpolate(z, size=img1.shape[-2:], mode="bilinear", align_corners=False)
        return {"logits": z, "aux_logits": z}


class Change3DWrapper(nn.Module):
    """CVPR 2025 Highlight Change3D (X3D-L video encoder + learnable perception frames).

    Official inputs use DEFAULT_MEAN=[0.5]*6, DEFAULT_STD=[0.5]*6 on RGB [0, 1],
    which is identical to our [-1, 1] tensor encoding. Final sigmoid is disabled so
    BCEWithLogitsLoss + Dice operates directly on raw logits under bf16 autocast.
    """

    def __init__(self, semantic: bool = False, num_sem_classes: int = 6) -> None:
        super().__init__()
        self.semantic = semantic
        pretrained_path = os.path.join(ROOT, "pretrained", "X3D_L.pyth")
        if not os.path.isfile(pretrained_path):
            raise FileNotFoundError(f"Missing Change3D pretrained X3D-L checkpoint: {pretrained_path}")
        mod = _import_from("Change3D", "model.trainer")
        if semantic:
            args = SimpleNamespace(
                dataset="SECOND",
                num_perception_frame=3,
                num_class=num_sem_classes,
                in_height=256,
                in_width=256,
                pretrained=pretrained_path,
            )
            self.net = mod.Trainer(args)
            self.net.decoder_change.has_sigmoid = False
        else:
            args = SimpleNamespace(
                dataset="LEVIR-CD",
                num_perception_frame=1,
                num_class=1,
                in_height=256,
                in_width=256,
                pretrained=pretrained_path,
            )
            self.net = mod.Trainer(args)
            self.net.decoder.has_sigmoid = False
        # Explicitly verify strict pretrained X3D-L load (Trainer.__init__ swallows load exceptions)
        sd = torch.load(pretrained_path, map_location="cpu")["model_state"]
        self.net.encoder.x3d.load_state_dict(sd, strict=True)

    def _encode_frames(self, x: Tensor, y: Tensor) -> List[List[Tensor]]:
        enc = self.net.encoder
        pf = enc.perception_frames
        if pf.shape[-2:] != x.shape[-2:]:
            # Interpolate spatial dimensions (H, W) of perception frames when evaluated on >256x256 full tiles
            _, c, t, hp, wp = pf.shape
            pf_2d = pf.reshape(c * t, 1, hp, wp)
            pf_2d = F.interpolate(pf_2d, size=x.shape[-2:], mode="bilinear", align_corners=False)
            pf = pf_2d.reshape(1, c, t, x.shape[-2], x.shape[-1])
        expand_pf = pf.expand(x.shape[0], -1, -1, -1, -1)
        frames = torch.cat([x.unsqueeze(2), expand_pf, y.unsqueeze(2)], dim=2)
        return enc.base_forward(frames, output_final=False)

    def forward(self, img1: Tensor, img2: Tensor) -> Dict[str, Tensor]:
        features = self._encode_frames(img1, img2)
        hw = img1.shape[-2:]
        if not self.semantic:
            feat_chg = [f[0] for f in features]
            z = self.net.decoder(feat_chg)
            if z.shape[-2:] != hw:
                z = F.interpolate(z, size=hw, mode="bilinear", align_corners=False)
            return {"logits": z, "aux_logits": z}
        feat_pre = [f[0] for f in features]
        feat_chg = [f[1] for f in features]
        feat_post = [f[2] for f in features]
        s1 = self.net.decoder_pre(feat_pre)
        z = self.net.decoder_change(feat_chg)
        s2 = self.net.decoder_post(feat_post)
        if z.shape[-2:] != hw:
            z = F.interpolate(z, size=hw, mode="bilinear", align_corners=False)
        if s1.shape[-2:] != hw:
            s1 = F.interpolate(s1, size=hw, mode="bilinear", align_corners=False)
            s2 = F.interpolate(s2, size=hw, mode="bilinear", align_corners=False)
        return {"logits": z, "sem1": s1, "sem2": s2}


class ChangeMambaWrapper(nn.Module):
    """IEEE TGRS 2024 ChangeMamba (MambaBCD-Small / MambaSCD-Small on VMamba-Small).

    Official normalization uses ImageNet RGB mean/std (imutils.py: [123.675, 116.28, 103.53],
    [58.395, 57.12, 57.375]). Official pretrained VMamba-Small weights are verified explicitly.
    """

    def __init__(self, semantic: bool = False, num_sem_classes: int = 6) -> None:
        super().__init__()
        self.semantic = semantic
        pretrained_path = os.path.join(ROOT, "pretrained", "vssm_small_0229_ckpt_epoch_222.pth")
        if not os.path.isfile(pretrained_path):
            raise FileNotFoundError(f"Missing VMamba-Small pretrained checkpoint: {pretrained_path}")
        ck_mod = _import_from("ChangeMamba", "changedetection.checkpoints")
        if semantic:
            mod = _import_from("ChangeMamba", "changedetection.models.ChangeMambaSCD")
            self.net = mod.ChangeMambaSCD(
                output_cd=2,
                output_clf=num_sem_classes,
                pretrained=None,
                **VSSM_SMALL_KWARGS,
            )
        else:
            mod = _import_from("ChangeMamba", "changedetection.models.ChangeMambaBCD")
            self.net = mod.ChangeMambaBCD(
                pretrained=None,
                **VSSM_SMALL_KWARGS,
            )
        # Explicitly verify pretrained VMamba-Small backbone load (Backbone_VSSM swallows load exceptions)
        load_info = ck_mod.load_encoder_pretrained_weights(self.net.encoder, pretrained_path)
        n_loaded = int(load_info.get("loaded_keys", 0)) if isinstance(load_info, dict) else int(getattr(load_info, "loaded_keys", 0))
        mismatched = load_info.get("mismatched_keys", []) if isinstance(load_info, dict) else getattr(load_info, "mismatched_keys", [])
        if n_loaded < 100 or mismatched:
            raise RuntimeError(f"VMamba-Small pretrained load check failed (loaded={n_loaded}, mismatched={mismatched}): {load_info}")
        self.register_buffer("_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, img1: Tensor, img2: Tensor) -> Dict[str, Tensor]:
        mean = self._mean.to(dtype=img1.dtype)
        std = self._std.to(dtype=img1.dtype)
        a = ((img1 + 1) / 2 - mean) / std
        b = ((img2 + 1) / 2 - mean) / std
        hw = img1.shape[-2:]
        if not self.semantic:
            out = self.net(a, b)
            z = out[:, 1:2] - out[:, 0:1]
            if z.shape[-2:] != hw:
                z = F.interpolate(z, size=hw, mode="bilinear", align_corners=False)
            return {"logits": z, "aux_logits": z}
        out_cd, out_t1, out_t2 = self.net(a, b)
        z = out_cd[:, 1:2] - out_cd[:, 0:1]
        if z.shape[-2:] != hw:
            z = F.interpolate(z, size=hw, mode="bilinear", align_corners=False)
        if out_t1.shape[-2:] != hw:
            out_t1 = F.interpolate(out_t1, size=hw, mode="bilinear", align_corners=False)
            out_t2 = F.interpolate(out_t2, size=hw, mode="bilinear", align_corners=False)
        return {"logits": z, "sem1": out_t1, "sem2": out_t2}


def build_baseline(name: str) -> nn.Module:
    os.environ.setdefault("TORCH_HOME", "torch_home")
    if name == "bit":
        mod = _import_from("BIT_CD", "models.networks")
        net = mod.define_G(SimpleNamespace(net_G="base_transformer_pos_s4_dd8"), gpu_ids=[])
        return TwoClassWrapper(net, "logits")
    if name == "bit_pretrained":
        mod = _import_from("BIT_CD", "models.networks")
        net = mod.define_G(SimpleNamespace(net_G="base_transformer_pos_s4_dd8"), gpu_ids=[])
        # Upstream BIT_CD define_G -> init_net overwrites models.resnet18(pretrained=True) with N(0, 0.02);
        # restore the paper-specified ImageNet-pretrained ResNet-18 backbone weights.
        net.resnet = mod.models.resnet18(pretrained=True, replace_stride_with_dilation=[False, True, True])
        return TwoClassWrapper(net, "logits")
    if name == "changeformer":
        mod = _import_from("ChangeFormer", "models.networks")
        net = mod.define_G(SimpleNamespace(net_G="ChangeFormerV6", embed_dim=256), gpu_ids=[])
        return TwoClassWrapper(net, "logits")
    if name == "fc_siam_diff":
        mod = _import_from("ChangeFormer", "models.networks")
        net = mod.define_G(SimpleNamespace(net_G="SiamUnet_diff"), gpu_ids=[])
        return TwoClassWrapper(net, "logits")
    if name == "snunet":
        mod = _import_from("Siam-NestedUNet", "models.Models")
        return TwoClassWrapper(mod.SNUNet_ECAM(3, 2), "logits")
    if name == "changevit_s":
        return ChangeViTLogit("small")
    if name == "change3d":
        return Change3DWrapper(semantic=False)
    if name == "change3d_scd":
        return Change3DWrapper(semantic=True)
    if name == "mambabcd_small":
        return ChangeMambaWrapper(semantic=False)
    if name == "mambascd_small":
        return ChangeMambaWrapper(semantic=True)
    raise ValueError(name)
