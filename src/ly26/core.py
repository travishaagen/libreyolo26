"""
LibreYOLO26 Reference Architecture and Training Stack
=====================================================

License: Apache-2.0. Third-party code is credited in NOTICE and where used.
Backbone: HGNetv2 (B0/B2/B4/B5 across n/s/m/l/xl) via `timm`.

Architecture:
  1. Backbone : HGNetv2 exposing multi-scale features (P2, P3, P4, P5).
  2. Neck     : CSP-PAFPN with SPPF, SCDown, and P5 partial self-attention.
  3. Head     : Decoupled anchor-free head, direct box regression,
                standard NMS, with task heads for det, seg, pose, obb, and cls.
  4. Loss     : Task-Aligned Assigner + CIoU + L1 + BCE.

Usage:
  python -m ly26.core --info
  python -m ly26.core --size m --dataset synthetic --epochs 2 --batch 4 --no-pretrained
"""

from __future__ import annotations

import argparse
import datetime
import concurrent.futures
import copy
import io
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval
from torch.utils.data import DataLoader, Dataset
import torchvision.ops as tv_ops
from ly26.attention import PartialAttention
from ly26.augment import copy_paste, cut_boxes, mosaic_tile
from ly26.blocks import ConvBNAct, _make_act
from ly26.boxes import boxes_from_distances, cell_centers, distances_from_boxes
from ly26.geometry import average_precision_101, box_iou_aligned

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

try:
    import timm
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Missing dependency `timm`. Install with: pip install timm"
    ) from exc


# =============================================================================
# 1. Model Scale Specifications (n / s / m / l / x)
# =============================================================================

@dataclass(frozen=True)
class ModelSpec:
    name: str
    backbone_name: str
    neck_channels: Tuple[int, int, int]  # (P3, P4, P5) channels inside neck
    neck_depth: int                      # CSPStage bottleneck repetitions


MODEL_SPECS: Dict[str, ModelSpec] = {
    "n": ModelSpec(
        name="libreyolo26n",
        backbone_name="hgnetv2_b0.ssld_stage2_ft_in1k",
        neck_channels=(64, 128, 192),
        neck_depth=1,
    ),
    "s": ModelSpec(
        name="libreyolo26s",
        backbone_name="hgnetv2_b2.ssld_stage2_ft_in1k",
        neck_channels=(128, 256, 320),
        neck_depth=1,
    ),
    "m": ModelSpec(
        name="libreyolo26m",
        backbone_name="hgnetv2_b3.ssld_stage2_ft_in1k",
        neck_channels=(192, 320, 448),
        neck_depth=2,
    ),
    "l": ModelSpec(
        name="libreyolo26l",
        backbone_name="hgnetv2_b4.ssld_stage2_ft_in1k",
        neck_channels=(256, 384, 448),
        neck_depth=2,
    ),
    "xl": ModelSpec(
        name="libreyolo26xl",
        backbone_name="hgnetv2_b5.ssld_stage2_ft_in1k",
        neck_channels=(304, 432, 544),
        neck_depth=3,
    ),
    "2xl": ModelSpec(
        name="libreyolo26_2xl",
        backbone_name="hgnetv2_b6.ssld_stage2_ft_in1k",
        neck_channels=(384, 512, 640),
        neck_depth=3,
    ),
}

def resolve_size(size: str) -> str:
    return str(size).lower().strip()

# Standard COCO 80-class mapping (sparse COCO category_id <-> contiguous 0..79)
COCO80_CAT_IDS: Tuple[int, ...] = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
    43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
    62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
    85, 86, 87, 88, 89, 90,
)
COCO_CAT_TO_IDX: Dict[int, int] = {cid: i for i, cid in enumerate(COCO80_CAT_IDS)}

# Exact 80/80 mapping from COCO-80 contiguous index (0..79) to Objects365v2 contiguous index (0..364).
# Verified against obj365v2-640/meta/classes.json: 69 verbatim matches + 11 exact O365v2 synonyms/typos
# (bird->Wild Bird, handbag->Handbag/Satchel, suitcase->Luggage, skis->Skiboard,
# sports ball->mean of 8 sports ball classes, bowl->Bowl/Basin, orange->Orange/Tangerine,
# dining table->Dinning Table, tv->Moniter/TV, teddy bear->Stuffed Toy, hair drier->Hair Dryer).
COCO80_TO_OBJ365_IDX: Tuple[Tuple[int, ...], ...] = (
    (0,), (46,), (5,), (58,), (114,), (55,), (116,), (65,), (21,), (40,),
    (176,), (127,), (249,), (24,), (56,), (139,), (92,), (78,), (99,), (96,),
    (144,), (295,), (178,), (180,), (38,), (39,), (13,), (43,), (120,), (219,),
    (119,), (173,), (118, 156, 165, 177, 206, 210, 239, 247), (154,), (137,), (113,), (145,), (146,), (204,), (8,),
    (35,), (10,), (88,), (84,), (93,), (26,), (112,), (82,), (265,), (104,),
    (141,), (152,), (234,), (143,), (150,), (97,), (2,), (50,), (25,), (75,),
    (98,), (153,), (37,), (73,), (115,), (132,), (106,), (61,), (163,), (134,),
    (277,), (81,), (133,), (18,), (94,), (30,), (169,), (70,), (328,), (226,),
)


def remap_o365_cls_head_state_dict(
    init_sd: Dict[str, torch.Tensor],
    cur_sd: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Remap 365-class Objects365v2 head.cls_preds.* tensors onto 80-class COCO rows."""
    mapped: Dict[str, torch.Tensor] = {}
    for k, src in init_sd.items():
        if k not in cur_sd or ".cls_preds." not in k:
            continue
        dst = cur_sd[k]
        if tuple(src.shape) == tuple(dst.shape):
            continue
        if src.ndim == dst.ndim and src.shape[0] == 365 and dst.shape[0] == 80 and src.shape[1:] == dst.shape[1:]:
            rows = []
            for o365_idxs in COCO80_TO_OBJ365_IDX:
                if len(o365_idxs) == 1:
                    rows.append(src[o365_idxs[0]])
                else:
                    rows.append(src[list(o365_idxs)].float().mean(dim=0).to(dtype=src.dtype))
            mapped[k] = torch.stack(rows, dim=0).to(dtype=dst.dtype)
    return mapped


# =============================================================================
# 2. Building blocks
# =============================================================================

class DWConvBlock(nn.Module):
    """Depthwise 3x3 ConvBNAct + Pointwise 1x1 ConvBNAct (fast cls tower block)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, act_type: str = "silu") -> None:
        super().__init__()
        self.dw = ConvBNAct(in_ch, in_ch, kernel_size=kernel_size, groups=in_ch, act_type=act_type)
        self.pw = ConvBNAct(in_ch, out_ch, kernel_size=1, act_type=act_type)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class StripContext2D(nn.Module):
    """Depthwise 1 x k and k x 1 convolutions around a residual connection, for long and thin objects.

    The last convolution starts at zero, so at first the block changes nothing.
    """

    def __init__(self, ch: int, k: int = 11, act_type: str = "silu") -> None:
        super().__init__()
        pad = k // 2
        self.dw_h = ConvBNAct(ch, ch, kernel_size=(1, k), padding=(0, pad), groups=ch, act_type=act_type)
        self.dw_v = ConvBNAct(ch, ch, kernel_size=(k, 1), padding=(pad, 0), groups=ch, act_type=act_type)
        self.pw = nn.Conv2d(ch, ch, kernel_size=1, bias=True)
        nn.init.zeros_(self.pw.weight)
        nn.init.zeros_(self.pw.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pw(self.dw_v(self.dw_h(x)))


class SCDown(nn.Module):
    """Halve the resolution with a depthwise convolution, then mix the channels with a 1x1 one.

    The idea is from the YOLOv10 paper (arXiv 2405.14458), which mixes the channels first.
    Doing it last is cheaper, because the feature map is already smaller.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 2,
        act_type: str = "silu",
    ) -> None:
        super().__init__()
        self.dw = ConvBNAct(
            in_ch, in_ch, kernel_size=kernel_size, stride=stride, groups=in_ch, act_type=act_type,
        )
        self.pw = ConvBNAct(in_ch, out_ch, kernel_size=1, stride=1, act_type=act_type)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class Bottleneck(nn.Module):
    """Plain 3x3 -> 3x3 residual bottleneck (no RepConv, no attention)."""

    def __init__(
        self,
        ch: int,
        shortcut: bool = True,
        expansion: float = 0.5,
        act_type: str = "silu",
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        hidden = max(16, int(ch * expansion))
        self.cv1 = ConvBNAct(ch, hidden, kernel_size=3, act_type=act_type)
        self.cv2 = ConvBNAct(hidden, ch, kernel_size=3, act_type=act_type)
        self.add = shortcut
        self.drop_path_prob = float(drop_path) if shortcut else 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.cv1(x))
        if not self.add:
            return y
        if self.training and self.drop_path_prob > 0.0:
            keep = 1.0 - self.drop_path_prob
            shape = (y.shape[0],) + (1,) * (y.ndim - 1)
            mask = torch.empty(shape, dtype=y.dtype, device=y.device).bernoulli_(keep).div_(keep)
            y = y * mask
        return x + y


class CSPStage(nn.Module):
    """Send part of the channels through `depth` bottlenecks and join everything at the end.

    From CSPNet (arXiv 1911.11929). Keeping every step for the join is from VoVNet (arXiv 1904.09730).
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        depth: int = 2,
        shortcut: bool = False,
        expansion: float = 0.5,
        act_type: str = "silu",
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        hidden = max(16, int(out_ch * expansion))
        self.in_proj = ConvBNAct(in_ch, 2 * hidden, kernel_size=1, act_type=act_type)
        self.blocks = nn.ModuleList(
            Bottleneck(hidden, shortcut=shortcut, expansion=1.0, act_type=act_type, drop_path=drop_path)
            for _ in range(depth)
        )
        self.out_proj = ConvBNAct((2 + depth) * hidden, out_ch, kernel_size=1, act_type=act_type)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y0, y1 = self.in_proj(x).chunk(2, dim=1)
        branches = [y0, y1]
        cur = y1
        for block in self.blocks:
            cur = block(cur)
            branches.append(cur)
        return self.out_proj(torch.cat(branches, dim=1))


class SPPF(nn.Module):
    """Look at the smallest feature map at several scales, with three max poolings in a row.

    Pooling at several scales is from SPP (arXiv 1406.4729).
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        pool_size: int = 5,
        act_type: str = "silu",
        shortcut: bool = False,
    ) -> None:
        super().__init__()
        hidden = in_ch // 2
        self.add = bool(shortcut and in_ch == out_ch)
        self.cv1 = ConvBNAct(in_ch, hidden, kernel_size=1, act_type=act_type)
        self.pool = nn.MaxPool2d(kernel_size=pool_size, stride=1, padding=pool_size // 2)
        self.cv2 = ConvBNAct(hidden * 4, out_ch, kernel_size=1, act_type=act_type)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.cv1(x)
        y1 = self.pool(h)
        y2 = self.pool(y1)
        y3 = self.pool(y2)
        out = self.cv2(torch.cat((h, y1, y2, y3), dim=1))
        return x + out if self.add else out


@torch.no_grad()
def fuse_conv_and_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """Merge a BatchNorm into the convolution before it."""
    return fuse_conv_bn_eval(conv.eval(), bn.eval())


class AnnealedLABBias(nn.Module):
    """The pretrained bias of an HGNetv2 activation, faded out during training.

    `alpha` goes from 1 to 0 over `lab_anneal_epochs`. Then `fuse_model()` removes the bias, and TensorRT can
    merge the convolution with its ReLU.
    """

    def __init__(self, bias_val: float = 0.0, init_alpha: float = 1.0) -> None:
        super().__init__()
        self.register_buffer("bias", torch.tensor(float(bias_val), dtype=torch.float32))
        self.register_buffer("alpha", torch.tensor(float(init_alpha), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + (self.bias * self.alpha).to(dtype=x.dtype)


def fuse_model(module: nn.Module) -> nn.Module:
    """Recursively fuse Conv2d/BatchNorm2d and zeroed AnnealedLABBias across HGNetv2 and our blocks."""
    module.eval()
    for m in module.modules():
        if (
            hasattr(m, "conv")
            and hasattr(m, "bn")
            and isinstance(m.conv, nn.Conv2d)
            and isinstance(m.bn, nn.BatchNorm2d)
        ):
            m.conv = fuse_conv_and_bn(m.conv, m.bn)
            m.bn = nn.Identity()
        if hasattr(m, "sem_aux") and m.sem_aux is not None:
            m.sem_aux = None
        if hasattr(m, "kpt_hm_aux") and m.kpt_hm_aux is not None:
            m.kpt_hm_aux = None
        if hasattr(m, "kpt_proxy_preds") and m.kpt_proxy_preds is not None:
            m.kpt_proxy_preds = None
        if hasattr(m, "dcc") and m.dcc is not None and hasattr(m.dcc, "fuse"):
            m.dcc.fuse()
        if (
            getattr(m, "angle_strip_ctx", None) is not None
            and getattr(m, "box_to_angle", None) is not None
        ):
            # Fold redundant linear bias from box_to_angle into StripContext2D.pw (the result is the same,
            # and the exported graph has no shared constants).
            for sc, tap in zip(m.angle_strip_ctx, m.box_to_angle):
                if (
                    isinstance(sc, StripContext2D)
                    and sc.pw.bias is not None
                    and isinstance(tap, nn.Conv2d)
                    and tap.bias is not None
                ):
                    with torch.no_grad():
                        sc.pw.bias.add_(tap.bias)
                    tap.bias = None
        if hasattr(m, "lab") and isinstance(m.lab, AnnealedLABBias):
            alpha_val = abs(float(m.lab.alpha.detach().item()))
            eff_bias = abs(float(m.lab.bias.detach().item())) * alpha_val
            if eff_bias <= 1e-4 or alpha_val <= 1e-3:
                m.lab = nn.Identity()
    return module


# =============================================================================
# 3. Backbone: HGNetv2, from timm
# =============================================================================

class FastStem(nn.Module):
    """Two 3x3 convolutions of stride 2 (and optionally a third) in place of the first layers of HGNetv2."""

    def __init__(
        self,
        in_ch: int = 3,
        mid_ch: int = 32,
        out_ch: int = 32,
        act_type: str = "relu",
        refine: bool = False,
    ) -> None:
        super().__init__()
        self.c1 = ConvBNAct(in_ch, mid_ch, kernel_size=3, stride=2, act_type=act_type)
        self.c2 = ConvBNAct(mid_ch, out_ch, kernel_size=3, stride=2, act_type=act_type)
        self.refine = (
            ConvBNAct(out_ch, out_ch, kernel_size=3, stride=1, act_type=act_type)
            if refine
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.c2(self.c1(x))
        if self.refine is not None:
            y = y + self.refine(y)
        return y


class HGNetv2Backbone(nn.Module):
    """HGNetv2 from `timm`, with its feature maps at strides 4, 8, 16 and 32."""

    def __init__(
        self,
        model_name: str,
        pretrained: bool = True,
        freeze_stem: bool = True,
        normalize_input: bool = True,
        drop_path_rate: float = 0.0,
        strip_lab: bool = False,
        lab_anneal_epochs: int = 0,
        backbone_ckpt: str = "",
        fast_stem: bool = False,
        fast_stem_act: str = "relu",
        fast_stem_mid_ch: int = 32,
        fast_stem_refine: bool = False,
        backbone_trim_s2: int = 0,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.fast_stem = bool(fast_stem)
        self.fast_stem_act = str(fast_stem_act or "relu")
        self.fast_stem_mid_ch = int(fast_stem_mid_ch)
        self.fast_stem_refine = bool(fast_stem_refine)
        self.backbone_trim_s2 = max(0, int(backbone_trim_s2))
        self._teacher_stem_ref: Optional[List[nn.Module]] = None
        # Never freeze a randomly initialized FastStem.
        self.freeze_stem = False if self.fast_stem else bool(freeze_stem)
        self.normalize_input = normalize_input
        self.drop_path_rate = float(drop_path_rate)
        self.strip_lab = bool(strip_lab)
        self.lab_anneal_epochs = max(0, int(lab_anneal_epochs))
        self.backbone_ckpt = str(backbone_ckpt or "")

        use_timm_pretrained = bool(pretrained) and not bool(self.backbone_ckpt)
        self.net = timm.create_model(
            model_name,
            pretrained=use_timm_pretrained,
            features_only=True,
            drop_path_rate=self.drop_path_rate,
        )
        if self.backbone_trim_s2 > 0:
            if not hasattr(self.net, "stages_2") or not hasattr(self.net.stages_2, "blocks"):
                raise ValueError(
                    f"backbone_trim_s2={self.backbone_trim_s2} requires HGNetv2 stages_2.blocks (got {model_name!r})"
                )
            blocks = list(self.net.stages_2.blocks)
            if len(blocks) <= self.backbone_trim_s2:
                raise ValueError(
                    f"Cannot trim {self.backbone_trim_s2} blocks from stages_2 with {len(blocks)} blocks"
                )
            self.net.stages_2.blocks = nn.Sequential(*blocks[:-self.backbone_trim_s2])
        if self.backbone_ckpt:
            self._load_external_backbone_ckpt(self.backbone_ckpt)

        all_ch = list(self.net.feature_info.channels())
        all_st = list(self.net.feature_info.reduction())
        # Support 5-stage timm backbones (e.g. MobileNetV4-Conv-Medium: strides 2,4,8,16,32)
        # by slicing the last 4 feature maps (P2, P3, P4, P5 at strides 4, 8, 16, 32).
        self._feat_slice = slice(-4, None) if len(all_ch) > 4 else slice(None)
        self.channels: List[int] = all_ch[self._feat_slice]
        self.strides: List[int] = all_st[self._feat_slice]

        if self.strip_lab:
            self._strip_hgnet_lab(
                anneal_bias=self.lab_anneal_epochs > 0,
                pretrained=bool(pretrained) or bool(self.backbone_ckpt),
            )

        if self.fast_stem:
            if not hasattr(self.net, "stem") or not hasattr(self.net.stem, "stem4"):
                raise ValueError(f"fast_stem=True requires HGNetv2 stem with stem4 (got {model_name!r})")
            old_stem = self.net.stem
            stem_out = int(old_stem.stem4.conv.out_channels)
            if bool(pretrained) or bool(self.backbone_ckpt):
                for p in old_stem.parameters():
                    p.requires_grad_(False)
                old_stem.eval().cpu()
                self._teacher_stem_ref = [old_stem]
            self.net.stem = FastStem(
                3,
                mid_ch=self.fast_stem_mid_ch,
                out_ch=stem_out,
                act_type=self.fast_stem_act,
                refine=self.fast_stem_refine,
            )

        # Standard ImageNet RGB normalization baked in so callers pass [0, 1] images
        self.register_buffer(
            "img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False
        )

        self.backbone_frozen: bool = False
        if self.freeze_stem and hasattr(self.net, "stem"):
            for p in self.net.stem.parameters():
                p.requires_grad = False

    def train(self, mode: bool = True) -> "HGNetv2Backbone":
        super().train(mode)
        if mode:
            if self.backbone_frozen:
                self.net.eval()
                if self.fast_stem and not self.freeze_stem and hasattr(self.net, "stem"):
                    self.net.stem.train()
            elif self.freeze_stem and hasattr(self.net, "stem"):
                self.net.stem.eval()
        return self

    @staticmethod
    def map_external_backbone_state_dict(raw_sd: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Extract & remap backbone weights from D-FINE / RT-DETRv4 / LibreYOLO26 checkpoints to timm HGNetv2."""
        import re as _re

        sd = raw_sd
        if isinstance(sd, dict):
            if "ema" in sd and isinstance(sd["ema"], dict) and "module" in sd["ema"]:
                sd = sd["ema"]["module"]
            elif "ema_model" in sd and isinstance(sd["ema_model"], dict):
                sd = sd["ema_model"]
            elif "model" in sd and isinstance(sd["model"], dict):
                sd = sd["model"]

        out: Dict[str, torch.Tensor] = {}
        has_bb_net = any(k.startswith("backbone.net.") for k in sd)
        has_bb = any(k.startswith("backbone.") for k in sd)
        for k, v in sd.items():
            if not isinstance(v, torch.Tensor):
                continue
            if has_bb_net:
                if not k.startswith("backbone.net."):
                    continue
                nk = k[len("backbone.net."):]
            elif has_bb:
                if not k.startswith("backbone."):
                    continue
                nk = k[len("backbone."):]
            else:
                nk = k
            nk = _re.sub(r"^stages\.(\d+)\.", r"stages_\1.", nk)
            out[nk] = v
        return out

    @torch.no_grad()
    def _load_external_backbone_ckpt(self, ckpt_path: str) -> int:
        resolved = resolve_checkpoint_path(ckpt_path)
        raw = torch.load(resolved, map_location="cpu", weights_only=True)
        mapped = self.map_external_backbone_state_dict(raw)
        target_sd = self.net.state_dict()
        expected = {k for k in target_sd if not k.endswith(".num_batches_tracked")}
        missing = sorted(expected - set(mapped))
        extra = sorted(set(mapped) - set(target_sd))
        bad_shape = [
            f"{k}: ckpt={tuple(mapped[k].shape)} vs model={tuple(target_sd[k].shape)}"
            for k in (expected & set(mapped))
            if mapped[k].shape != target_sd[k].shape
        ]
        if missing or bad_shape:
            raise RuntimeError(
                f"Failed to load backbone_ckpt={ckpt_path!r} into {self.model_name}: "
                f"missing={len(missing)} (e.g. {missing[:5]}), "
                f"shape_mismatches={len(bad_shape)} (e.g. {bad_shape[:3]}), extra={len(extra)}"
            )
        load_dict = {k: mapped[k] for k in expected}
        self.net.load_state_dict(load_dict, strict=False)
        return len(load_dict)

    @torch.no_grad()
    def _strip_hgnet_lab(self, anneal_bias: bool = False, pretrained: bool = True) -> int:
        """Remove the scale and bias that HGNetv2 applies after each ReLU, so TensorRT can merge the convolution with it.

        A positive scale moves into the batch normalization before it, which changes nothing. With `anneal_bias`, the
        bias stays at first and is faded out in training (`AnnealedLABBias`).
        """
        stripped = 0
        for m in self.net.modules():
            if hasattr(m, "lab") and not isinstance(m.lab, (nn.Identity, AnnealedLABBias)):
                lab = m.lab
                bias_val = 0.0
                if hasattr(lab, "scale") and hasattr(m, "bn") and isinstance(m.bn, nn.BatchNorm2d):
                    sc = float(lab.scale.detach().item())
                    if sc > 0.0 and m.bn.weight is not None:
                        m.bn.weight.mul_(sc)
                        if m.bn.bias is not None:
                            m.bn.bias.mul_(sc)
                if anneal_bias and hasattr(lab, "bias"):
                    bias_val = float(lab.bias.detach().item()) if pretrained else 0.0
                    m.lab = AnnealedLABBias(bias_val=bias_val, init_alpha=1.0 if pretrained else 0.0)
                else:
                    m.lab = nn.Identity()
                stripped += 1
        return stripped

    @torch.no_grad()
    def set_lab_anneal_alpha(self, alpha: float) -> None:
        """Update all `AnnealedLABBias.alpha` buffers in-place (torch.compile safe)."""
        val = max(0.0, min(1.0, float(alpha)))
        for m in self.net.modules():
            if isinstance(m, AnnealedLABBias):
                m.alpha.fill_(val)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.normalize_input:
            x = (x - self.img_mean) / self.img_std
        feats = self.net(x)[self._feat_slice]
        return feats[0], feats[1], feats[2], feats[3]


# =============================================================================
# 4. Neck: Lateral 1x1 Projections + SPPF + Plain CSP-PAFPN
# =============================================================================

class CSPPAFPNNeck(nn.Module):
    """
    Plain CSP-PAFPN neck:
      - 1x1 lateral projections from HGNetv2 (P3, P4, P5) into compact widths
      - SPPF on P5 for wide receptive-field context
      - Top-down FPN (nearest/bilinear upsample + concat + CSPStage)
      - Bottom-up PAN (stride-2 3x3 conv + concat + CSPStage)
    """

    def __init__(
        self,
        in_channels: Tuple[int, int, int],
        out_channels: Tuple[int, int, int],
        depth: int = 2,
        p2_in_channels: int = 0,
        block_type: str = "csp",
        act_type: str = "silu",
        p5_context: str = "none",
        neck_down: str = "conv",
        sppf_shortcut: bool = False,
        pan_p5_context: str = "none",
        p4_context: str = "none",
        pan_p4_context: str = "none",
        p4_attn_depth: int = 2,
        p5_attn_depth: int = 1,
        neck_hypergraph: bool = False,
        csp_shortcut: bool = False,
        neck_up4_mode: str = "nearest",
        stage_depths: Optional[Tuple[int, int, int, int]] = None,
        p2_n3_in_channels: int = 0,
        neck_drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        if block_type != "csp":
            raise ValueError(f"Unsupported neck block_type={block_type!r}; only 'csp' is supported.")
        if p5_context not in ("none", "peg_bn_attn"):
            raise ValueError(f"Unsupported p5_context={p5_context!r}; choose 'none' or 'peg_bn_attn'.")
        if pan_p5_context not in ("none", "peg_bn_attn"):
            raise ValueError(f"Unsupported pan_p5_context={pan_p5_context!r}; choose 'none' or 'peg_bn_attn'.")
        if p4_context != "none" or pan_p4_context != "none":
            raise ValueError("p4_context and pan_p4_context are not supported; pass 'none'.")
        if neck_hypergraph:
            raise ValueError("neck_hypergraph is not supported.")
        if neck_down not in ("conv", "scdown"):
            raise ValueError(f"Unsupported neck_down={neck_down!r}; choose 'conv' or 'scdown'.")
        if neck_up4_mode not in ("nearest", "bilinear"):
            raise ValueError(f"Unsupported neck_up4_mode={neck_up4_mode!r}; choose 'nearest' or 'bilinear'.")
        in3, in4, in5 = in_channels
        c3, c4, c5 = out_channels
        self.out_channels = out_channels
        self.p2_in_channels = p2_in_channels
        self.block_type = block_type
        self.act_type = act_type
        self.p5_context = p5_context
        self.neck_down = neck_down
        self.sppf_shortcut = bool(sppf_shortcut)
        self.pan_p5_context = pan_p5_context
        self.p4_context = "none"
        self.pan_p4_context = "none"
        self.p4_attn_depth = max(1, int(p4_attn_depth))
        self.p5_attn_depth = max(1, int(p5_attn_depth))
        self.neck_hypergraph = False
        self.csp_shortcut = bool(csp_shortcut)
        self.neck_up4_mode = str(neck_up4_mode)
        self.neck_drop_path = float(neck_drop_path)
        self.stage_depths = stage_depths
        d_fpn4, d_fpn3, d_pan4, d_pan5 = (
            stage_depths if stage_depths is not None else (depth, depth, depth, depth)
        )

        def _make_stage(ic: int, oc: int, d: int) -> nn.Module:
            return CSPStage(
                ic, oc, depth=d, shortcut=self.csp_shortcut,
                act_type=act_type, drop_path=self.neck_drop_path,
            )

        def _make_down(ch: int) -> nn.Module:
            if neck_down == "scdown":
                return SCDown(ch, ch, kernel_size=3, stride=2, act_type=act_type)
            return ConvBNAct(ch, ch, kernel_size=3, stride=2, act_type=act_type)

        # Optional: bring P2 (stride 4) into P3 (stride 8) with a 2x2 convolution of stride 2,
        # which is the same as PixelUnshuffle(2) and a 1x1 convolution
        if p2_in_channels > 0:
            p2_proj_ch = max(64, c3 // 2)
            self.p2_proj: Optional[ConvBNAct] = ConvBNAct(
                p2_in_channels, p2_proj_ch, kernel_size=2, stride=2, padding=0, act_type=act_type,
            )
            lat3_in = in3 + p2_proj_ch
        else:
            self.p2_proj = None
            lat3_in = in3

        # Optional post-FPN zero-init factorized P2 (stride 4) -> n3 (stride 8) residual bridge:
        # Narrow 64-ch 2x2 s2 ConvBNAct keeps 160x160 T4 cost tiny, followed by 1x1 -> c3.
        if p2_n3_in_channels > 0:
            p2_out_conv = nn.Conv2d(64, c3, kernel_size=1, bias=True)
            nn.init.zeros_(p2_out_conv.weight)
            nn.init.zeros_(p2_out_conv.bias)
            self.p2_to_n3: Optional[nn.Sequential] = nn.Sequential(
                ConvBNAct(p2_n3_in_channels, 64, kernel_size=2, stride=2, padding=0, act_type=act_type),
                p2_out_conv,
            )
        else:
            self.p2_to_n3 = None

        # Lateral projections + SPPF
        self.lat3 = ConvBNAct(lat3_in, c3, kernel_size=1, act_type=act_type)
        self.lat4 = ConvBNAct(in4, c4, kernel_size=1, act_type=act_type)
        self.lat5 = ConvBNAct(in5, c5, kernel_size=1, act_type=act_type)
        self.sppf = SPPF(c5, c5, pool_size=5, act_type=act_type, shortcut=self.sppf_shortcut)
        self.p5_ctx = PartialAttention(c5, act_type) if p5_context == "peg_bn_attn" else None

        # Top-down FPN
        self.fpn_p4 = _make_stage(c5 + c4, c4, d_fpn4)
        self.fpn_p3 = _make_stage(c4 + c3, c3, d_fpn3)

        # Bottom-up PAN
        self.down_p3 = _make_down(c3)
        self.pan_p4 = _make_stage(c3 + c4, c4, d_pan4)
        self.down_p4 = _make_down(c4)
        self.pan_p5 = _make_stage(c4 + c5, c5, d_pan5)
        self.pan_p5_ctx = PartialAttention(c5, act_type) if pan_p5_context == "peg_bn_attn" else None

    def forward(
        self,
        feats: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        p2: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p3, p4, p5 = feats
        if self.p2_proj is not None:
            assert p2 is not None, "p2 feature map required when p2_in_channels > 0"
            p2_s8 = self.p2_proj(p2)
            if p2_s8.shape[-2:] != p3.shape[-2:]:
                p2_s8 = F.interpolate(p2_s8, size=p3.shape[-2:], mode="nearest")
            p3 = torch.cat((p3, p2_s8), dim=1)
        p3 = self.lat3(p3)
        p4 = self.lat4(p4)
        p5 = self.sppf(self.lat5(p5))
        if self.p5_ctx is not None:
            p5 = self.p5_ctx(p5)

        # Top-down
        up5 = F.interpolate(p5, size=p4.shape[-2:], mode="nearest")
        n4 = self.fpn_p4(torch.cat((up5, p4), dim=1))

        if self.neck_up4_mode == "bilinear":
            up4 = F.interpolate(n4, size=p3.shape[-2:], mode="bilinear", align_corners=False)
        else:
            up4 = F.interpolate(n4, size=p3.shape[-2:], mode="nearest")
        n3 = self.fpn_p3(torch.cat((up4, p3), dim=1))
        if self.p2_to_n3 is not None:
            assert p2 is not None, "p2 feature map required when p2_bridge='n3_fact'"
            p2_res = self.p2_to_n3(p2)
            if p2_res.shape[-2:] != n3.shape[-2:]:
                p2_res = F.interpolate(p2_res, size=n3.shape[-2:], mode="nearest")
            n3 = n3 + p2_res

        # Bottom-up
        o4 = self.pan_p4(torch.cat((self.down_p3(n3), n4), dim=1))
        o5 = self.pan_p5(torch.cat((self.down_p4(o4), p5), dim=1))
        if self.pan_p5_ctx is not None:
            o5 = self.pan_p5_ctx(o5)

        return n3, o4, o5


# =============================================================================
# 5. Head: Decoupled Anchor-Free Direct-Regression Head
# =============================================================================


class _SemAuxHead(nn.Module):
    """Predicts the class of every pixel at stride 8. Only used in training."""

    def __init__(self, in_ch: int, num_classes: int, act_type: str = "silu") -> None:
        super().__init__()
        self.stem = DWConvBlock(in_ch, in_ch, kernel_size=3, act_type=act_type)
        self.out = nn.Conv2d(in_ch, num_classes, kernel_size=1)
        nn.init.normal_(self.out.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.out.bias, math.log(0.01 / 0.99))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.stem(x))


def _make_proto_refine_block(ch: int, mode: str, act_type: str = "silu") -> nn.Module:
    if mode == "dw_pw":
        return DWConvBlock(ch, ch, kernel_size=3, act_type=act_type)
    if mode == "g4":
        groups = 4 if (ch % 4 == 0) else 1
        return nn.Sequential(
            ConvBNAct(ch, ch, kernel_size=3, groups=groups, act_type=act_type),
            ConvBNAct(ch, ch, kernel_size=1, act_type=act_type),
        )
    if mode == "dense":
        return ConvBNAct(ch, ch, kernel_size=3, act_type=act_type)
    raise ValueError(f"Unsupported proto_block={mode!r}; choose 'dw_pw', 'hybrid', 'g4', or 'dense'")


class FusedEdgeProtoTrunk(nn.Module):
    """Mask prototypes from P3, P4 and P5 at stride 8, joined with the edges of P2 at stride 4."""

    def __init__(
        self,
        in_channels: Tuple[int, int, int],
        p2_channels: int,
        proto_ch: int = 128,
        num_masks: int = 64,
        proto_block: str = "hybrid",
        act_type: str = "silu",
        sem_aux_classes: int = 0,
    ) -> None:
        super().__init__()
        if proto_block not in ("dw_pw", "hybrid", "g4", "dense"):
            raise ValueError(f"Unsupported proto_block={proto_block!r}; choose 'dw_pw', 'hybrid', 'g4', or 'dense'")
        self.proto_ch = int(proto_ch)
        self.num_masks = int(num_masks)
        self.proto_block = str(proto_block)

        self.p3_lat = ConvBNAct(in_channels[0], self.proto_ch, kernel_size=1, act_type=act_type)
        self.p4_lat = ConvBNAct(in_channels[1], self.proto_ch, kernel_size=1, act_type=act_type)
        self.p5_lat = ConvBNAct(in_channels[2], self.proto_ch, kernel_size=1, act_type=act_type)

        s8_mode = "dense" if self.proto_block == "hybrid" else self.proto_block
        s4_mode = "dw_pw" if self.proto_block == "hybrid" else self.proto_block
        self.s8_refine = _make_proto_refine_block(self.proto_ch, s8_mode, act_type=act_type)

        self.p2_lat: Optional[nn.Module] = (
            ConvBNAct(p2_channels, self.proto_ch, kernel_size=1, act_type=act_type)
            if p2_channels > 0
            else None
        )
        self.s4_refine1 = _make_proto_refine_block(self.proto_ch, s4_mode, act_type=act_type)
        self.s4_refine2 = _make_proto_refine_block(self.proto_ch, s4_mode, act_type=act_type)
        # BN-normalized linear prototype basis projection (fuses into single 1x1 Conv at export)
        self.out_proj = ConvBNAct(self.proto_ch, self.num_masks, kernel_size=1, act=False)
        self.sem_aux: Optional[nn.Module] = (
            _SemAuxHead(self.proto_ch, int(sem_aux_classes), act_type=act_type)
            if int(sem_aux_classes) > 0
            else None
        )

    def forward(
        self,
        feats: Sequence[torch.Tensor],
        p2: Optional[torch.Tensor] = None,
        return_sem: bool = False,
    ):
        p3, p4, p5 = feats[0], feats[1], feats[2]
        s8_hw = p3.shape[-2:]
        s8 = (
            self.p3_lat(p3)
            + F.interpolate(self.p4_lat(p4), size=s8_hw, mode="bilinear", align_corners=False)
            + F.interpolate(self.p5_lat(p5), size=s8_hw, mode="bilinear", align_corners=False)
        )
        s8 = s8 + self.s8_refine(s8)

        sem_logits: Optional[torch.Tensor] = None
        if return_sem and self.training and self.sem_aux is not None:
            sem_logits = self.sem_aux(s8)

        target_hw = (
            (p2.shape[-2], p2.shape[-1])
            if (p2 is not None and self.p2_lat is not None)
            else (s8_hw[0] * 2, s8_hw[1] * 2)
        )
        s4 = F.interpolate(s8, size=target_hw, mode="bilinear", align_corners=False)
        if p2 is not None and self.p2_lat is not None:
            s4 = s4 + self.p2_lat(p2)
        s4 = s4 + self.s4_refine1(s4)
        s4 = s4 + self.s4_refine2(s4)
        protos = self.out_proj(s4)
        if return_sem:
            return protos, sem_logits
        return protos


class MultiScaleProtoNet(nn.Module):
    """Mask prototypes at stride 4, from P4 for meaning, P3, and P2 for edges."""

    def __init__(
        self,
        in_channels: Tuple[int, int, int],
        p2_channels: int,
        proto_ch: int = 256,
        num_masks: int = 32,
        p2_proj_ch: int = 64,
    ) -> None:
        super().__init__()
        self.p4_proj = ConvBNAct(in_channels[1], in_channels[0], kernel_size=1)
        self.p3_conv = ConvBNAct(in_channels[0], proto_ch, kernel_size=3)
        self.p2_proj = ConvBNAct(p2_channels, p2_proj_ch, kernel_size=1) if p2_channels > 0 else None
        fuse_in = proto_ch + (p2_proj_ch if p2_channels > 0 else 0)
        self.fuse = nn.Sequential(
            ConvBNAct(fuse_in, proto_ch, kernel_size=3),
            ConvBNAct(proto_ch, proto_ch, kernel_size=3),
            ConvBNAct(proto_ch, num_masks, kernel_size=1, act=False),
        )

    def forward(
        self,
        feats: Sequence[torch.Tensor],
        p2: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        p3, p4 = feats[0], feats[1]
        p4_up = F.interpolate(self.p4_proj(p4), size=p3.shape[-2:], mode="bilinear", align_corners=False)
        x = self.p3_conv(p3 + p4_up)
        target_hw = (p2.shape[-2], p2.shape[-1]) if (p2 is not None and self.p2_proj is not None) else (x.shape[-2] * 2, x.shape[-1] * 2)
        x = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)
        if p2 is not None and self.p2_proj is not None:
            x = torch.cat((x, self.p2_proj(p2)), dim=1)
        return self.fuse(x)


class DecoupledDetectHead(nn.Module):
    """
    Decoupled anchor-free detection head with direct box regression.

    `head_type="dw"` (default):
      - Box tower : 2x dense 3x3 ConvBNAct -> 1x1 Conv(4)
      - Cls tower : 2x [DWConv 3x3 + PWConv 1x1] -> 1x1 Conv(num_classes)

    `head_type="asymmetric"`:
      - Box tower : 2x dense 3x3 ConvBNAct -> 1x1 Conv(4)
      - Cls tower : 2x dense 3x3 ConvBNAct with stride-aware widths
                    (narrow @ stride 8, wider @ stride 16 and 32), plus a
                    zero-initialized 1x1 stride-16 -> stride-8 context shortcut.
    """

    strides: Tuple[int, int, int] = (8, 16, 32)

    def __init__(
        self,
        in_channels: Tuple[int, int, int],
        num_classes: int = 80,
        head_type: str = "dw",
        num_masks: int = 0,
        proto_fusion: str = "v3_edge",
        proto_ch: int = 0,
        proto_block: str = "hybrid",
        p2_channels: int = 0,
        mask_ch: int = 0,
        mask_tower_type: str = "dense",
        box_to_mask: bool = False,
        sem_aux: bool = False,
        mask_iou: bool = False,
        signed_ltrb: bool = False,
        head_act: str = "silu",
        dense_p45_cls: bool = False,
        head_cls_widths: Optional[Tuple[int, int, int]] = None,
        head_box_widths: Optional[Tuple[int, int, int]] = None,
        head_p3_dw_k: int = 3,
        p2_box_channels: int = 0,
        num_keypoints: int = 0,
        kpt_ch: int = 0,
        kpt_blocks: int = 2,
        kpt_tower_type: str = "stride_aware",
        box_to_kpt: bool = False,
        pose_oks_iou: bool = False,
        pose_uncert_loss: str = "none",
        pose_p45_only: bool = False,
        pose_dcc: bool = False,
        pose_dcc_in_ch: int = 0,
        pose_dcc_feat_ch: int = 128,
        pose_dcc_bins: Tuple[int, int] = (192, 256),
        pose_hm_aux: bool = False,
        is_obb: bool = False,
        obb_angle_ch: int = 48,
        obb_angle_tower_type: str = "stride_aware",
        box_to_angle: bool = False,
        obb_iou: bool = False,
    ) -> None:
        super().__init__()
        if head_type not in ("dw", "dw_cls", "asymmetric", "dense"):
            raise ValueError(
                f"Unsupported head_type={head_type!r}; choose 'dw', 'dw_cls', 'asymmetric', or 'dense'."
            )

        self.num_classes = num_classes
        self.signed_ltrb = bool(signed_ltrb)
        self.head_type = head_type
        self.head_act = str(head_act or "silu")
        self.dense_p45_cls = bool(dense_p45_cls)
        self.head_p3_dw_k = int(head_p3_dw_k)
        self.pose_p45_only = bool(pose_p45_only) and int(num_keypoints) > 0 and len(in_channels) >= 3
        self.strides = (16, 32) if self.pose_p45_only else (8, 16, 32)
        p3_in_ch = int(in_channels[0])
        head_in_channels = in_channels[1:] if self.pose_p45_only else in_channels
        self.p2_box_channels = 0 if self.pose_p45_only else int(p2_box_channels)
        self.num_scales = len(head_in_channels)
        self.num_masks = max(0, int(num_masks))
        self.p2_to_box: Optional[nn.Conv2d] = None

        reg_ch = max(64, p3_in_ch // 4)
        if head_box_widths is not None:
            full_box_w = tuple(int(v) for v in head_box_widths)
            box_widths = full_box_w[1:] if (self.pose_p45_only and len(full_box_w) == 3) else full_box_w
        else:
            box_widths = (reg_ch,) * self.num_scales
        self.box_towers = nn.ModuleList(
            nn.Sequential(
                ConvBNAct(c, bw, kernel_size=3, act_type=self.head_act),
                ConvBNAct(bw, bw, kernel_size=3, act_type=self.head_act),
                nn.Conv2d(bw, 4, kernel_size=1),
            )
            for c, bw in zip(head_in_channels, box_widths)
        )
        if self.p2_box_channels > 0:
            self.p2_to_box = nn.Conv2d(
                self.p2_box_channels, box_widths[0], kernel_size=2, stride=2, padding=0, bias=True
            )
            nn.init.zeros_(self.p2_to_box.weight)
            nn.init.zeros_(self.p2_to_box.bias)

        if head_type == "dw":
            cls_ch = max(p3_in_ch, min(num_classes, 128))
            if head_cls_widths is not None:
                full_cls_w = tuple(int(v) for v in head_cls_widths)
                cls_widths = full_cls_w[1:] if (self.pose_p45_only and len(full_cls_w) == 3) else full_cls_w
            else:
                cls_widths = (cls_ch,) * self.num_scales
            self.cls_stems = nn.ModuleList(
                nn.Sequential(
                    DWConvBlock(c, w, kernel_size=3, act_type=self.head_act),
                    DWConvBlock(
                        w, w,
                        kernel_size=(self.head_p3_dw_k if (idx == 0 and not self.pose_p45_only) else 3),
                        act_type=self.head_act,
                    ),
                )
                for idx, (c, w) in enumerate(zip(head_in_channels, cls_widths))
            )
            self.cls_preds = nn.ModuleList(
                nn.Conv2d(w, num_classes, kernel_size=1) for w in cls_widths
            )
            self.ctx_s16_to_s8 = None
        elif head_type == "dw_cls":
            # Lightweight depthwise-separable cls tower (Wang et al., YOLOv10 Sec. 3.2) next to a dense 3x3 box tower
            # + optional dense P4/P5 cls (dense_p45_cls) + stride-aware widths + zero-init ctx_s16_to_s8.
            w_full = max(128, p3_in_ch)
            if head_cls_widths is not None:
                full_cls_w = tuple(int(v) for v in head_cls_widths)
                cls_widths = full_cls_w[1:] if (self.pose_p45_only and len(full_cls_w) == 3) else full_cls_w
            else:
                cls_widths = (w_full,) * self.num_scales
            cls_stems = []
            for idx, (c, w) in enumerate(zip(head_in_channels, cls_widths)):
                orig_idx = idx + (1 if self.pose_p45_only else 0)
                if self.dense_p45_cls and orig_idx >= 1:
                    cls_stems.append(
                        nn.Sequential(
                            ConvBNAct(c, w, kernel_size=3, act_type=self.head_act),
                            ConvBNAct(w, w, kernel_size=3, act_type=self.head_act),
                        )
                    )
                else:
                    cls_stems.append(
                        nn.Sequential(
                            DWConvBlock(c, w, kernel_size=3, act_type=self.head_act),
                            DWConvBlock(
                                w, w,
                                kernel_size=(self.head_p3_dw_k if orig_idx == 0 else 3),
                                act_type=self.head_act,
                            ),
                        )
                    )
            self.cls_stems = nn.ModuleList(cls_stems)
            self.cls_preds = nn.ModuleList(
                nn.Conv2d(w, num_classes, kernel_size=1) for w in cls_widths
            )
            if not self.pose_p45_only:
                self.ctx_s16_to_s8 = nn.Conv2d(cls_widths[1], cls_widths[0], kernel_size=1, bias=True)
                nn.init.zeros_(self.ctx_s16_to_s8.weight)
                nn.init.zeros_(self.ctx_s16_to_s8.bias)
            else:
                self.ctx_s16_to_s8 = None
        else:
            if head_cls_widths is not None:
                full_cls_w = tuple(int(v) for v in head_cls_widths)
                cls_widths = full_cls_w[1:] if (self.pose_p45_only and len(full_cls_w) == 3) else full_cls_w
            elif head_type == "dense":
                w_full = max(128, p3_in_ch)
                cls_widths = (w_full,) * self.num_scales
            else:
                # Stride-aware widths: e.g. (128, 256, 320) for l (in_channels=(256, 512, 512))
                full_cls_w = (
                    max(64, p3_in_ch // 2),
                    max(128, p3_in_ch),
                    max(160, int(round(p3_in_ch * 1.25 / 16) * 16)),
                )
                cls_widths = full_cls_w[1:] if self.pose_p45_only else full_cls_w
            self.cls_stems = nn.ModuleList(
                nn.Sequential(
                    ConvBNAct(c, w, kernel_size=3, act_type=self.head_act),
                    ConvBNAct(w, w, kernel_size=3, act_type=self.head_act),
                )
                for c, w in zip(head_in_channels, cls_widths)
            )
            self.cls_preds = nn.ModuleList(
                nn.Conv2d(w, num_classes, kernel_size=1) for w in cls_widths
            )
            if not self.pose_p45_only:
                # Zero-initialized semantic shortcut: stride-16 cls feature -> stride-8 cls feature
                self.ctx_s16_to_s8 = nn.Conv2d(cls_widths[1], cls_widths[0], kernel_size=1, bias=True)
                nn.init.zeros_(self.ctx_s16_to_s8.weight)
                nn.init.zeros_(self.ctx_s16_to_s8.bias)
            else:
                self.ctx_s16_to_s8 = None

        self.proto_fusion = str(proto_fusion or "v3_edge")
        self.proto_ch = int(proto_ch)
        self.proto_block = str(proto_block or "hybrid")
        self.mask_ch = int(mask_ch)
        self.mask_tower_type = str(mask_tower_type or "dense")
        self.box_to_mask_enabled = bool(box_to_mask) and self.num_masks > 0
        self.sem_aux_enabled = bool(sem_aux) and self.num_masks > 0
        self.mask_iou_enabled = bool(mask_iou) and self.num_masks > 0
        self.mask_stems: Optional[nn.ModuleList] = None
        self.mask_preds: Optional[nn.ModuleList] = None
        self.mask_iou_preds: Optional[nn.ModuleList] = None
        self.mask_ctx_s16_to_s8: Optional[nn.Conv2d] = None
        self.box_to_mask: Optional[nn.ModuleList] = None

        box_feat_widths = box_widths

        if self.num_masks > 0:
            if self.proto_fusion == "v3_edge":
                p_ch = (
                    self.proto_ch
                    if self.proto_ch > 0
                    else min(192, max(64, int(round(in_channels[0] * 0.67 / 16) * 16)))
                )
                self.proto: Optional[nn.Module] = FusedEdgeProtoTrunk(
                    in_channels=in_channels,
                    p2_channels=int(p2_channels),
                    proto_ch=p_ch,
                    num_masks=self.num_masks,
                    proto_block=self.proto_block,
                    act_type=self.head_act,
                    sem_aux_classes=(num_classes if self.sem_aux_enabled else 0),
                )
            elif self.proto_fusion == "p2p3p4":
                p_ch = self.proto_ch if self.proto_ch > 0 else 256
                self.proto = MultiScaleProtoNet(
                    in_channels=in_channels,
                    p2_channels=int(p2_channels),
                    proto_ch=p_ch,
                    num_masks=self.num_masks,
                )
            else:
                raise ValueError(
                    f"Unknown proto_fusion={self.proto_fusion!r}; choose 'p2p3p4' or 'v3_edge'"
                )
            mc_ch = int(mask_ch) if int(mask_ch) > 0 else max(64, self.num_masks)
            if self.mask_tower_type == "stride_aware":
                self.mask_towers = None
                m_stems = []
                for idx, c in enumerate(in_channels):
                    if idx == 0:
                        m_stems.append(
                            nn.Sequential(
                                DWConvBlock(c, mc_ch, kernel_size=3, act_type=self.head_act),
                                DWConvBlock(mc_ch, mc_ch, kernel_size=3, act_type=self.head_act),
                            )
                        )
                    else:
                        m_stems.append(
                            nn.Sequential(
                                ConvBNAct(c, mc_ch, kernel_size=3, act_type=self.head_act),
                                ConvBNAct(mc_ch, mc_ch, kernel_size=3, act_type=self.head_act),
                            )
                        )
                self.mask_stems = nn.ModuleList(m_stems)
                self.mask_preds = nn.ModuleList(
                    nn.Conv2d(mc_ch, self.num_masks, kernel_size=1) for _ in in_channels
                )
                for mp in self.mask_preds:
                    nn.init.normal_(mp.weight, mean=0.0, std=0.01)
                    nn.init.zeros_(mp.bias)
                self.mask_ctx_s16_to_s8 = nn.Conv2d(mc_ch, mc_ch, kernel_size=1, bias=True)
                nn.init.zeros_(self.mask_ctx_s16_to_s8.weight)
                nn.init.zeros_(self.mask_ctx_s16_to_s8.bias)
                if self.box_to_mask_enabled:
                    self.box_to_mask = nn.ModuleList(
                        nn.Conv2d(bw, mc_ch, kernel_size=1, bias=True) for bw in box_feat_widths
                    )
                    for b2m in self.box_to_mask:
                        nn.init.zeros_(b2m.weight)
                        nn.init.zeros_(b2m.bias)
                if self.mask_iou_enabled:
                    self.mask_iou_preds = nn.ModuleList(
                        nn.Conv2d(mc_ch, 1, kernel_size=1) for _ in in_channels
                    )
                    for mi in self.mask_iou_preds:
                        nn.init.normal_(mi.weight, mean=0.0, std=0.01)
                        nn.init.constant_(mi.bias, 0.85)  # sigmoid(0.85) ~= 0.70 initial mask IoU
            elif self.mask_tower_type == "dense":
                self.mask_towers = nn.ModuleList(
                    nn.Sequential(
                        ConvBNAct(c, mc_ch, kernel_size=3, act_type=self.head_act),
                        ConvBNAct(mc_ch, mc_ch, kernel_size=3, act_type=self.head_act),
                        nn.Conv2d(mc_ch, self.num_masks, kernel_size=1),
                    )
                    for c in in_channels
                )
                for mt in self.mask_towers:
                    nn.init.normal_(mt[-1].weight, mean=0.0, std=0.01)
                    nn.init.zeros_(mt[-1].bias)
                if self.mask_iou_enabled:
                    self.mask_iou_preds = nn.ModuleList(
                        nn.Conv2d(c, 1, kernel_size=1) for c in in_channels
                    )
                    for mi in self.mask_iou_preds:
                        nn.init.normal_(mi.weight, mean=0.0, std=0.01)
                        nn.init.constant_(mi.bias, 0.85)
            else:
                raise ValueError(
                    f"Unknown mask_tower_type={self.mask_tower_type!r}; choose 'dense' or 'stride_aware'"
                )
        else:
            self.proto = None
            self.mask_towers = None

        self.num_keypoints = max(0, int(num_keypoints))
        self.kpt_ch = int(kpt_ch)
        self.kpt_blocks = max(1, int(kpt_blocks))
        self.kpt_tower_type = str(kpt_tower_type or "stride_aware")
        self.box_to_kpt_enabled = bool(box_to_kpt) and self.num_keypoints > 0
        self.pose_oks_iou_enabled = bool(pose_oks_iou) and self.num_keypoints > 0
        self.pose_dcc_enabled = bool(pose_dcc) and self.num_keypoints > 0
        self.pose_hm_aux_enabled = bool(pose_hm_aux) and self.num_keypoints > 0
        self.pose_uncert_loss = str(pose_uncert_loss or "none").lower()
        if self.pose_uncert_loss != "none":
            raise ValueError(f"Unsupported pose_uncert_loss={pose_uncert_loss!r}; only 'none' is supported.")
        self.kpt_stems: Optional[nn.ModuleList] = None
        self.kpt_preds: Optional[nn.ModuleList] = None
        self.kpt_proxy_preds: Optional[nn.ModuleList] = None
        self.kpt_vis_preds: Optional[nn.ModuleList] = None
        self.kpt_pose_projs: Optional[nn.ModuleList] = None
        self.dcc: Optional[nn.Module] = None
        self.kpt_hm_aux: Optional[nn.Module] = None
        self.kpt_ctx_s16_to_s8: Optional[nn.Conv2d] = None
        self.kpt_ctx_s32_to_s16: Optional[nn.Conv2d] = None
        self.box_to_kpt: Optional[nn.ModuleList] = None
        self.kpt_oks_preds: Optional[nn.ModuleList] = None

        if self.num_keypoints > 0:
            from ly26.tasks.pose import (
                DynamicCoordinateClassifier,
                KeypointHeatmapAuxHead,
            )

            kc_ch = (
                self.kpt_ch
                if self.kpt_ch > 0
                else max(64, min(96, int(round((p3_in_ch // 2) / 16) * 16)))
            )
            self.kpt_ch = kc_ch
            k_stems = []
            if self.kpt_tower_type == "stride_aware":
                for idx, c in enumerate(head_in_channels):
                    orig_idx = idx + (1 if self.pose_p45_only else 0)
                    if orig_idx == 0:
                        k_stems.append(
                            nn.Sequential(
                                *[
                                    DWConvBlock(c if j == 0 else kc_ch, kc_ch, kernel_size=3, act_type=self.head_act)
                                    for j in range(self.kpt_blocks)
                                ]
                            )
                        )
                    else:
                        k_stems.append(
                            nn.Sequential(
                                *[
                                    ConvBNAct(c if j == 0 else kc_ch, kc_ch, kernel_size=3, act_type=self.head_act)
                                    for j in range(self.kpt_blocks)
                                ]
                            )
                        )
            elif self.kpt_tower_type == "stride_aware_v2":
                # Wide-RF 3-layer pose tower: 3x DW5x5 on P3 (104px RF), 3x dense 3x3 on P4/P5
                n_blk = max(3, self.kpt_blocks)
                for idx, c in enumerate(head_in_channels):
                    orig_idx = idx + (1 if self.pose_p45_only else 0)
                    if orig_idx == 0:
                        k_stems.append(
                            nn.Sequential(
                                *[
                                    DWConvBlock(c if j == 0 else kc_ch, kc_ch, kernel_size=5, act_type=self.head_act)
                                    for j in range(n_blk)
                                ]
                            )
                        )
                    else:
                        k_stems.append(
                            nn.Sequential(
                                *[
                                    ConvBNAct(c if j == 0 else kc_ch, kc_ch, kernel_size=3, act_type=self.head_act)
                                    for j in range(n_blk)
                                ]
                            )
                        )
            elif self.kpt_tower_type == "dw":
                for c in head_in_channels:
                    k_stems.append(
                        nn.Sequential(
                            *[
                                DWConvBlock(c if j == 0 else kc_ch, kc_ch, kernel_size=3, act_type=self.head_act)
                                for j in range(self.kpt_blocks)
                            ]
                        )
                    )
            elif self.kpt_tower_type == "dense":
                for c in head_in_channels:
                    k_stems.append(
                        nn.Sequential(
                            *[
                                ConvBNAct(c if j == 0 else kc_ch, kc_ch, kernel_size=3, act_type=self.head_act)
                                for j in range(self.kpt_blocks)
                            ]
                        )
                    )
            else:
                raise ValueError(
                    f"Unknown kpt_tower_type={self.kpt_tower_type!r}; choose 'stride_aware', 'stride_aware_v2', 'dw', or 'dense'"
                )
            self.kpt_stems = nn.ModuleList(k_stems)

            if self.pose_dcc_enabled:
                dcc_in = int(pose_dcc_in_ch) if int(pose_dcc_in_ch) > 0 else kc_ch
                self.pose_dcc_in_ch = dcc_in
                self.pose_dcc_feat_ch = int(pose_dcc_feat_ch)
                self.pose_dcc_bins = (int(pose_dcc_bins[0]), int(pose_dcc_bins[1]))
                self.kpt_proxy_preds = nn.ModuleList(
                    nn.Conv2d(kc_ch, self.num_keypoints * 2, kernel_size=1) for _ in head_in_channels
                )
                self.kpt_vis_preds = nn.ModuleList(
                    nn.Conv2d(kc_ch, self.num_keypoints, kernel_size=1) for _ in head_in_channels
                )
                self.kpt_pose_projs = nn.ModuleList(
                    nn.Conv2d(kc_ch, dcc_in, kernel_size=1) for _ in head_in_channels
                )
                for kp in self.kpt_proxy_preds:
                    nn.init.normal_(kp.weight, mean=0.0, std=0.01)
                    nn.init.zeros_(kp.bias)
                for kv in self.kpt_vis_preds:
                    nn.init.normal_(kv.weight, mean=0.0, std=0.01)
                    nn.init.zeros_(kv.bias)
                for pv in self.kpt_pose_projs:
                    nn.init.normal_(pv.weight, mean=0.0, std=0.02)
                    nn.init.zeros_(pv.bias)
                self.dcc = DynamicCoordinateClassifier(
                    in_channels=dcc_in,
                    num_keypoints=self.num_keypoints,
                    feat_channels=self.pose_dcc_feat_ch,
                    spe_channels=128,
                    num_bins=self.pose_dcc_bins,
                )
            else:
                self.pose_dcc_in_ch = 0
                self.pose_dcc_feat_ch = int(pose_dcc_feat_ch)
                self.pose_dcc_bins = (int(pose_dcc_bins[0]), int(pose_dcc_bins[1]))
                self.kpt_preds = nn.ModuleList(
                    nn.Conv2d(kc_ch, self.num_keypoints * 3, kernel_size=1) for _ in head_in_channels
                )
                for kp in self.kpt_preds:
                    nn.init.normal_(kp.weight, mean=0.0, std=0.01)
                    nn.init.zeros_(kp.bias)

            if not self.pose_p45_only and self.kpt_tower_type in ("stride_aware", "stride_aware_v2", "dw", "dense"):
                self.kpt_ctx_s16_to_s8 = nn.Conv2d(kc_ch, kc_ch, kernel_size=1, bias=True)
                nn.init.zeros_(self.kpt_ctx_s16_to_s8.weight)
                nn.init.zeros_(self.kpt_ctx_s16_to_s8.bias)
            if self.pose_p45_only or (self.kpt_tower_type == "stride_aware_v2" and len(head_in_channels) >= 3):
                self.kpt_ctx_s32_to_s16 = nn.Conv2d(kc_ch, kc_ch, kernel_size=1, bias=True)
                nn.init.zeros_(self.kpt_ctx_s32_to_s16.weight)
                nn.init.zeros_(self.kpt_ctx_s32_to_s16.bias)
            if self.box_to_kpt_enabled:
                self.box_to_kpt = nn.ModuleList(
                    nn.Conv2d(bw, kc_ch, kernel_size=1, bias=True) for bw in box_feat_widths
                )
                for b2k in self.box_to_kpt:
                    nn.init.zeros_(b2k.weight)
                    nn.init.zeros_(b2k.bias)
            if self.pose_oks_iou_enabled:
                self.kpt_oks_preds = nn.ModuleList(
                    nn.Conv2d(kc_ch, 1, kernel_size=1) for _ in head_in_channels
                )
                for ko in self.kpt_oks_preds:
                    nn.init.normal_(ko.weight, mean=0.0, std=0.01)
                    nn.init.constant_(ko.bias, 0.85)  # sigmoid(0.85) ~= 0.70 initial OKS
            if self.pose_hm_aux_enabled:
                self.kpt_hm_aux = KeypointHeatmapAuxHead(
                    in_channels=p3_in_ch,
                    num_keypoints=self.num_keypoints,
                    hidden_channels=128,
                    act_type=self.head_act,
                )

        self.is_obb = bool(is_obb)
        self.obb_angle_ch = int(obb_angle_ch)
        self.obb_angle_tower_type = str(obb_angle_tower_type or "stride_aware_strip")
        self.box_to_angle_enabled = bool(box_to_angle) and self.is_obb
        self.obb_iou_enabled = bool(obb_iou) and self.is_obb
        self.angle_stems: Optional[nn.ModuleList] = None
        self.angle_strip_ctx: Optional[nn.ModuleList] = None
        self.angle_preds: Optional[nn.ModuleList] = None
        self.angle_ctx_s32_to_s16: Optional[nn.Conv2d] = None
        self.angle_ctx_s16_to_s8: Optional[nn.Conv2d] = None
        self.box_to_angle: Optional[nn.ModuleList] = None
        self.obb_iou_preds: Optional[nn.ModuleList] = None
        if self.is_obb:
            ac_ch = self.obb_angle_ch if self.obb_angle_ch > 0 else 64
            self.obb_angle_ch = ac_ch
            a_stems = []
            if self.obb_angle_tower_type == "stride_aware_strip":
                for idx, c in enumerate(head_in_channels):
                    if idx == 0:
                        a_stems.append(
                            nn.Sequential(
                                DWConvBlock(c, ac_ch, kernel_size=5, act_type=self.head_act),
                                DWConvBlock(ac_ch, ac_ch, kernel_size=5, act_type=self.head_act),
                            )
                        )
                    else:
                        a_stems.append(
                            nn.Sequential(
                                ConvBNAct(c, ac_ch, kernel_size=3, act_type=self.head_act),
                                ConvBNAct(ac_ch, ac_ch, kernel_size=3, act_type=self.head_act),
                            )
                        )
                self.angle_strip_ctx = nn.ModuleList(
                    StripContext2D(ac_ch, k=11, act_type=self.head_act) for _ in head_in_channels
                )
            elif self.obb_angle_tower_type == "stride_aware":
                for idx, c in enumerate(head_in_channels):
                    if idx == 0:
                        a_stems.append(
                            nn.Sequential(
                                DWConvBlock(c, ac_ch, kernel_size=3, act_type=self.head_act),
                                DWConvBlock(ac_ch, ac_ch, kernel_size=3, act_type=self.head_act),
                            )
                        )
                    else:
                        a_stems.append(
                            nn.Sequential(
                                ConvBNAct(c, ac_ch, kernel_size=3, act_type=self.head_act),
                                ConvBNAct(ac_ch, ac_ch, kernel_size=3, act_type=self.head_act),
                            )
                        )
            elif self.obb_angle_tower_type == "dw":
                for c in head_in_channels:
                    a_stems.append(
                        nn.Sequential(
                            DWConvBlock(c, ac_ch, kernel_size=3, act_type=self.head_act),
                            DWConvBlock(ac_ch, ac_ch, kernel_size=3, act_type=self.head_act),
                        )
                    )
            elif self.obb_angle_tower_type == "dense":
                for c in head_in_channels:
                    a_stems.append(
                        nn.Sequential(
                            ConvBNAct(c, ac_ch, kernel_size=3, act_type=self.head_act),
                            ConvBNAct(ac_ch, ac_ch, kernel_size=3, act_type=self.head_act),
                        )
                    )
            else:
                raise ValueError(
                    f"Unknown obb_angle_tower_type={self.obb_angle_tower_type!r}; "
                    f"choose 'stride_aware_strip', 'stride_aware', 'dw', or 'dense'"
                )
            self.angle_stems = nn.ModuleList(a_stems)
            # Two numbers for the direction, so the angle has no jump at its limits
            self.angle_preds = nn.ModuleList(nn.Conv2d(ac_ch, 2, kernel_size=1) for _ in head_in_channels)
            for ap in self.angle_preds:
                nn.init.normal_(ap.weight, mean=0.0, std=0.01)
                with torch.no_grad():
                    ap.bias[0].fill_(1.0)
                    ap.bias[1].zero_()  # start without rotation
            if len(head_in_channels) >= 3:
                self.angle_ctx_s32_to_s16 = nn.Conv2d(ac_ch, ac_ch, kernel_size=1, bias=True)
                nn.init.zeros_(self.angle_ctx_s32_to_s16.weight)
                nn.init.zeros_(self.angle_ctx_s32_to_s16.bias)
            self.angle_ctx_s16_to_s8 = nn.Conv2d(ac_ch, ac_ch, kernel_size=1, bias=True)
            nn.init.zeros_(self.angle_ctx_s16_to_s8.weight)
            nn.init.zeros_(self.angle_ctx_s16_to_s8.bias)
            if self.box_to_angle_enabled:
                self.box_to_angle = nn.ModuleList(
                    nn.Conv2d(bw, ac_ch, kernel_size=1, bias=True) for bw in box_feat_widths
                )
                for b2a in self.box_to_angle:
                    nn.init.zeros_(b2a.weight)
                    nn.init.zeros_(b2a.bias)
            if self.obb_iou_enabled:
                self.obb_iou_preds = nn.ModuleList(nn.Conv2d(ac_ch, 1, kernel_size=1) for _ in head_in_channels)
                for oi in self.obb_iou_preds:
                    nn.init.normal_(oi.weight, mean=0.0, std=0.01)
                    nn.init.constant_(oi.bias, 0.85)  # sigmoid(0.85) ~= 0.70 initial ProbIoU

        self._init_biases()

    def _init_biases(self) -> None:
        box_heads = [box_seq[-1] for box_seq in self.box_towers]
        for box_head, cls_pred, stride in zip(box_heads, self.cls_preds, self.strides):
            nn.init.constant_(box_head.bias, 2.0)
            # Expected ~5 positive detections per 640x640 image spread over grid * classes
            prior = max(1e-5, min(0.01, 5.0 / (self.num_classes * (640.0 / stride) ** 2)))
            nn.init.constant_(cls_pred.bias, math.log(prior / (1.0 - prior)))

    def forward_raw(
        self, feats: Sequence[torch.Tensor], p2: Optional[torch.Tensor] = None
    ):
        p3_feat = feats[0]
        head_feats = feats[1:] if self.pose_p45_only else feats
        box_feats: Optional[List[torch.Tensor]] = None
        if self.p2_to_box is not None:
            assert p2 is not None, "p2 feature map required when p2_bridge='box'"
            b0 = self.box_towers[0][0](head_feats[0])
            p2_b = self.p2_to_box(p2)
            if p2_b.shape[-2:] != b0.shape[-2:]:
                p2_b = F.interpolate(p2_b, size=b0.shape[-2:], mode="nearest")
            bf0 = self.box_towers[0][1](b0 + p2_b)
            if self.box_to_mask is not None or self.box_to_kpt is not None or self.box_to_angle is not None:
                box_feats = [bf0] + [tower[1](tower[0](f)) for tower, f in zip(self.box_towers[1:], head_feats[1:])]
                box_outs = [tower[2](bf) for tower, bf in zip(self.box_towers, box_feats)]
            else:
                box_outs = [self.box_towers[0][2](bf0)] + [tower(f) for tower, f in zip(self.box_towers[1:], head_feats[1:])]
        elif self.box_to_mask is not None or self.box_to_kpt is not None or self.box_to_angle is not None:
            box_feats = [tower[1](tower[0](f)) for tower, f in zip(self.box_towers, head_feats)]
            box_outs = [tower[2](bf) for tower, bf in zip(self.box_towers, box_feats)]
        else:
            box_outs = [tower(f) for tower, f in zip(self.box_towers, head_feats)]
        cls_feats = [stem(f) for stem, f in zip(self.cls_stems, head_feats)]
        if self.ctx_s16_to_s8 is not None:
            ctx = self.ctx_s16_to_s8(cls_feats[1])
            ctx = F.interpolate(ctx, size=cls_feats[0].shape[-2:], mode="nearest")
            cls_feats[0] = cls_feats[0] + ctx
        cls_outs = [pred(cf) for pred, cf in zip(self.cls_preds, cls_feats)]
        if self.num_masks > 0 and self.proto is not None:
            miou_outs: Optional[List[torch.Tensor]] = None
            if self.mask_stems is not None and self.mask_preds is not None:
                mc_feats = [stem(f) for stem, f in zip(self.mask_stems, feats)]
                if self.box_to_mask is not None and box_feats is not None:
                    mc_feats = [
                        mf + tap(bf.detach() if self.training else bf)
                        for mf, tap, bf in zip(mc_feats, self.box_to_mask, box_feats)
                    ]
                if self.mask_ctx_s16_to_s8 is not None:
                    mctx = F.interpolate(
                        self.mask_ctx_s16_to_s8(mc_feats[1]),
                        size=mc_feats[0].shape[-2:],
                        mode="nearest",
                    )
                    mc_feats[0] = mc_feats[0] + mctx
                mc_outs = [pred(mf) for pred, mf in zip(self.mask_preds, mc_feats)]
                if self.mask_iou_preds is not None:
                    miou_outs = [pred(mf) for pred, mf in zip(self.mask_iou_preds, mc_feats)]
            else:
                assert self.mask_towers is not None
                mc_outs = [mt(f) for mt, f in zip(self.mask_towers, feats)]
                if self.mask_iou_preds is not None:
                    miou_outs = [pred(f) for pred, f in zip(self.mask_iou_preds, feats)]
            sem_logits: Optional[torch.Tensor] = None
            if isinstance(self.proto, FusedEdgeProtoTrunk):
                if self.training and self.proto.sem_aux is not None:
                    protos, sem_logits = self.proto(feats, p2=p2, return_sem=True)
                else:
                    protos = self.proto(feats, p2=p2, return_sem=False)
            elif isinstance(self.proto, MultiScaleProtoNet):
                protos = self.proto(feats, p2=p2)
            else:
                protos = self.proto(feats[0])
            if self.training:
                if miou_outs is not None:
                    return box_outs, cls_outs, mc_outs, protos, sem_logits, miou_outs
                if sem_logits is not None:
                    return box_outs, cls_outs, mc_outs, protos, sem_logits
                return box_outs, cls_outs, mc_outs, protos
            if miou_outs is not None:
                return box_outs, cls_outs, mc_outs, protos, miou_outs
            return box_outs, cls_outs, mc_outs, protos
        if self.num_keypoints > 0 and self.kpt_stems is not None:
            kpt_feats = [stem(f) for stem, f in zip(self.kpt_stems, head_feats)]
            if self.box_to_kpt is not None and box_feats is not None:
                kpt_feats = [
                    kf + tap(bf.detach() if self.training else bf)
                    for kf, tap, bf in zip(kpt_feats, self.box_to_kpt, box_feats)
                ]
            if self.kpt_ctx_s32_to_s16 is not None:
                src_i, dst_i = (1, 0) if self.pose_p45_only else (2, 1)
                kctx32 = F.interpolate(
                    self.kpt_ctx_s32_to_s16(kpt_feats[src_i]),
                    size=kpt_feats[dst_i].shape[-2:],
                    mode="nearest",
                )
                kpt_feats[dst_i] = kpt_feats[dst_i] + kctx32
            if self.kpt_ctx_s16_to_s8 is not None and not self.pose_p45_only:
                kctx = F.interpolate(
                    self.kpt_ctx_s16_to_s8(kpt_feats[1]),
                    size=kpt_feats[0].shape[-2:],
                    mode="nearest",
                )
                kpt_feats[0] = kpt_feats[0] + kctx

            kpt_oks_outs = (
                [pred(kf) for pred, kf in zip(self.kpt_oks_preds, kpt_feats)]
                if self.kpt_oks_preds is not None
                else None
            )
            kpt_hm_logits = (
                self.kpt_hm_aux(p3_feat)
                if (self.training and self.kpt_hm_aux is not None)
                else None
            )

            if self.pose_dcc_enabled:
                assert self.kpt_vis_preds is not None and self.kpt_pose_projs is not None
                kpt_vis_outs = [pred(kf) for pred, kf in zip(self.kpt_vis_preds, kpt_feats)]
                kpt_pose_vecs = [proj(kf) for proj, kf in zip(self.kpt_pose_projs, kpt_feats)]
                if self.training:
                    assert self.kpt_proxy_preds is not None
                    kpt_proxy_outs = [pred(kf) for pred, kf in zip(self.kpt_proxy_preds, kpt_feats)]
                    return (
                        box_outs,
                        cls_outs,
                        kpt_proxy_outs,
                        kpt_vis_outs,
                        kpt_pose_vecs,
                        kpt_oks_outs,
                        kpt_hm_logits,
                    )
                if kpt_oks_outs is not None:
                    return box_outs, cls_outs, kpt_pose_vecs, kpt_vis_outs, kpt_oks_outs
                return box_outs, cls_outs, kpt_pose_vecs, kpt_vis_outs

            assert self.kpt_preds is not None
            kpt_outs = [pred(kf) for pred, kf in zip(self.kpt_preds, kpt_feats)]
            if self.training:
                if kpt_hm_logits is not None:
                    return box_outs, cls_outs, kpt_outs, kpt_oks_outs, None, kpt_hm_logits
                return box_outs, cls_outs, kpt_outs, kpt_oks_outs, None
            if kpt_oks_outs is not None:
                return box_outs, cls_outs, kpt_outs, kpt_oks_outs
            return box_outs, cls_outs, kpt_outs
        if self.is_obb and self.angle_stems is not None and self.angle_preds is not None:
            ang_feats = [stem(f) for stem, f in zip(self.angle_stems, head_feats)]
            if self.angle_strip_ctx is not None:
                ang_feats = [sc(af) for sc, af in zip(self.angle_strip_ctx, ang_feats)]
            if self.box_to_angle is not None and box_feats is not None:
                ang_feats = [
                    af + tap(bf.detach() if self.training else bf)
                    for af, tap, bf in zip(ang_feats, self.box_to_angle, box_feats)
                ]
            if self.angle_ctx_s32_to_s16 is not None and len(ang_feats) >= 3:
                actx32 = F.interpolate(
                    self.angle_ctx_s32_to_s16(ang_feats[2]),
                    size=ang_feats[1].shape[-2:],
                    mode="nearest",
                )
                ang_feats[1] = ang_feats[1] + actx32
            if self.angle_ctx_s16_to_s8 is not None and len(ang_feats) >= 2:
                actx = F.interpolate(
                    self.angle_ctx_s16_to_s8(ang_feats[1]),
                    size=ang_feats[0].shape[-2:],
                    mode="nearest",
                )
                ang_feats[0] = ang_feats[0] + actx
            ang_outs = [pred(af) for pred, af in zip(self.angle_preds, ang_feats)]
            if self.obb_iou_preds is not None:
                oi_outs = [pred(af) for pred, af in zip(self.obb_iou_preds, ang_feats)]
                return box_outs, cls_outs, ang_outs, oi_outs
            return box_outs, cls_outs, ang_outs
        return box_outs, cls_outs

    def decode(
        self,
        box_outs: Sequence[torch.Tensor],
        cls_outs: Sequence[torch.Tensor],
        mc_outs: Optional[Sequence[torch.Tensor]] = None,
        protos: Optional[torch.Tensor] = None,
        miou_outs: Optional[Sequence[torch.Tensor]] = None,
        kpt_outs: Optional[Sequence[torch.Tensor]] = None,
        kpt_oks_outs: Optional[Sequence[torch.Tensor]] = None,
        kpt_pose_vecs: Optional[Sequence[torch.Tensor]] = None,
        kpt_vis_outs: Optional[Sequence[torch.Tensor]] = None,
        ang_outs: Optional[Sequence[torch.Tensor]] = None,
        obb_iou_outs: Optional[Sequence[torch.Tensor]] = None,
    ):
        """Decode multi-scale raw tensors in FP32."""
        device = box_outs[0].device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            anchors, stride_tensors = cell_centers([x.shape[-2:] for x in box_outs], self.strides, device)
            box_cat = torch.cat([x.flatten(2) for x in box_outs], dim=2).float()  # [B, 4, N]
            cls_cat = torch.cat([x.flatten(2) for x in cls_outs], dim=2).float()  # [B, C, N]

            ltrb = (box_cat if self.signed_ltrb else F.relu(box_cat)).transpose(1, 2)  # [B, N, 4]
            scores = cls_cat.sigmoid().transpose(1, 2)                             # [B, N, C]
            if ang_outs is not None:
                from ly26.tasks.obb import decode_obb_ltrb_angle

                ang_cat = torch.cat([x.flatten(2) for x in ang_outs], dim=2).float().transpose(1, 2)  # [B, N, 1]
                obbs = decode_obb_ltrb_angle(ltrb, ang_cat, anchors.unsqueeze(0), stride_tensors.unsqueeze(0))
                if obb_iou_outs is not None:
                    oi_cat = torch.cat([x.flatten(2) for x in obb_iou_outs], dim=2).float().sigmoid().transpose(1, 2)
                    return obbs, scores, oi_cat
                return obbs, scores
            boxes_xyxy = boxes_from_distances(ltrb, anchors.unsqueeze(0), stride_tensors.unsqueeze(0))
            if mc_outs is not None and protos is not None:
                mc_cat = torch.cat([x.flatten(2) for x in mc_outs], dim=2).float().transpose(1, 2)  # [B, N, M]
                if miou_outs is not None:
                    miou_cat = torch.cat([x.flatten(2) for x in miou_outs], dim=2).float().sigmoid().transpose(1, 2)  # [B, N, 1]
                    return boxes_xyxy, scores, mc_cat, protos.float(), miou_cat
                return boxes_xyxy, scores, mc_cat, protos.float()
            if kpt_pose_vecs is not None and kpt_vis_outs is not None:
                pvec_cat = torch.cat([x.flatten(2) for x in kpt_pose_vecs], dim=2).float().transpose(1, 2)  # [B, N, C_p]
                kvis_cat = torch.cat([x.flatten(2) for x in kpt_vis_outs], dim=2).float().sigmoid().transpose(1, 2)  # [B, N, K]
                if kpt_oks_outs is not None:
                    oks_cat = torch.cat([x.flatten(2) for x in kpt_oks_outs], dim=2).float().sigmoid().transpose(1, 2)  # [B, N, 1]
                    return boxes_xyxy, scores, pvec_cat, kvis_cat, oks_cat
                return boxes_xyxy, scores, pvec_cat, kvis_cat
            if kpt_outs is not None:
                bs = box_outs[0].shape[0]
                kpt_cat = torch.cat([x.flatten(2) for x in kpt_outs], dim=2).float().transpose(1, 2)  # [B, N, K*3]
                kpt_view = kpt_cat.view(bs, -1, self.num_keypoints, 3)
                kpt_xy = (kpt_view[..., :2] * 2.0 + anchors.view(1, -1, 1, 2)) * stride_tensors.view(1, -1, 1, 1)
                kpt_vis = kpt_view[..., 2:3].sigmoid()
                keypoints = torch.cat((kpt_xy, kpt_vis), dim=-1)                   # [B, N, K, 3]
                if kpt_oks_outs is not None:
                    oks_cat = torch.cat([x.flatten(2) for x in kpt_oks_outs], dim=2).float().sigmoid().transpose(1, 2)  # [B, N, 1]
                    return boxes_xyxy, scores, keypoints, oks_cat
                return boxes_xyxy, scores, keypoints
        return boxes_xyxy, scores

    def forward(self, feats: Sequence[torch.Tensor], p2: Optional[torch.Tensor] = None):
        raw = self.forward_raw(feats, p2=p2)
        if self.training:
            return raw
        if self.num_masks > 0:
            if len(raw) == 5:
                box_outs, cls_outs, mc_outs, protos, miou_outs = raw
                return self.decode(box_outs, cls_outs, mc_outs=mc_outs, protos=protos, miou_outs=miou_outs)
            box_outs, cls_outs, mc_outs, protos = raw
            return self.decode(box_outs, cls_outs, mc_outs=mc_outs, protos=protos)
        if self.num_keypoints > 0:
            if self.pose_dcc_enabled:
                if len(raw) == 5:
                    box_outs, cls_outs, kpt_pose_vecs, kpt_vis_outs, kpt_oks_outs = raw
                    return self.decode(
                        box_outs, cls_outs,
                        kpt_pose_vecs=kpt_pose_vecs, kpt_vis_outs=kpt_vis_outs, kpt_oks_outs=kpt_oks_outs,
                    )
                box_outs, cls_outs, kpt_pose_vecs, kpt_vis_outs = raw
                return self.decode(box_outs, cls_outs, kpt_pose_vecs=kpt_pose_vecs, kpt_vis_outs=kpt_vis_outs)
            if len(raw) == 4:
                box_outs, cls_outs, kpt_outs, kpt_oks_outs = raw
                return self.decode(box_outs, cls_outs, kpt_outs=kpt_outs, kpt_oks_outs=kpt_oks_outs)
            box_outs, cls_outs, kpt_outs = raw
            return self.decode(box_outs, cls_outs, kpt_outs=kpt_outs)
        if self.is_obb:
            if len(raw) == 4:
                box_outs, cls_outs, ang_outs, oi_outs = raw
                return self.decode(box_outs, cls_outs, ang_outs=ang_outs, obb_iou_outs=oi_outs)
            box_outs, cls_outs, ang_outs = raw
            return self.decode(box_outs, cls_outs, ang_outs=ang_outs)
        box_outs, cls_outs = raw
        return self.decode(box_outs, cls_outs)


# =============================================================================
# 6. Full LibreYOLO26 Model
# =============================================================================

def _parse_neck_channels(raw: str | Sequence[int] | None, fallback: Tuple[int, int, int]) -> Tuple[int, int, int]:
    if not raw:
        return fallback
    if isinstance(raw, str):
        vals = [int(v.strip()) for v in raw.split(",") if v.strip()]
    else:
        vals = [int(v) for v in raw]
    if len(vals) != 3:
        raise ValueError(f"neck_channels must have 3 ints (P3,P4,P5), got {raw!r}")
    return (vals[0], vals[1], vals[2])


def _parse_optional_triad(raw: str | Sequence[int] | None, name: str) -> Optional[Tuple[int, int, int]]:
    if not raw:
        return None
    if isinstance(raw, str):
        vals = [int(v.strip()) for v in raw.split(",") if v.strip()]
    else:
        vals = [int(v) for v in raw]
    if len(vals) != 3:
        raise ValueError(f"{name} must have 3 ints (P3,P4,P5), got {raw!r}")
    return (vals[0], vals[1], vals[2])


def _parse_optional_quad(raw: str | Sequence[int] | None, name: str) -> Optional[Tuple[int, int, int, int]]:
    if not raw:
        return None
    if isinstance(raw, str):
        vals = [int(v.strip()) for v in raw.split(",") if v.strip()]
    else:
        vals = [int(v) for v in raw]
    if len(vals) != 4:
        raise ValueError(f"{name} must have 4 ints (fpn4,fpn3,pan4,pan5), got {raw!r}")
    return (vals[0], vals[1], vals[2], vals[3])


class LibreYOLO26(nn.Module):
    """The whole model: HGNetv2, the neck and the head of the task."""

    def __init__(
        self,
        size: str = "l",
        num_classes: int = 80,
        pretrained: bool = True,
        head_type: str = "dw",
        freeze_stem: bool = True,
        backbone_override: str = "",
        p2_fusion: bool = False,
        drop_path_rate: float = 0.0,
        neck_type: str = "csp",
        neck_act: str = "silu",
        neck_depth: Optional[int] = None,
        neck_channels: Optional[Tuple[int, int, int]] = None,
        p5_context: str = "none",
        neck_down: str = "conv",
        sppf_shortcut: bool = False,
        pan_p5_context: str = "none",
        p4_context: str = "none",
        pan_p4_context: str = "none",
        p4_attn_depth: int = 2,
        p5_attn_depth: int = 1,
        neck_hypergraph: bool = False,
        signed_ltrb: bool = False,
        strip_lab: bool = False,
        lab_anneal_epochs: int = 0,
        normalize_input: bool = True,
        backbone_ckpt: str = "",
        task: str = "det",
        num_masks: int = 32,
        proto_fusion: str = "v3_edge",
        proto_ch: int = 0,
        proto_block: str = "hybrid",
        mask_ch: int = 0,
        mask_tower_type: str = "dense",
        box_to_mask: bool = False,
        sem_aux: bool = False,
        mask_iou: bool = False,
        num_keypoints: int = 17,
        kpt_ch: int = 0,
        kpt_blocks: int = 2,
        kpt_tower_type: str = "stride_aware",
        box_to_kpt: bool = False,
        pose_oks_iou: bool = False,
        pose_uncert_loss: str = "none",
        pose_p45_only: bool = False,
        pose_dcc: bool = False,
        pose_dcc_in_ch: int = 0,
        pose_dcc_feat_ch: int = 128,
        pose_dcc_bins: str | Sequence[int] = "192,256",
        pose_hm_aux: bool = False,
        obb_angle_ch: int = 48,
        obb_angle_tower_type: str = "stride_aware",
        box_to_angle: bool = False,
        obb_iou: bool = False,
        dense_p45: bool = False,
        pan5_hidden: int = 0,
        head_act: str = "silu",
        dense_p45_cls: bool = False,
        head_cls_widths: Optional[str | Sequence[int]] = None,
        head_box_widths: Optional[str | Sequence[int]] = None,
        fast_stem: bool = False,
        fast_stem_act: str = "relu",
        fast_stem_mid_ch: int = 32,
        fast_stem_refine: bool = False,
        backbone_trim_s2: int = 0,
        csp_shortcut: bool = False,
        neck_up4_mode: str = "nearest",
        neck_stage_depths: Optional[str | Sequence[int]] = None,
        head_p3_dw_k: int = 3,
        p2_bridge: str = "none",
        neck_drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        size = resolve_size(size)
        if size not in MODEL_SPECS:
            raise ValueError(f"Unknown size={size!r}; choose from {list(MODEL_SPECS)}")
        if task not in ("det", "seg", "pose", "obb"):
            raise ValueError(f"Unknown task={task!r}; choose 'det', 'seg', 'pose', or 'obb'")
        if p2_bridge not in ("none", "box", "n3_fact"):
            raise ValueError(f"Unknown p2_bridge={p2_bridge!r}; choose 'none', 'box', or 'n3_fact'")
        self.spec = MODEL_SPECS[size]
        self.size = size
        self.task = task
        self.num_masks = int(num_masks) if task == "seg" else 0
        self.proto_fusion = str(proto_fusion or "v3_edge")
        self.proto_ch = int(proto_ch)
        self.proto_block = str(proto_block or "hybrid")
        self.mask_ch = int(mask_ch)
        self.mask_tower_type = str(mask_tower_type or "dense")
        self.box_to_mask = bool(box_to_mask) and task == "seg"
        self.sem_aux = bool(sem_aux) and task == "seg"
        self.mask_iou = bool(mask_iou) and task == "seg"
        self.num_keypoints = int(num_keypoints) if task == "pose" else 0
        self.kpt_ch = int(kpt_ch)
        self.kpt_blocks = max(1, int(kpt_blocks))
        self.kpt_tower_type = str(kpt_tower_type or "stride_aware")
        self.box_to_kpt = bool(box_to_kpt) and task == "pose"
        self.pose_oks_iou = bool(pose_oks_iou) and task == "pose"
        self.pose_p45_only = bool(pose_p45_only) and task == "pose"
        self.pose_dcc = bool(pose_dcc) and task == "pose"
        self.pose_dcc_in_ch = int(pose_dcc_in_ch) if self.pose_dcc else 0
        self.pose_dcc_feat_ch = int(pose_dcc_feat_ch)
        from ly26.tasks.pose import parse_dcc_bins

        self.pose_dcc_bins = parse_dcc_bins(pose_dcc_bins)
        self.pose_hm_aux = bool(pose_hm_aux) and task == "pose"
        self.obb_angle_ch = int(obb_angle_ch) if task == "obb" else 0
        self.obb_angle_tower_type = str(obb_angle_tower_type or "stride_aware")
        self.box_to_angle = bool(box_to_angle) and task == "obb"
        self.obb_iou = bool(obb_iou) and task == "obb"
        self.pose_uncert_loss = (
            "none"
            if (self.pose_dcc or task != "pose")
            else str(pose_uncert_loss or "none").lower()
        )
        self.num_classes = num_classes
        self.head_type = head_type
        self.head_act = str(head_act or "silu")
        self.dense_p45_cls = bool(dense_p45_cls)
        self.head_cls_widths = _parse_optional_triad(head_cls_widths, "head_cls_widths")
        self.head_box_widths = _parse_optional_triad(head_box_widths, "head_box_widths")
        self.head_p3_dw_k = int(head_p3_dw_k)
        self.p2_bridge = str(p2_bridge or "none")
        self.fast_stem = bool(fast_stem)
        self.fast_stem_act = str(fast_stem_act or "relu")
        self.fast_stem_mid_ch = int(fast_stem_mid_ch)
        self.fast_stem_refine = bool(fast_stem_refine)
        self.backbone_trim_s2 = max(0, int(backbone_trim_s2))
        self.backbone_name = backbone_override or self.spec.backbone_name
        self.p2_fusion = p2_fusion
        self.drop_path_rate = float(drop_path_rate)
        self.neck_type = neck_type
        self.neck_act = neck_act
        self.neck_depth = int(neck_depth) if neck_depth is not None and neck_depth > 0 else self.spec.neck_depth
        self.neck_stage_depths = _parse_optional_quad(neck_stage_depths, "neck_stage_depths")
        self.neck_channels = _parse_neck_channels(neck_channels, self.spec.neck_channels)
        self.csp_shortcut = bool(csp_shortcut)
        self.neck_up4_mode = str(neck_up4_mode or "nearest")
        self.neck_drop_path = float(neck_drop_path)
        self.p5_context = p5_context
        self.neck_down = neck_down
        self.sppf_shortcut = bool(sppf_shortcut)
        self.pan_p5_context = pan_p5_context
        self.p4_context = p4_context
        self.pan_p4_context = pan_p4_context
        self.p4_attn_depth = max(1, int(p4_attn_depth))
        self.p5_attn_depth = max(1, int(p5_attn_depth))
        self.neck_hypergraph = bool(neck_hypergraph)
        self.signed_ltrb = bool(signed_ltrb)
        self.strip_lab = bool(strip_lab)
        self.lab_anneal_epochs = max(0, int(lab_anneal_epochs))

        self.normalize_input = bool(normalize_input)
        self.backbone_ckpt = str(backbone_ckpt or "")
        self.backbone = HGNetv2Backbone(
            model_name=self.backbone_name,
            pretrained=pretrained,
            freeze_stem=freeze_stem,
            normalize_input=self.normalize_input,
            drop_path_rate=self.drop_path_rate,
            strip_lab=self.strip_lab,
            lab_anneal_epochs=self.lab_anneal_epochs,
            backbone_ckpt=self.backbone_ckpt,
            fast_stem=self.fast_stem,
            fast_stem_act=self.fast_stem_act,
            fast_stem_mid_ch=self.fast_stem_mid_ch,
            fast_stem_refine=self.fast_stem_refine,
            backbone_trim_s2=self.backbone_trim_s2,
        )
        # Backbone returns (P2, P3, P4, P5); detector neck consumes (P3, P4, P5) + optional P2 SPD fusion
        in_p345 = (
            self.backbone.channels[1],
            self.backbone.channels[2],
            self.backbone.channels[3],
        )
        self.neck = CSPPAFPNNeck(
            in_channels=in_p345,
            out_channels=self.neck_channels,
            depth=self.neck_depth,
            p2_in_channels=self.backbone.channels[0] if p2_fusion else 0,
            block_type=self.neck_type,
            act_type=self.neck_act,
            p5_context=self.p5_context,
            neck_down=self.neck_down,
            sppf_shortcut=self.sppf_shortcut,
            pan_p5_context=self.pan_p5_context,
            p4_context=self.p4_context,
            pan_p4_context=self.pan_p4_context,
            p4_attn_depth=self.p4_attn_depth,
            p5_attn_depth=self.p5_attn_depth,
            neck_hypergraph=self.neck_hypergraph,
            csp_shortcut=self.csp_shortcut,
            neck_up4_mode=self.neck_up4_mode,
            stage_depths=self.neck_stage_depths,
            p2_n3_in_channels=self.backbone.channels[0] if self.p2_bridge == "n3_fact" else 0,
            neck_drop_path=self.neck_drop_path,
        )
        self.head = DecoupledDetectHead(
            in_channels=self.neck_channels,
            num_classes=num_classes,
            head_type=head_type,
            num_masks=self.num_masks,
            proto_fusion=self.proto_fusion,
            proto_ch=self.proto_ch,
            proto_block=self.proto_block,
            p2_channels=self.backbone.channels[0] if (self.num_masks > 0 and self.proto_fusion in ("p2p3p4", "v3_edge")) else 0,
            mask_ch=self.mask_ch,
            mask_tower_type=self.mask_tower_type,
            box_to_mask=self.box_to_mask,
            sem_aux=self.sem_aux,
            mask_iou=self.mask_iou,
            signed_ltrb=self.signed_ltrb,
            head_act=self.head_act,
            dense_p45_cls=self.dense_p45_cls,
            head_cls_widths=self.head_cls_widths,
            head_box_widths=self.head_box_widths,
            head_p3_dw_k=self.head_p3_dw_k,
            p2_box_channels=self.backbone.channels[0] if self.p2_bridge == "box" else 0,
            num_keypoints=self.num_keypoints,
            kpt_ch=self.kpt_ch,
            kpt_blocks=self.kpt_blocks,
            kpt_tower_type=self.kpt_tower_type,
            box_to_kpt=self.box_to_kpt,
            pose_oks_iou=self.pose_oks_iou,
            pose_uncert_loss=self.pose_uncert_loss,
            pose_p45_only=self.pose_p45_only,
            pose_dcc=self.pose_dcc,
            pose_dcc_in_ch=self.pose_dcc_in_ch,
            pose_dcc_feat_ch=self.pose_dcc_feat_ch,
            pose_dcc_bins=self.pose_dcc_bins,
            pose_hm_aux=self.pose_hm_aux,
            is_obb=(self.task == "obb"),
            obb_angle_ch=self.obb_angle_ch,
            obb_angle_tower_type=self.obb_angle_tower_type,
            box_to_angle=self.box_to_angle,
            obb_iou=self.obb_iou,
        )
        if self.task == "obb":
            self.obb_angle_ch = self.head.obb_angle_ch
        if self.task == "pose":
            self.kpt_ch = self.head.kpt_ch
            if self.pose_dcc:
                self.pose_dcc_in_ch = self.head.pose_dcc_in_ch

        self.dense_p45 = bool(dense_p45)
        self.pan5_hidden = int(pan5_hidden)
        c3, c4, c5 = self.neck_channels
        if self.pan5_hidden:
            if neck_type != "csp" or self.pan5_hidden < 16:
                raise ValueError("pan5_hidden requires a CSP neck and at least 16 channels")
            pan5_d = self.neck_stage_depths[3] if self.neck_stage_depths is not None else self.neck_depth
            self.neck.pan_p5 = CSPStage(c4 + c5, c5, depth=pan5_d,
                                        shortcut=self.csp_shortcut,
                                        expansion=self.pan5_hidden / c5, act_type=self.neck_act)
        if self.dense_p45:
            if head_type != "dw_cls" or neck_down != "scdown":
                raise ValueError("dense_p45 requires dw_cls and scdown")
            self.neck.down_p4 = ConvBNAct(c4, c4, kernel_size=3, stride=2, act_type=self.neck_act)
            p45_pairs = ((0, c4), (1, c5)) if self.pose_p45_only else ((1, c4), (2, c5))
            for i, channels in p45_pairs:
                width = self.head.cls_preds[i].in_channels
                self.head.cls_stems[i] = nn.Sequential(
                    ConvBNAct(channels, width, kernel_size=3, act_type=self.head_act),
                    ConvBNAct(width, width, kernel_size=3, act_type=self.head_act),
                )

    def forward_features(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The feature maps P2 to P5 of the backbone."""
        return self.backbone(x)

    def forward_raw(
        self, x: torch.Tensor
    ):
        """Return multi-scale raw outputs regardless of training/eval mode (used by KD teacher & export)."""
        p2, p3, p4, p5 = self.backbone(x)
        neck_feats = self.neck((p3, p4, p5), p2=p2 if (self.p2_fusion or self.p2_bridge == "n3_fact") else None)
        need_p2 = (self.num_masks > 0 and self.proto_fusion in ("p2p3p4", "v3_edge")) or self.p2_bridge == "box"
        return self.head.forward_raw(neck_feats, p2=p2 if need_p2 else None)

    def forward(self, x: torch.Tensor):
        p2, p3, p4, p5 = self.backbone(x)
        neck_feats = self.neck((p3, p4, p5), p2=p2 if (self.p2_fusion or self.p2_bridge == "n3_fact") else None)
        need_p2 = (self.num_masks > 0 and self.proto_fusion in ("p2p3p4", "v3_edge")) or self.p2_bridge == "box"
        return self.head(neck_feats, p2=p2 if need_p2 else None)

    def set_lab_anneal_alpha(self, alpha: float) -> None:
        self.backbone.set_lab_anneal_alpha(alpha)

    def fuse(self) -> "LibreYOLO26":
        fuse_model(self)
        return self

    def param_summary(self) -> Dict[str, int]:
        bb = sum(p.numel() for p in self.backbone.parameters())
        nk = sum(p.numel() for p in self.neck.parameters())
        hd = sum(p.numel() for p in self.head.parameters())
        return {"total": bb + nk + hd, "backbone": bb, "neck": nk, "head": hd}


class CleanExportWrapper(nn.Module):
    """The model as it is exported to ONNX: merged layers, fixed cell centers, and boxes in pixels."""

    def __init__(self, model: LibreYOLO26, imgsz: int = 640, include_norm: bool = True) -> None:
        super().__init__()
        self.model = copy.deepcopy(model).eval()
        self.model.fuse()
        self.model.backbone.normalize_input = bool(include_norm) and bool(model.backbone.normalize_input)
        self.signed_ltrb = bool(getattr(self.model.head, "signed_ltrb", False))

        strides = self.model.head.strides
        centers, cell_strides = cell_centers([(imgsz // s, imgsz // s) for s in strides], strides)
        self.register_buffer("anchors_t", centers.T.unsqueeze(0))
        self.register_buffer("strides_t", cell_strides.T.unsqueeze(0))

    def forward(self, x: torch.Tensor):
        raw = self.model.forward_raw(x)
        miou_outs = None
        kpt_outs = None
        kpt_oks_outs = None
        kpt_pose_vecs = None
        kpt_vis_outs = None
        ang_outs = None
        oi_outs = None
        if self.model.num_masks > 0:
            if len(raw) == 5:
                box_outs, cls_outs, mc_outs, protos, miou_outs = raw
            else:
                box_outs, cls_outs, mc_outs, protos = raw
        elif self.model.num_keypoints > 0:
            mc_outs, protos = None, None
            if getattr(self.model, "pose_dcc", False):
                if len(raw) == 5:
                    box_outs, cls_outs, kpt_pose_vecs, kpt_vis_outs, kpt_oks_outs = raw
                else:
                    box_outs, cls_outs, kpt_pose_vecs, kpt_vis_outs = raw
            elif len(raw) == 4:
                box_outs, cls_outs, kpt_outs, kpt_oks_outs = raw
            else:
                box_outs, cls_outs, kpt_outs = raw
        elif getattr(self.model, "task", "det") == "obb":
            mc_outs, protos = None, None
            if len(raw) == 4:
                box_outs, cls_outs, ang_outs, oi_outs = raw
            else:
                box_outs, cls_outs, ang_outs = raw
        else:
            box_outs, cls_outs = raw
            mc_outs, protos = None, None
        b = x.shape[0]
        box_flat = torch.cat([o.reshape(b, 4, -1) for o in box_outs], dim=2)
        cls_flat = torch.cat([o.reshape(b, self.model.head.num_classes, -1) for o in cls_outs], dim=2)
        ltrb = box_flat if self.signed_ltrb else F.relu(box_flat)
        scores = cls_flat.sigmoid().transpose(1, 2)
        if ang_outs is not None:
            from ly26.tasks.obb import decode_obb_ltrb_angle, decode_obb_ltrb_uv

            ang_ch = int(self.model.head.angle_preds[0].out_channels)
            ang_flat = torch.cat([o.reshape(b, ang_ch, -1) for o in ang_outs], dim=2).transpose(1, 2)
            if ang_ch == 2:
                obbs = decode_obb_ltrb_uv(
                    ltrb.transpose(1, 2),
                    ang_flat,
                    self.anchors_t.transpose(1, 2),
                    self.strides_t.transpose(1, 2),
                    return_cs=False,
                )
            else:
                obbs = decode_obb_ltrb_angle(
                    ltrb.transpose(1, 2),
                    ang_flat,
                    self.anchors_t.transpose(1, 2),
                    self.strides_t.transpose(1, 2),
                )
            if oi_outs is not None:
                oi_flat = torch.cat([o.reshape(b, 1, -1) for o in oi_outs], dim=2).sigmoid().transpose(1, 2)
                return obbs, scores, oi_flat
            return obbs, scores
        boxes = boxes_from_distances(ltrb, self.anchors_t, self.strides_t, dim=1).transpose(1, 2)
        if mc_outs is not None and protos is not None:
            mc_flat = torch.cat([o.reshape(b, self.model.num_masks, -1) for o in mc_outs], dim=2).transpose(1, 2)
            if miou_outs is not None:
                miou_flat = torch.cat([o.reshape(b, 1, -1) for o in miou_outs], dim=2).sigmoid().transpose(1, 2)
                return boxes, scores, mc_flat, protos, miou_flat
            return boxes, scores, mc_flat, protos
        if kpt_pose_vecs is not None and kpt_vis_outs is not None:
            pvec_ch = self.model.pose_dcc_in_ch
            num_k = self.model.num_keypoints
            pvec_flat = torch.cat([o.reshape(b, pvec_ch, -1) for o in kpt_pose_vecs], dim=2).transpose(1, 2)
            kvis_flat = torch.cat([o.reshape(b, num_k, -1) for o in kpt_vis_outs], dim=2).sigmoid().transpose(1, 2)
            if kpt_oks_outs is not None:
                oks_flat = torch.cat([o.reshape(b, 1, -1) for o in kpt_oks_outs], dim=2).sigmoid().transpose(1, 2)
                return boxes, scores, pvec_flat, kvis_flat, oks_flat
            return boxes, scores, pvec_flat, kvis_flat
        if kpt_outs is not None:
            num_k = self.model.num_keypoints
            kpt_flat = torch.cat([o.reshape(b, num_k * 3, -1) for o in kpt_outs], dim=2)  # [B, 3K, N]
            kpt_view = kpt_flat.reshape(b, num_k, 3, -1)
            kpt_xy = (kpt_view[:, :, :2, :] * 2.0 + self.anchors_t.unsqueeze(1)) * self.strides_t.unsqueeze(1)
            kpt_vis = kpt_view[:, :, 2:3, :].sigmoid()
            keypoints = torch.cat((kpt_xy, kpt_vis), dim=2).permute(0, 3, 1, 2)          # [B, N, K, 3]
            if kpt_oks_outs is not None:
                oks_flat = torch.cat([o.reshape(b, 1, -1) for o in kpt_oks_outs], dim=2).sigmoid().transpose(1, 2)
                return boxes, scores, keypoints, oks_flat
            return boxes, scores, keypoints
        return boxes, scores


# =============================================================================
# 7. Geometry, Task-Aligned Assigner (TAL), CIoU and box losses
# =============================================================================

def bbox_nwd_xyxy(
    box1: torch.Tensor, box2: torch.Tensor, c: float = 12.8, eps: float = 1e-7
) -> torch.Tensor:
    """Normalized Gaussian Wasserstein Distance similarity in [0, 1] between pixel xyxy boxes."""
    cx1 = 0.5 * (box1[..., 0] + box1[..., 2])
    cy1 = 0.5 * (box1[..., 1] + box1[..., 3])
    w1 = (box1[..., 2] - box1[..., 0]).clamp(min=eps)
    h1 = (box1[..., 3] - box1[..., 1]).clamp(min=eps)
    cx2 = 0.5 * (box2[..., 0] + box2[..., 2])
    cy2 = 0.5 * (box2[..., 1] + box2[..., 3])
    w2 = (box2[..., 2] - box2[..., 0]).clamp(min=eps)
    h2 = (box2[..., 3] - box2[..., 1]).clamp(min=eps)
    w2_sq = (cx1 - cx2).pow(2) + (cy1 - cy2).pow(2) + 0.25 * ((w1 - w2).pow(2) + (h1 - h2).pow(2))
    return torch.exp(-torch.sqrt(w2_sq + eps) / c)


def join_shared_boxes(
    gt_boxes: torch.Tensor,   # [B, M, 4]
    gt_labels: torch.Tensor,  # [B, M, 1] long
    gt_mask: torch.Tensor,    # [B, M, 1] bool
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Make annotations of an image with exactly the same box one object with several labels.

    Returns the row [B, M] of each annotation's object, which is its first annotation, the mask [B, M, 1] of
    those first rows, and the mask [B, M] of annotations that add a label, so without repeated ones.
    """
    valid = gt_mask.squeeze(-1)
    rows = torch.arange(valid.shape[1], device=valid.device)
    same_box = (gt_boxes[:, :, None] == gt_boxes[:, None]).all(dim=-1) & valid[:, :, None] & valid[:, None]
    same_label = same_box & (gt_labels == gt_labels.transpose(1, 2))
    first = same_box * -len(rows) + rows     # the first of the same box is the lowest
    object_row = torch.where(valid, first.argmin(dim=-1), rows)
    repeated = (same_label * -len(rows) + rows).argmin(dim=-1) != rows
    return object_row, (valid & (object_row == rows)).unsqueeze(-1), valid & ~repeated


def sum_per_object(values: torch.Tensor, object_row: torch.Tensor, adds_label: torch.Tensor) -> torch.Tensor:
    """Sum of values [B, M, N] over the labels of each object. Rows that are not an object's first are 0."""
    rows = object_row[..., None].expand_as(values)
    return torch.zeros_like(values).scatter_add(1, rows, values * adds_label[..., None])


class TaskAlignedAssigner(nn.Module):
    """
    Task-Aligned Label Assignment (TOOD, Feng et al. 2021).
    Selects top-k anchors inside each GT box ranked by `cls_prob^alpha * iou^beta`,
    resolves multi-GT anchor conflicts by highest IoU (or smallest GT on P3 when small_p3_conflict=True),
    and produces soft cls targets.
    """

    def __init__(
        self,
        topk: int = 10,
        num_classes: int = 80,
        alpha: float = 0.5,
        beta: float = 6.0,
        small_p3_conflict: bool = False,
    ) -> None:
        super().__init__()
        self.topk = topk
        self.num_classes = num_classes
        self.alpha = alpha
        self.beta = beta
        self.small_p3_conflict = bool(small_p3_conflict)

    @torch.no_grad()
    def _forward_chunk(
        self,
        pred_scores: torch.Tensor,
        pred_boxes: torch.Tensor,
        anchor_xy: torch.Tensor,
        gt_labels: torch.Tensor,
        gt_boxes: torch.Tensor,
        gt_mask: torch.Tensor,
        stride_t: Optional[torch.Tensor],
        is_p3: torch.Tensor,
        return_gt_idx: bool,
        pred_is_logits: bool,
        pred_channel_first: bool,
        return_sparse_cls: bool,
        gt_masks: Optional[torch.Tensor] = None,
        img_wh: Optional[Tuple[float, float]] = None,
        mask_prior_weight: float = 0.0,
        object_row: Optional[torch.Tensor] = None,
        adds_label: Optional[torch.Tensor] = None,
    ):
        if pred_channel_first:
            bs, _, num_anchors = pred_scores.shape
        else:
            bs, num_anchors, _ = pred_scores.shape
        num_gt = gt_boxes.shape[1]
        device = pred_scores.device

        # 1. Anchor centers inside GT boxes (avoid allocating [B, M, N, 4] FP32 concat)
        ax = anchor_xy[None, None, :, 0]
        ay = anchor_xy[None, None, :, 1]
        in_gts = (
            ((ax - gt_boxes[:, :, None, 0]) > 1e-9)
            & ((ay - gt_boxes[:, :, None, 1]) > 1e-9)
            & ((gt_boxes[:, :, None, 2] - ax) > 1e-9)
            & ((gt_boxes[:, :, None, 3] - ay) > 1e-9)
        )

        # 1b. Small-Target-Aware Label Assignment (STAL, YOLO26 paper): P3 center-radius fallback for tiny (<8px) boxes:
        gt_centers = 0.5 * (gt_boxes[:, :, :2] + gt_boxes[:, :, 2:])  # [B, M, 2]
        gt_wh = (gt_boxes[:, :, 2:] - gt_boxes[:, :, :2]).clamp(min=0.0)  # [B, M, 2]
        is_tiny = (gt_wh[:, :, 0] < 8.0) | (gt_wh[:, :, 1] < 8.0)  # [B, M]
        in_gts = in_gts & (~is_tiny[:, :, None] | is_p3[None, None, :])

        exp_half = torch.where(gt_wh < 8.0, torch.full_like(gt_wh, 8.0), 0.5 * gt_wh)  # s_ref=16 -> half=8
        exp_x1 = gt_centers[:, :, None, 0] - exp_half[:, :, None, 0]
        exp_y1 = gt_centers[:, :, None, 1] - exp_half[:, :, None, 1]
        exp_x2 = gt_centers[:, :, None, 0] + exp_half[:, :, None, 0]
        exp_y2 = gt_centers[:, :, None, 1] + exp_half[:, :, None, 1]
        in_exp_p3 = (
            ((ax - exp_x1) > 1e-9)
            & ((ay - exp_y1) > 1e-9)
            & ((exp_x2 - ax) > 1e-9)
            & ((exp_y2 - ay) > 1e-9)
            & is_tiny[:, :, None]
            & is_p3[None, None, :]
        )

        # Nearest-P3 safety fallback if any valid GT still has 0 candidates
        has_cand = (in_gts | in_exp_p3).any(dim=-1, keepdim=True)  # [B, M, 1]
        dist2 = (ax - gt_centers[:, :, None, 0]).pow(2) + (ay - gt_centers[:, :, None, 1]).pow(2)
        dist2 = dist2.masked_fill(~is_p3[None, None, :], float("inf"))
        nearest_idx = dist2.argmin(dim=-1)  # [B, M]
        fallback_mask = F.one_hot(nearest_idx, num_classes=num_anchors).bool() & (~has_cand)

        rescue_mask = (in_exp_p3 | fallback_mask) & (~in_gts)
        cand_mask = in_gts | rescue_mask

        # 2. Pairwise IoU [B, M, N] and predicted class prob for each GT's class [B, M, N]
        ious = box_iou_aligned(
            gt_boxes[:, :, None, :], pred_boxes[:, None, :, :], complete=False
        ).clamp(min=0.0)
        batch_idx = torch.arange(bs, device=device)[:, None].expand(bs, num_gt)
        cls_idx = gt_labels.squeeze(-1).clamp(min=0, max=self.num_classes - 1)
        if pred_channel_first:
            # Contiguous read along N=8400; avoids materializing full [B, N, C] FP32 sigmoid
            gt_cls_scores = pred_scores[batch_idx, cls_idx, :].float()  # [B, M, N]
        else:
            gt_cls_scores = pred_scores[batch_idx, :, cls_idx].float()  # [B, M, N]
        if pred_is_logits:
            gt_cls_scores = gt_cls_scores.sigmoid()
        if object_row is not None:
            # Rank the anchors of an object with several labels by the mean probability of its labels
            count = sum_per_object(torch.ones_like(gt_cls_scores[..., :1]), object_row, adds_label)
            gt_cls_scores = sum_per_object(gt_cls_scores, object_row, adds_label) / count.clamp(min=1.0)

        valid_gt = gt_mask.squeeze(-1)[:, :, None]  # [B, M, 1]
        has_rescue_for_gt = rescue_mask.any(dim=-1, keepdim=True)  # [B, M, 1]
        rescue_floor_mask = cand_mask & has_rescue_for_gt
        metric_ious = torch.where(rescue_floor_mask, ious.clamp(min=0.05), ious)
        metric_cls = torch.where(rescue_floor_mask, gt_cls_scores.clamp(min=1e-3), gt_cls_scores)
        align_metric = (metric_cls.pow(self.alpha) * metric_ious.pow(self.beta)) * (cand_mask & valid_gt)

        # 2b. Cold-start-free GT mask foreground-coverage soft preference (prefers interior mask anchors)
        if gt_masks is not None and mask_prior_weight > 0.0 and img_wh is not None and num_gt > 0:
            mh_a, mw_a = int(gt_masks.shape[-2]), int(gt_masks.shape[-1])
            img_w_a, img_h_a = max(float(img_wh[0]), 1.0), max(float(img_wh[1]), 1.0)
            mx_idx = (anchor_xy[:, 0] * (float(mw_a) / img_w_a)).long().clamp(0, mw_a - 1)
            my_idx = (anchor_xy[:, 1] * (float(mh_a) / img_h_a)).long().clamp(0, mh_a - 1)
            m_flat_idx = (my_idx * mw_a + mx_idx).view(1, 1, num_anchors).expand(bs, num_gt, num_anchors)
            fg_cov = gt_masks.flatten(2).gather(2, m_flat_idx)
            has_fg = gt_masks.flatten(2).amax(dim=-1, keepdim=True) > 0.05
            w_fg = min(max(float(mask_prior_weight), 0.0), 0.75)
            fg_factor = torch.where(has_fg, (1.0 - w_fg) + w_fg * fg_cov, torch.ones_like(fg_cov))
            align_metric = align_metric * fg_factor

        # 3. Top-k anchors per GT
        k = min(self.topk, num_anchors)
        topk_vals, topk_idx = torch.topk(align_metric, k=k, dim=-1, largest=True)
        is_topk = torch.zeros_like(align_metric, dtype=torch.bool)
        is_topk.scatter_(-1, topk_idx, topk_vals > 0)
        mask_pos = is_topk & cand_mask & valid_gt  # [B, M, N]

        # 4. Resolve conflicts branchlessly: mask non-claimants to -1.0 so zero-IoU claimants still win
        fg_count = mask_pos.sum(dim=1)  # [B, N]
        best_gt = torch.where(mask_pos, ious, torch.full_like(ious, -1.0)).argmax(dim=1)  # [B, N]
        if self.small_p3_conflict and stride_t is not None:
            # On stride-8 (P3) anchors, prefer the smallest overlapping GT (tie-broken by IoU)
            # so large background objects never steal a small object's only P3 anchor.
            gt_area = (gt_wh[:, :, 0] * gt_wh[:, :, 1]).clamp(min=1.0)  # [B, M]
            small_prio = (1e6 / gt_area[:, :, None]) + ious
            best_gt_p3 = torch.where(mask_pos, small_prio, torch.full_like(ious, -1.0)).argmax(dim=1)
            best_gt = torch.where(is_p3[None, :], best_gt_p3, best_gt)
        one_hot = F.one_hot(best_gt, num_classes=num_gt).permute(0, 2, 1).bool()
        mask_pos = torch.where((fg_count > 1)[:, None, :], one_hot & mask_pos, mask_pos)

        fg_mask = mask_pos.any(dim=1)                           # [B, N]
        rescued_mask = (rescue_floor_mask & mask_pos).any(dim=1)  # [B, N] all winning anchors of tiny/fallback GTs
        assigned_gt_idx = mask_pos.to(torch.int64).argmax(dim=1)  # [B, N]

        # 5. Gather target boxes & soft classification targets without GPU->CPU sync
        b_idx = torch.arange(bs, device=device)[:, None]
        target_boxes = gt_boxes[b_idx, assigned_gt_idx]                     # [B, N, 4]
        target_labels = gt_labels.squeeze(-1)[b_idx, assigned_gt_idx].clamp(0, self.num_classes - 1)

        masked_align = align_metric * mask_pos
        pos_max = masked_align.amax(dim=-1, keepdim=True)
        safe_pos_max = torch.where(pos_max > 0, pos_max, torch.ones_like(pos_max))
        norm_ratio = torch.where(pos_max > 0, masked_align / safe_pos_max, torch.zeros_like(masked_align))
        max_iou = (ious * mask_pos).amax(dim=-1, keepdim=True)
        norm_align = (norm_ratio * max_iou).amax(dim=1) * fg_mask  # [B, N]

        if return_sparse_cls:
            if return_gt_idx:
                return target_boxes, target_labels, norm_align, fg_mask, rescued_mask, assigned_gt_idx
            return target_boxes, target_labels, norm_align, fg_mask, rescued_mask

        target_scores = torch.zeros(
            (bs, num_anchors, self.num_classes), device=device, dtype=torch.float32
        )
        target_scores.scatter_(-1, target_labels.unsqueeze(-1), norm_align.unsqueeze(-1).to(target_scores.dtype))

        if return_gt_idx:
            return target_boxes, target_scores, fg_mask, rescued_mask, assigned_gt_idx
        return target_boxes, target_scores, fg_mask, rescued_mask

    @torch.no_grad()
    def forward(
        self,
        pred_scores: torch.Tensor,    # [B, N, C] sigmoid probs (or [B, C, N] logits when pred_channel_first=True)
        pred_boxes: torch.Tensor,     # [B, N, 4] xyxy in pixels
        anchor_xy: torch.Tensor,      # [N, 2] anchor centers in pixels
        gt_labels: torch.Tensor,      # [B, M, 1] long class ids
        gt_boxes: torch.Tensor,       # [B, M, 4] xyxy in pixels
        gt_mask: torch.Tensor,        # [B, M, 1] bool valid GT mask
        stride_t: Optional[torch.Tensor] = None,  # [N, 1] anchor strides in pixels
        return_gt_idx: bool = False,
        pred_is_logits: bool = False,
        pred_channel_first: bool = False,
        return_sparse_cls: bool = False,
        gt_masks: Optional[torch.Tensor] = None,
        img_wh: Optional[Tuple[float, float]] = None,
        mask_prior_weight: float = 0.0,
        object_row: Optional[torch.Tensor] = None,  # [B, M] from join_shared_boxes, for several labels per box
        adds_label: Optional[torch.Tensor] = None,  # [B, M] from join_shared_boxes
    ):
        if pred_channel_first:
            bs, _, num_anchors = pred_scores.shape
        else:
            bs, num_anchors, _ = pred_scores.shape
        num_gt = gt_boxes.shape[1]
        device = pred_scores.device

        if num_gt == 0:
            empty_bool = torch.zeros((bs, num_anchors), device=device, dtype=torch.bool)
            z_b = torch.zeros((bs, num_anchors, 4), device=device, dtype=pred_boxes.dtype)
            if return_sparse_cls:
                z_lbl = torch.zeros((bs, num_anchors), device=device, dtype=torch.long)
                z_aln = torch.zeros((bs, num_anchors), device=device, dtype=torch.float32)
                if return_gt_idx:
                    return z_b, z_lbl, z_aln, empty_bool, empty_bool, z_lbl
                return z_b, z_lbl, z_aln, empty_bool, empty_bool
            z_s = torch.zeros((bs, num_anchors, self.num_classes), device=device, dtype=pred_scores.dtype)
            if return_gt_idx:
                return z_b, z_s, empty_bool, empty_bool, torch.zeros((bs, num_anchors), device=device, dtype=torch.long)
            return z_b, z_s, empty_bool, empty_bool

        if stride_t is not None:
            s_flat = stride_t.squeeze(-1)
            is_p3 = s_flat <= (s_flat.amin() + 0.5)  # [N] True only on stride-8 anchors
        else:
            is_p3 = torch.ones((num_anchors,), device=device, dtype=torch.bool)

        # Work in smaller batches when an image has many objects, to save
        # 6 to 7 GB of memory. The result is the same.
        chunk_bs = max(4, min(bs, 768 // max(1, num_gt)))
        if chunk_bs >= bs:
            return self._forward_chunk(
                pred_scores, pred_boxes, anchor_xy, gt_labels, gt_boxes, gt_mask,
                stride_t, is_p3, return_gt_idx, pred_is_logits, pred_channel_first, return_sparse_cls,
                gt_masks=gt_masks, img_wh=img_wh, mask_prior_weight=mask_prior_weight,
                object_row=object_row, adds_label=adds_label,
            )

        outs = [
            self._forward_chunk(
                pred_scores[s:s + chunk_bs],
                pred_boxes[s:s + chunk_bs],
                anchor_xy,
                gt_labels[s:s + chunk_bs],
                gt_boxes[s:s + chunk_bs],
                gt_mask[s:s + chunk_bs],
                stride_t, is_p3, return_gt_idx, pred_is_logits, pred_channel_first, return_sparse_cls,
                gt_masks=gt_masks[s:s + chunk_bs] if gt_masks is not None else None,
                img_wh=img_wh,
                mask_prior_weight=mask_prior_weight,
                object_row=object_row[s:s + chunk_bs] if object_row is not None else None,
                adds_label=adds_label[s:s + chunk_bs] if adds_label is not None else None,
            )
            for s in range(0, bs, chunk_bs)
        ]
        return tuple(torch.cat([o[i] for o in outs], dim=0) for i in range(len(outs[0])))


def _softplus_sum_fp32(p3: torch.Tensor, p4: torch.Tensor, p5: torch.Tensor) -> torch.Tensor:
    return F.softplus(p3.float()).sum() + F.softplus(p4.float()).sum() + F.softplus(p5.float()).sum()


class DetectionLoss(nn.Module):
    """Combined branchless TAL + CIoU + grid-unit L1 + BCE detection loss.

    With `multi_label`, annotations with exactly the same box are one object. Its anchors learn all of its labels.
    """

    def __init__(
        self,
        num_classes: int = 80,
        strides: Sequence[int] = (8, 16, 32),
        box_weight: float = 7.5,
        cls_weight: float = 0.5,
        l1_weight: float = 0.75,
        signed_ltrb: bool = False,
        cls_loss: str = "bce",
        vfl_alpha: float = 0.75,
        vfl_gamma: float = 2.0,
        small_p3_conflict: bool = False,
        small_box_boost: float = 0.0,
        nwd_weight: float = 0.0,
        tal_alpha: float = 0.5,
        tal_beta: float = 6.0,
        multi_label: bool = False,
    ) -> None:
        super().__init__()
        if cls_loss not in ("bce", "vfl"):
            raise ValueError(f"Unsupported cls_loss={cls_loss!r}; choose 'bce' or 'vfl'.")
        if multi_label and cls_loss != "bce":
            raise ValueError("multi_label=True needs cls_loss='bce'.")
        self.num_classes = num_classes
        self.strides = tuple(strides)
        self.box_weight = box_weight
        self.cls_weight = cls_weight
        self.l1_weight = l1_weight
        self.signed_ltrb = bool(signed_ltrb)
        self.cls_loss = cls_loss
        self.vfl_alpha = float(vfl_alpha)
        self.vfl_gamma = float(vfl_gamma)
        self.small_p3_conflict = bool(small_p3_conflict)
        self.small_box_boost = float(small_box_boost)
        self.nwd_weight = float(nwd_weight)
        self.tal_alpha = float(tal_alpha)
        self.tal_beta = float(tal_beta)
        self.multi_label = bool(multi_label)
        self.assigner = TaskAlignedAssigner(
            topk=10,
            num_classes=num_classes,
            alpha=self.tal_alpha,
            beta=self.tal_beta,
            small_p3_conflict=self.small_p3_conflict,
        )
        self._softplus_sum_fn = _softplus_sum_fp32

    def enable_compiled_loss(self, mode: str = "default") -> None:
        if hasattr(torch, "compile"):
            self._softplus_sum_fn = torch.compile(_softplus_sum_fp32, mode="default", dynamic=False)

    def forward(
        self,
        preds: Tuple[List[torch.Tensor], List[torch.Tensor]],
        gt_boxes: torch.Tensor,    # [B, M, 4] xyxy pixels (already on device)
        gt_labels: torch.Tensor,   # [B, M, 1] long (already on device)
        gt_mask: torch.Tensor,     # [B, M, 1] bool (already on device)
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        box_outs, cls_outs = preds
        device = box_outs[0].device

        anchors, stride_t = cell_centers([x.shape[-2:] for x in box_outs], self.strides, device)
        pred_dist = torch.cat([x.flatten(2) for x in box_outs], dim=2).float().transpose(1, 2)  # [B, N, 4]
        pred_ltrb = pred_dist if self.signed_ltrb else F.relu(pred_dist)
        pred_boxes_grid = boxes_from_distances(pred_ltrb, anchors.unsqueeze(0))
        pred_boxes_px = pred_boxes_grid * stride_t.unsqueeze(0)

        if self.cls_loss == "bce":
            # Zero-allocation sparse-target BCE:
            # sum_{b,n,c} BCE(z, y) === sum_{b,n,c} softplus(z) - sum_{b,n} norm_align * z[target_label]
            # Avoids materializing [B, N, C] FP32 sigmoid & target_scores tensors (~2.5 GB saved at C=365, B=64).
            cls_cat = torch.cat([x.flatten(2) for x in cls_outs], dim=2)  # [B, C, N] in native AMP dtype
            object_row = adds_label = None
            if self.multi_label and gt_labels.shape[1] > 0:
                object_row, gt_mask, adds_label = join_shared_boxes(gt_boxes, gt_labels, gt_mask)
            target_boxes_px, target_labels, norm_align, fg_mask, rescued_mask, target_gt = self.assigner(
                pred_scores=cls_cat.detach(),
                pred_boxes=pred_boxes_px.detach(),
                anchor_xy=anchors * stride_t,
                gt_labels=gt_labels,
                gt_boxes=gt_boxes.float(),
                gt_mask=gt_mask,
                stride_t=stride_t,
                pred_is_logits=True,
                pred_channel_first=True,
                return_sparse_cls=True,
                return_gt_idx=True,
                object_row=object_row,
                adds_label=adds_label,
            )
            norm = norm_align.sum().clamp(min=1.0)
            if object_row is not None:
                # The target of every label is norm_align, so the BCE needs the sum of the labels' logits
                label_logits = cls_cat.gather(1, gt_labels.clamp(0, self.num_classes - 1).expand(-1, -1, cls_cat.shape[2]))
                label_logits = sum_per_object(label_logits.float(), object_row, adds_label)
                pos_logits = label_logits.gather(1, target_gt.unsqueeze(1)).squeeze(1)
            else:
                pos_logits = cls_cat.gather(1, target_labels.unsqueeze(1)).squeeze(1).float()
            if len(cls_outs) == 3:
                neg_softplus = self._softplus_sum_fn(cls_outs[0], cls_outs[1], cls_outs[2])
            else:
                neg_softplus = sum(F.softplus(x.float()).sum() for x in cls_outs)
            loss_cls = (neg_softplus - (norm_align * pos_logits).sum()) / norm
            fg_score = norm_align
        else:
            pred_logits = torch.cat([x.flatten(2) for x in cls_outs], dim=2).float().transpose(1, 2)  # [B, N, C]
            target_boxes_px, target_scores, fg_mask, rescued_mask = self.assigner(
                pred_scores=pred_logits.detach(),
                pred_boxes=pred_boxes_px.detach(),
                anchor_xy=anchors * stride_t,
                gt_labels=gt_labels,
                gt_boxes=gt_boxes.float(),
                gt_mask=gt_mask,
                stride_t=stride_t,
                pred_is_logits=True,
            )
            norm = target_scores.sum().clamp(min=1.0)
            # Varifocal Loss (Zhang et al., CVPR 2021 / PP-YOLOE / RT-DETR, Apache-2.0):
            pred_prob = pred_logits.detach().sigmoid()
            pos_mask = (target_scores > 0.0).to(pred_logits.dtype)
            vfl_weight = self.vfl_alpha * pred_prob.pow(self.vfl_gamma) * (1.0 - pos_mask) + target_scores * pos_mask
            bce_raw = F.binary_cross_entropy_with_logits(pred_logits, target_scores, reduction="none")
            loss_cls = (bce_raw * vfl_weight).sum() / norm
            fg_score = target_scores.sum(dim=-1)

        # Fixed-shape masked CIoU (+ optional NWD) + grid-unit L1: apply 0.05 floor only to SmallBoxRescue positives so normal
        # P3/P4/P5 TAL quality weighting stays untouched; optional small_box_boost applies only to regression weights.
        fg_score = torch.where(rescued_mask, fg_score.clamp(min=0.05), fg_score)
        fg_weight = torch.where(fg_mask, fg_score, torch.zeros_like(fg_score)).to(pred_dist.dtype)  # [B, N]
        reg_weight = fg_weight
        if self.small_box_boost > 0.0:
            t_wh_px = (target_boxes_px[..., 2:] - target_boxes_px[..., :2]).clamp(min=1.0)
            t_short = t_wh_px.amin(dim=-1)
            boost = (32.0 / t_short).pow(self.small_box_boost).clamp(min=1.0, max=2.2)
            reg_weight = fg_weight * boost
        reg_norm = reg_weight.sum().clamp(min=1.0)
        target_boxes_grid = target_boxes_px / stride_t.unsqueeze(0)
        ciou = box_iou_aligned(pred_boxes_grid, target_boxes_grid, complete=True)
        box_err = 1.0 - ciou
        if self.nwd_weight > 0.0:
            nwd = bbox_nwd_xyxy(pred_boxes_px, target_boxes_px, c=12.8)
            box_err = (1.0 - self.nwd_weight) * box_err + self.nwd_weight * (1.0 - nwd)
        loss_box = (box_err * reg_weight).sum() / reg_norm

        target_ltrb = distances_from_boxes(target_boxes_grid, anchors.unsqueeze(0))
        if not self.signed_ltrb:
            target_ltrb = target_ltrb.clamp(min=0.0)
        l1_per_anchor = F.l1_loss(pred_ltrb, target_ltrb, reduction="none").mean(dim=-1)  # [B, N]
        loss_l1 = (l1_per_anchor * reg_weight).sum() / reg_norm

        total = (
            self.box_weight * loss_box
            + self.cls_weight * loss_cls
            + self.l1_weight * loss_l1
        )
        return total, (total.detach(), loss_box.detach(), loss_cls.detach(), loss_l1.detach())


class SegmentationLoss(nn.Module):
    """Combined TAL + CIoU + grid-unit L1 + sparse BCE/VFL + ProtoNet cropped BCE/Dice + ROI high-res + 80x80 sem-aux loss."""

    def __init__(
        self,
        num_classes: int = 80,
        strides: Sequence[int] = (8, 16, 32),
        box_weight: float = 7.5,
        cls_weight: float = 0.5,
        l1_weight: float = 0.75,
        seg_weight: float = 7.5,
        dice_weight: float = 0.0,
        soft_masks: bool = False,
        signed_ltrb: bool = False,
        cls_loss: str = "bce",
        vfl_alpha: float = 0.75,
        vfl_gamma: float = 2.0,
        small_p3_conflict: bool = False,
        small_box_boost: float = 0.0,
        nwd_weight: float = 0.0,
        tal_alpha: float = 0.5,
        tal_beta: float = 6.0,
        roi_weight: float = 0.0,
        roi_edge_weight: float = 1.0,
        roi_expand: float = 1.125,
        sem_aux_weight: float = 0.0,
        mask_prior_weight: float = 0.0,
        mask_iou_weight: float = 0.0,
    ) -> None:
        super().__init__()
        if cls_loss not in ("bce", "vfl"):
            raise ValueError(f"Unsupported cls_loss={cls_loss!r}; choose 'bce' or 'vfl'.")
        self.num_classes = num_classes
        self.strides = tuple(strides)
        self.box_weight = box_weight
        self.cls_weight = cls_weight
        self.l1_weight = l1_weight
        self.seg_weight = seg_weight
        self.dice_weight = float(dice_weight)
        self.soft_masks = bool(soft_masks)
        self.signed_ltrb = bool(signed_ltrb)
        self.cls_loss = cls_loss
        self.vfl_alpha = float(vfl_alpha)
        self.vfl_gamma = float(vfl_gamma)
        self.small_p3_conflict = bool(small_p3_conflict)
        self.small_box_boost = float(small_box_boost)
        self.nwd_weight = float(nwd_weight)
        self.tal_alpha = float(tal_alpha)
        self.tal_beta = float(tal_beta)
        self.roi_weight = float(roi_weight)
        self.roi_edge_weight = float(roi_edge_weight)
        self.roi_expand = float(roi_expand)
        self.sem_aux_weight = float(sem_aux_weight)
        self.mask_prior_weight = float(mask_prior_weight)
        self.mask_iou_weight = float(mask_iou_weight)
        self.assigner = TaskAlignedAssigner(
            topk=10,
            num_classes=num_classes,
            alpha=self.tal_alpha,
            beta=self.tal_beta,
            small_p3_conflict=self.small_p3_conflict,
        )
        self._softplus_sum_fn = _softplus_sum_fp32

    def enable_compiled_loss(self, mode: str = "default") -> None:
        if hasattr(torch, "compile"):
            self._softplus_sum_fn = torch.compile(_softplus_sum_fp32, mode="default", dynamic=False)

    def forward(
        self,
        preds,
        gt_boxes: torch.Tensor,    # [B, M, 4] xyxy pixels
        gt_labels: torch.Tensor,   # [B, M, 1] long
        gt_mask: torch.Tensor,     # [B, M, 1] bool
        gt_masks: torch.Tensor,    # [B, M, Hm, Wm] uint8/float
        gt_roi_masks: Optional[torch.Tensor] = None,  # [B, M, R, R] uint8 [0..255]
    ):
        if len(preds) == 6:
            box_outs, cls_outs, mc_outs, protos, sem_logits, miou_outs = preds
        elif len(preds) == 5:
            box_outs, cls_outs, mc_outs, protos, sem_logits = preds
            miou_outs = None
        else:
            box_outs, cls_outs, mc_outs, protos = preds
            sem_logits = None
            miou_outs = None
        bs = box_outs[0].shape[0]
        device = box_outs[0].device

        with torch.amp.autocast(device_type=device.type, enabled=False):
            anchors, stride_t = cell_centers([x.shape[-2:] for x in box_outs], self.strides, device)
            pred_dist = torch.cat([x.flatten(2) for x in box_outs], dim=2).float().transpose(1, 2)
            pred_mc = torch.cat([x.flatten(2) for x in mc_outs], dim=2).float().transpose(1, 2)  # [B, N, nm]
            pred_miou = (
                torch.cat([x.flatten(2) for x in miou_outs], dim=2).float().squeeze(1)
                if miou_outs is not None
                else None
            )  # [B, N] logits
            protos_f = protos.float()  # [B, nm, Hm, Wm]

            pred_ltrb = pred_dist if self.signed_ltrb else F.relu(pred_dist)
            pred_boxes_grid = boxes_from_distances(pred_ltrb, anchors.unsqueeze(0))
            pred_boxes_px = pred_boxes_grid * stride_t.unsqueeze(0)

            img_h = float(box_outs[0].shape[-2] * self.strides[0])
            img_w = float(box_outs[0].shape[-1] * self.strides[0])
            assign_gt_masks = None
            if self.mask_prior_weight > 0.0 and gt_masks.shape[1] > 0:
                assign_gt_masks = gt_masks.float() * (1.0 / 255.0) if self.soft_masks else gt_masks.float()

            if self.cls_loss == "bce":
                cls_cat = torch.cat([x.flatten(2) for x in cls_outs], dim=2)  # [B, C, N]
                target_boxes_px, target_labels, norm_align, fg_mask, rescued_mask, assigned_gt_idx = self.assigner(
                    pred_scores=cls_cat.detach(),
                    pred_boxes=pred_boxes_px.detach(),
                    anchor_xy=anchors * stride_t,
                    gt_labels=gt_labels,
                    gt_boxes=gt_boxes.float(),
                    gt_mask=gt_mask,
                    stride_t=stride_t,
                    return_gt_idx=True,
                    pred_is_logits=True,
                    pred_channel_first=True,
                    return_sparse_cls=True,
                    gt_masks=assign_gt_masks,
                    img_wh=(img_w, img_h),
                    mask_prior_weight=self.mask_prior_weight,
                )
                norm = norm_align.sum().clamp(min=1.0)
                pos_logits = cls_cat.gather(1, target_labels.unsqueeze(1)).squeeze(1).float()
                if len(cls_outs) == 3:
                    neg_softplus = self._softplus_sum_fn(cls_outs[0], cls_outs[1], cls_outs[2])
                else:
                    neg_softplus = sum(F.softplus(x.float()).sum() for x in cls_outs)
                loss_cls = (neg_softplus - (norm_align * pos_logits).sum()) / norm
                fg_score = norm_align
            else:
                pred_logits = torch.cat([x.flatten(2) for x in cls_outs], dim=2).float().transpose(1, 2)
                target_boxes_px, target_scores, fg_mask, rescued_mask, assigned_gt_idx = self.assigner(
                    pred_scores=pred_logits.detach(),
                    pred_boxes=pred_boxes_px.detach(),
                    anchor_xy=anchors * stride_t,
                    gt_labels=gt_labels,
                    gt_boxes=gt_boxes.float(),
                    gt_mask=gt_mask,
                    stride_t=stride_t,
                    return_gt_idx=True,
                    pred_is_logits=True,
                    gt_masks=assign_gt_masks,
                    img_wh=(img_w, img_h),
                    mask_prior_weight=self.mask_prior_weight,
                )
                norm = target_scores.sum().clamp(min=1.0)
                pred_prob = pred_logits.detach().sigmoid()
                pos_mask = (target_scores > 0.0).to(pred_logits.dtype)
                vfl_weight = self.vfl_alpha * pred_prob.pow(self.vfl_gamma) * (1.0 - pos_mask) + target_scores * pos_mask
                bce_raw = F.binary_cross_entropy_with_logits(pred_logits, target_scores, reduction="none")
                loss_cls = (bce_raw * vfl_weight).sum() / norm
                fg_score = target_scores.sum(dim=-1)

            fg_score = torch.where(rescued_mask, fg_score.clamp(min=0.05), fg_score)
            fg_weight = torch.where(fg_mask, fg_score, torch.zeros_like(fg_score)).to(pred_dist.dtype)
            reg_weight = fg_weight
            if self.small_box_boost > 0.0:
                t_wh_px = (target_boxes_px[..., 2:] - target_boxes_px[..., :2]).clamp(min=1.0)
                t_short = t_wh_px.amin(dim=-1)
                boost = (32.0 / t_short).pow(self.small_box_boost).clamp(min=1.0, max=2.2)
                reg_weight = fg_weight * boost
            reg_norm = reg_weight.sum().clamp(min=1.0)
            target_boxes_grid = target_boxes_px / stride_t.unsqueeze(0)
            ciou = box_iou_aligned(pred_boxes_grid, target_boxes_grid, complete=True)
            box_err = 1.0 - ciou
            if self.nwd_weight > 0.0:
                nwd = bbox_nwd_xyxy(pred_boxes_px, target_boxes_px, c=12.8)
                box_err = (1.0 - self.nwd_weight) * box_err + self.nwd_weight * (1.0 - nwd)
            loss_box = (box_err * reg_weight).sum() / reg_norm

            # Direct box regression: grid-unit L1 loss over (l, t, r, b)
            target_ltrb = distances_from_boxes(target_boxes_grid, anchors.unsqueeze(0))
            if not self.signed_ltrb:
                target_ltrb = target_ltrb.clamp(min=0.0)
            l1_per_anchor = F.l1_loss(pred_ltrb, target_ltrb, reduction="none").mean(dim=-1)
            loss_l1 = (l1_per_anchor * reg_weight).sum() / reg_norm

            # 1. Native stride-4 (160x160) cropped BCE + Soft Dice with valid-mask-only denominator (fixes M4)
            _, _, mh, mw = protos_f.shape
            scale_x = float(mw) / max(img_w, 1.0)
            scale_y = float(mh) / max(img_h, 1.0)
            gx = (torch.arange(mw, device=device, dtype=torch.float32) + 0.5).view(1, 1, mw)
            gy = (torch.arange(mh, device=device, dtype=torch.float32) + 0.5).view(1, mh, 1)

            seg_loss_sum = pred_mc.sum() * 0.0 + protos_f.sum() * 0.0
            valid_seg_norm = seg_loss_sum.new_zeros(())
            roi_loss_sum = seg_loss_sum.new_zeros(())
            valid_roi_norm = seg_loss_sum.new_zeros(())
            miou_loss_sum = pred_miou.sum() * 0.0 if pred_miou is not None else seg_loss_sum.new_zeros(())

            use_roi = bool(self.roi_weight > 0.0 and gt_roi_masks is not None and gt_roi_masks.shape[1] > 0)
            if use_roi:
                r_sz = int(gt_roi_masks.shape[-1])
                u_lin = (torch.arange(r_sz, device=device, dtype=torch.float32) + 0.5) / float(r_sz)
                v_grid, u_grid = torch.meshgrid(u_lin, u_lin, indexing="ij")  # [R, R]

            if gt_masks.shape[1] > 0:
                for i in range(bs):
                    fg_i = fg_mask[i]
                    if not fg_i.any():
                        continue
                    mc_i = pred_mc[i][fg_i]                    # [K, nm]
                    gt_idx_i = assigned_gt_idx[i][fg_i]        # [K]
                    w_i = fg_weight[i][fg_i]                   # [K]
                    t_boxes = target_boxes_px[i][fg_i]         # [K, 4]
                    t_masks = gt_masks[i][gt_idx_i].float()    # [K, Hm, Wm]
                    if self.soft_masks:
                        t_masks = t_masks * (1.0 / 255.0)
                    if t_masks.shape[-2:] != (mh, mw):
                        t_masks = F.interpolate(
                            t_masks.unsqueeze(1),
                            size=(mh, mw),
                            mode="area" if self.soft_masks else "nearest",
                        ).squeeze(1)

                    pred_m = torch.mm(mc_i, protos_f[i].flatten(1)).view(-1, mh, mw)  # [K, Hm, Wm]
                    bce = F.binary_cross_entropy_with_logits(pred_m, t_masks, reduction="none")

                    if self.soft_masks:
                        x1 = torch.floor(t_boxes[:, 0] * scale_x).view(-1, 1, 1)
                        y1 = torch.floor(t_boxes[:, 1] * scale_y).view(-1, 1, 1)
                        x2 = torch.ceil(t_boxes[:, 2] * scale_x).view(-1, 1, 1)
                        y2 = torch.ceil(t_boxes[:, 3] * scale_y).view(-1, 1, 1)
                    else:
                        x1 = (t_boxes[:, 0] * scale_x).view(-1, 1, 1)
                        y1 = (t_boxes[:, 1] * scale_y).view(-1, 1, 1)
                        x2 = (t_boxes[:, 2] * scale_x).view(-1, 1, 1)
                        y2 = (t_boxes[:, 3] * scale_y).view(-1, 1, 1)
                    in_box = ((gx >= x1) & (gx <= x2) & (gy >= y1) & (gy <= y2)).float()
                    tgt_in = t_masks * in_box
                    valid_m = (tgt_in.sum(dim=(1, 2)) > 0.01).float()
                    denom = in_box.sum(dim=(1, 2)).clamp(min=1.0)
                    per_anc = (bce * in_box).sum(dim=(1, 2)) / denom
                    if self.dice_weight > 0.0:
                        probs_in = pred_m.sigmoid() * in_box
                        inter = (probs_in * tgt_in).sum(dim=(1, 2))
                        union_d = probs_in.sum(dim=(1, 2)) + tgt_in.sum(dim=(1, 2))
                        dice = 1.0 - (2.0 * inter + 1.0) / (union_d + 1.0)
                        per_anc = per_anc + self.dice_weight * dice
                    w_valid = w_i * valid_m
                    seg_loss_sum = seg_loss_sum + (per_anc * w_valid).sum()
                    valid_seg_norm = valid_seg_norm + w_valid.sum()
                    if pred_miou is not None and self.mask_iou_weight > 0.0:
                        with torch.no_grad():
                            pm_bin = (pred_m.detach() > 0.0) & (in_box > 0.5)
                            gt_bin = tgt_in > 0.5
                            inter_i = (pm_bin & gt_bin).float().sum(dim=(1, 2))
                            union_i = (pm_bin | gt_bin).float().sum(dim=(1, 2)).clamp(min=1.0)
                            true_iou = (inter_i / union_i).clamp(0.0, 1.0)
                        miou_bce = F.binary_cross_entropy_with_logits(pred_miou[i][fg_i], true_iou, reduction="none")
                        miou_loss_sum = miou_loss_sum + (miou_bce * w_valid).sum()

                    # 2. High-res 64x64 1.125x-halo ROI-local boundary BCE + Dice via zero-copy batched BMM
                    if use_roi and gt_roi_masks is not None:
                        uniq_gt, inv_idx = torch.unique(gt_idx_i, return_inverse=True)
                        mu = int(uniq_gt.numel())
                        nm_c = int(protos_f.shape[1])
                        gb_u = gt_boxes[i, uniq_gt].float()  # [Mu, 4]
                        cx_u = 0.5 * (gb_u[:, 0] + gb_u[:, 2])
                        cy_u = 0.5 * (gb_u[:, 1] + gb_u[:, 3])
                        rw_u = ((gb_u[:, 2] - gb_u[:, 0]) * self.roi_expand).clamp(min=1.0)
                        rh_u = ((gb_u[:, 3] - gb_u[:, 1]) * self.roi_expand).clamp(min=1.0)
                        rx1_u = (cx_u - 0.5 * rw_u).view(-1, 1, 1)
                        ry1_u = (cy_u - 0.5 * rh_u).view(-1, 1, 1)
                        nx_u = 2.0 * ((rx1_u + u_grid.unsqueeze(0) * rw_u.view(-1, 1, 1)) / max(img_w, 1.0)) - 1.0
                        ny_u = 2.0 * ((ry1_u + v_grid.unsqueeze(0) * rh_u.view(-1, 1, 1)) / max(img_h, 1.0)) - 1.0
                        roi_grid = torch.stack((nx_u, ny_u), dim=-1).reshape(1, mu * r_sz, r_sz, 2)
                        roi_protos = (
                            F.grid_sample(
                                protos_f[i:i + 1],
                                roi_grid,
                                mode="bilinear",
                                padding_mode="zeros",
                                align_corners=False,
                            )
                            .squeeze(0)
                            .view(nm_c, mu, r_sz * r_sz)
                            .transpose(0, 1)
                        )  # [Mu, nm, R*R]

                        # Pack positive anchors per unique GT into [Mu, max_k, nm] -> 1 single Tensor-Core BMM
                        k_tot = int(mc_i.shape[0])
                        order = torch.argsort(inv_idx)
                        inv_s = inv_idx[order]
                        counts = torch.bincount(inv_s, minlength=mu)
                        max_k = int(counts.amax().item())
                        starts = counts.cumsum(0) - counts
                        slot = torch.arange(k_tot, device=device) - starts[inv_s]

                        mc_grp = mc_i.new_zeros((mu, max_k, nm_c))
                        mc_grp[inv_s, slot] = mc_i[order]
                        w_grp = w_i.new_zeros((mu, max_k))
                        w_grp[inv_s, slot] = w_i[order]
                        slot_valid = w_i.new_zeros((mu, max_k))
                        slot_valid[inv_s, slot] = 1.0

                        pm_r = torch.bmm(mc_grp, roi_protos).view(mu, max_k, r_sz, r_sz)  # [Mu, max_k, R, R]
                        tr_u = gt_roi_masks[i, uniq_gt].float() * (1.0 / 255.0)  # [Mu, R, R]
                        v_u = (tr_u.sum(dim=(1, 2)) > 0.25).float()  # [Mu]
                        tr_exp = tr_u.unsqueeze(1).expand(mu, max_k, r_sz, r_sz)
                        bce_raw_r = F.binary_cross_entropy_with_logits(pm_r, tr_exp, reduction="none")
                        if self.roi_edge_weight > 0.0:
                            with torch.no_grad():
                                tr4 = tr_u.unsqueeze(1)
                                edge_u = (F.max_pool2d(tr4, 3, 1, 1) + F.max_pool2d(-tr4, 3, 1, 1)).clamp(0.0, 1.0)
                                pw_u = 1.0 + self.roi_edge_weight * edge_u  # [Mu, 1, R, R]
                                pw_den = pw_u.sum(dim=(2, 3)).clamp(min=1.0)  # [Mu, 1]
                            bce_r = (bce_raw_r * pw_u).sum(dim=(2, 3)) / pw_den
                        else:
                            bce_r = bce_raw_r.mean(dim=(2, 3))
                        per_r = bce_r
                        if self.dice_weight > 0.0:
                            pr_r = pm_r.sigmoid()
                            inter_r = (pr_r * tr_u.unsqueeze(1)).sum(dim=(2, 3))
                            union_r = pr_r.sum(dim=(2, 3)) + tr_u.sum(dim=(1, 2)).unsqueeze(1)
                            dice_r = 1.0 - (2.0 * inter_r + 1.0) / (union_r + 1.0)
                            per_r = per_r + self.dice_weight * dice_r
                        wr_valid = w_grp * slot_valid * v_u.unsqueeze(1)
                        roi_loss_sum = roi_loss_sum + (per_r * wr_valid).sum()
                        valid_roi_norm = valid_roi_norm + wr_valid.sum()

            loss_seg = seg_loss_sum / valid_seg_norm.clamp(min=1.0)
            if use_roi:
                loss_seg = loss_seg + self.roi_weight * (roi_loss_sum / valid_roi_norm.clamp(min=1.0))
            loss_miou = (
                miou_loss_sum / valid_seg_norm.clamp(min=1.0)
                if (pred_miou is not None and self.mask_iou_weight > 0.0)
                else (pred_miou.sum() * 0.0 if pred_miou is not None else loss_seg.new_zeros(()))
            )

            # 3. Helper loss, only in training: the class of every pixel at stride 8 (YOLO26 paper, arXiv 2606.03748, 3.4.1)
            loss_sem = loss_seg.new_zeros(())
            if sem_logits is not None:
                sem_f = sem_logits.float()
                loss_sem = sem_f.sum() * 0.0
                if self.sem_aux_weight > 0.0 and gt_masks.shape[1] > 0:
                    sh, sw = int(sem_f.shape[-2]), int(sem_f.shape[-1])
                    with torch.no_grad():
                        gm_s = gt_masks.float() * (1.0 / 255.0) if self.soft_masks else gt_masks.float()
                        if gm_s.shape[-2] == sh * 2 and gm_s.shape[-1] == sw * 2:
                            gm_s = F.max_pool2d(
                                gm_s.reshape(bs * gm_s.shape[1], 1, sh * 2, sw * 2), 2, 2
                            ).reshape(bs, gm_s.shape[1], sh, sw)
                        elif gm_s.shape[-2:] != (sh, sw):
                            gm_s = F.interpolate(
                                gm_s.reshape(bs * gm_s.shape[1], 1, gm_s.shape[-2], gm_s.shape[-1]),
                                size=(sh, sw),
                                mode="area",
                            ).reshape(bs, gm_s.shape[1], sh, sw)
                        sem_tgt = torch.zeros((bs, self.num_classes, sh, sw), device=device, dtype=torch.float32)
                        for i in range(bs):
                            v_i = gt_mask[i, :, 0].bool()
                            if not v_i.any():
                                continue
                            cls_i = gt_labels[i, v_i, 0].clamp(0, self.num_classes - 1)
                            sem_tgt[i].scatter_reduce_(
                                0, cls_i.view(-1, 1, 1).expand(-1, sh, sw), gm_s[i, v_i], reduce="amax", include_self=True
                            )
                    sem_bce = F.binary_cross_entropy_with_logits(sem_f, sem_tgt)
                    sem_prob = sem_f.sigmoid()
                    inter_s = (sem_prob * sem_tgt).sum(dim=(0, 2, 3))
                    union_s = sem_prob.sum(dim=(0, 2, 3)) + sem_tgt.sum(dim=(0, 2, 3))
                    present = sem_tgt.sum(dim=(0, 2, 3)) > 0.5
                    if present.any():
                        sem_dice = (1.0 - (2.0 * inter_s[present] + 1.0) / (union_s[present] + 1.0)).mean()
                    else:
                        sem_dice = sem_f.sum() * 0.0
                    loss_sem = 0.5 * sem_bce + 0.5 * sem_dice

            total = (
                self.box_weight * loss_box
                + self.cls_weight * loss_cls
                + self.l1_weight * loss_l1
                + self.seg_weight * loss_seg
                + self.sem_aux_weight * loss_sem
                + self.mask_iou_weight * loss_miou
            )
            return total, (
                total.detach(),
                loss_box.detach(),
                loss_cls.detach(),
                loss_l1.detach(),
                (
                    loss_seg
                    + (self.sem_aux_weight / max(self.seg_weight, 1e-6)) * loss_sem
                    + (self.mask_iou_weight / max(self.seg_weight, 1e-6)) * loss_miou
                ).detach(),
            )


class DetectionDistillLoss(nn.Module):
    """
    Zero-inference-cost Logit + CIoU Box Knowledge Distillation:
      - Confidence-weighted soft BCE on classification logits (focuses on objects + hard negatives)
      - Confidence-weighted CIoU distillation on decoded boxes.
    Works across any backbone sizes (e.g., B4 -> B2) because all scales share the (8,16,32) anchor grid.
    """

    def __init__(
        self,
        strides: Sequence[int] = (8, 16, 32),
        temp: float = 2.0,
        box_weight: float = 1.0,
        student_signed_ltrb: bool = False,
        teacher_signed_ltrb: bool = False,
    ) -> None:
        super().__init__()
        self.strides = tuple(strides)
        self.temp = float(temp)
        self.box_weight = float(box_weight)
        self.s_signed_ltrb = bool(student_signed_ltrb)
        self.t_signed_ltrb = bool(teacher_signed_ltrb)
        self.last_kd_cls: Optional[torch.Tensor] = None
        self.last_kd_box: Optional[torch.Tensor] = None

    def forward(
        self,
        student_preds: Tuple[List[torch.Tensor], List[torch.Tensor]],
        teacher_preds: Tuple[List[torch.Tensor], List[torch.Tensor]],
    ) -> torch.Tensor:
        s_box_outs, s_cls_outs = student_preds
        t_box_outs, t_cls_outs = teacher_preds
        device = s_box_outs[0].device

        with torch.amp.autocast(device_type=device.type, enabled=False):
            s_cls = torch.cat([x.flatten(2) for x in s_cls_outs], dim=2).float().transpose(1, 2)  # [B, N, C]
            t_cls = torch.cat([x.flatten(2) for x in t_cls_outs], dim=2).float().transpose(1, 2).detach()
            s_box = torch.cat([x.flatten(2) for x in s_box_outs], dim=2).float().transpose(1, 2)  # [B, N, 4]
            t_box = torch.cat([x.flatten(2) for x in t_box_outs], dim=2).float().transpose(1, 2).detach()

            t_probs = t_cls.sigmoid()
            t_conf = t_probs.max(dim=-1).values  # [B, N]
            cls_w = t_conf  # [B, N]
            cls_norm = cls_w.sum().clamp(min=1.0)
            kd_cls_per = F.binary_cross_entropy_with_logits(s_cls, t_probs, reduction="none").sum(dim=-1)
            loss_kd_cls = (kd_cls_per * cls_w).sum() / cls_norm

            # Weight by the squared confidence of the teacher, to focus on real objects
            fg_w = t_conf * t_conf
            fg_norm = fg_w.sum().clamp(min=1.0)
            anchors, _ = cell_centers([x.shape[-2:] for x in s_box_outs], self.strides, device)
            s_ltrb = s_box if self.s_signed_ltrb else F.relu(s_box)
            t_ltrb = t_box if self.t_signed_ltrb else F.relu(t_box)
            s_xyxy = boxes_from_distances(s_ltrb, anchors.unsqueeze(0))
            t_xyxy = boxes_from_distances(t_ltrb, anchors.unsqueeze(0))
            loss_kd_box = ((1.0 - box_iou_aligned(s_xyxy, t_xyxy, complete=True)) * fg_w).sum() / fg_norm

            self.last_kd_cls = loss_kd_cls.detach()
            self.last_kd_box = loss_kd_box.detach()
            return loss_kd_cls + self.box_weight * loss_kd_box


# =============================================================================
# 8. Post-Processing (NMS) & Evaluation (Pure-PyTorch mAP + Official COCOeval)
# =============================================================================

@torch.no_grad()
def postprocess(
    boxes_xyxy: torch.Tensor,   # [B, N, 4]
    scores: torch.Tensor,       # [B, N, C]
    conf_thresh: float = 0.001,
    iou_thresh: float = 0.65,
    max_det: int = 300,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Run confidence filtering + per-class batched NMS on decoded predictions."""
    results = []
    for boxes, cls_scores in zip(boxes_xyxy, scores):
        # Multi-label detection (top candidates above conf_thresh)
        cand_a, cand_c = (cls_scores > conf_thresh).nonzero(as_tuple=True)
        if cand_a.numel() == 0:
            empty_b = boxes.new_zeros((0, 4))
            empty_s = cls_scores.new_zeros((0,))
            empty_c = cand_c.new_zeros((0,))
            results.append((empty_b, empty_s, empty_c))
            continue

        b = boxes[cand_a]
        s = cls_scores[cand_a, cand_c]
        c = cand_c
        valid = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
        if not valid.all():
            b, s, c = b[valid], s[valid], c[valid]
            if s.numel() == 0:
                results.append((boxes.new_zeros((0, 4)), cls_scores.new_zeros((0,)), cand_c.new_zeros((0,))))
                continue

        if s.numel() > 10_000:
            top_idx = torch.topk(s, 10_000).indices
            b, s, c = b[top_idx], s[top_idx], c[top_idx]

        # batched_nms separates classes by shifting boxes, which needs coordinates of 0 or more
        keep = tv_ops.batched_nms(b - b.min().clamp(max=0), s, c, iou_thresh)[:max_det]
        results.append((b[keep], s[keep], c[keep]))
    return results


@torch.no_grad()
def postprocess_seg(
    boxes_xyxy: torch.Tensor,   # [B, N, 4]
    scores: torch.Tensor,       # [B, N, C]
    mask_coeffs: torch.Tensor,  # [B, N, M]
    conf_thresh: float = 0.001,
    iou_thresh: float = 0.65,
    max_det: int = 300,
    mask_iou: Optional[torch.Tensor] = None,  # optional [B, N, 1] predicted mask IoU in [0, 1]
):
    """Run confidence filtering + per-class batched NMS keeping matched mask coefficients (and optional mask_iou)."""
    results = []
    has_miou = mask_iou is not None
    miou_iter = mask_iou if has_miou else [None] * len(boxes_xyxy)
    for boxes, cls_scores, mc, miou in zip(boxes_xyxy, scores, mask_coeffs, miou_iter):
        cand_a, cand_c = (cls_scores > conf_thresh).nonzero(as_tuple=True)
        if cand_a.numel() == 0:
            empty = (
                boxes.new_zeros((0, 4)),
                cls_scores.new_zeros((0,)),
                cand_c.new_zeros((0,)),
                mc.new_zeros((0, mc.shape[-1])),
            )
            results.append((*empty, cls_scores.new_zeros((0,))) if has_miou else empty)
            continue
        b = boxes[cand_a]
        s = cls_scores[cand_a, cand_c]
        c = cand_c
        m = mc[cand_a]
        mi = miou[cand_a, 0] if (has_miou and miou is not None) else None
        valid = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
        if not valid.all():
            b, s, c, m = b[valid], s[valid], c[valid], m[valid]
            if mi is not None:
                mi = mi[valid]
            if s.numel() == 0:
                empty = (
                    boxes.new_zeros((0, 4)),
                    cls_scores.new_zeros((0,)),
                    cand_c.new_zeros((0,)),
                    mc.new_zeros((0, mc.shape[-1])),
                )
                results.append((*empty, cls_scores.new_zeros((0,))) if has_miou else empty)
                continue
        if s.numel() > 10_000:
            top_idx = torch.topk(s, 10_000).indices
            b, s, c, m = b[top_idx], s[top_idx], c[top_idx], m[top_idx]
            if mi is not None:
                mi = mi[top_idx]
        min_xy = b.amin()
        b_nms = b - min_xy if min_xy < 0.0 else b
        keep = tv_ops.batched_nms(b_nms, s, c, iou_thresh)[:max_det]
        if mi is not None:
            results.append((b[keep], s[keep], c[keep], m[keep], mi[keep]))
        else:
            results.append((b[keep], s[keep], c[keep], m[keep]))
    return results


@torch.no_grad()
def decode_instance_masks_to_orig(
    mc: torch.Tensor,           # [K, M]
    proto: torch.Tensor,        # [M, Hm, Wm]
    orig_boxes: torch.Tensor,   # [K, 4] xyxy in original image pixel coords
    orig_h: int,
    orig_w: int,
    imgsz: int,
    scale: float,
    pad_x: float,
    pad_y: float,
    chunk_size: int = 128,
) -> np.ndarray:
    """
    Sub-pixel exact GPU decoding of K ProtoNet masks into [K, orig_h, orig_w] uint8 binary masks
    cropped to orig_boxes. Uses FP16 grid_sample on CUDA to cut VRAM & sync overhead.
    """
    k = int(mc.shape[0])
    if k == 0 or orig_h <= 0 or orig_w <= 0:
        return np.zeros((0, max(1, orig_h), max(1, orig_w)), dtype=np.uint8)
    device = proto.device
    use_fp16 = device.type == "cuda"
    hm, wm = int(proto.shape[-2]), int(proto.shape[-1])
    proto_flat = proto.float().flatten(1)
    ox = torch.arange(orig_w, device=device, dtype=torch.float32) + 0.5
    oy = torch.arange(orig_h, device=device, dtype=torch.float32) + 0.5
    nx = 2.0 * ((ox * scale + pad_x) / float(imgsz)) - 1.0
    ny = 2.0 * ((oy * scale + pad_y) / float(imgsz)) - 1.0
    grid_y, grid_x = torch.meshgrid(ny, nx, indexing="ij")
    grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0)
    if use_fp16:
        grid = grid.half()

    out_chunks = []
    ox_1d = ox.view(1, 1, orig_w)
    oy_1d = oy.view(1, orig_h, 1)
    for start in range(0, k, chunk_size):
        end = min(k, start + chunk_size)
        m_logits = torch.mm(mc[start:end].float(), proto_flat).view(1, end - start, hm, wm)
        if use_fp16:
            m_logits = m_logits.half()
        m_up = F.grid_sample(
            m_logits, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        ).squeeze(0)
        ob = orig_boxes[start:end]
        in_box = (
            (ox_1d >= ob[:, 0].view(-1, 1, 1))
            & (ox_1d <= ob[:, 2].view(-1, 1, 1))
            & (oy_1d >= ob[:, 1].view(-1, 1, 1))
            & (oy_1d <= ob[:, 3].view(-1, 1, 1))
        )
        bin_m = ((m_up > 0.0) & in_box).to(torch.uint8)
        out_chunks.append(bin_m.cpu().numpy())
    return np.concatenate(out_chunks, axis=0)


@torch.no_grad()
def decode_instance_masks_to_rles(
    mc: torch.Tensor,           # [K, M]
    proto: torch.Tensor,        # [M, Hm, Wm]
    orig_boxes: torch.Tensor,   # [K, 4] xyxy in original image pixel coords
    orig_h: int,
    orig_w: int,
    imgsz: int,
    scale: float,
    pad_x: float,
    pad_y: float,
    chunk_size: int = 128,
) -> List[Dict[str, Any]]:
    """Decode ProtoNet masks to COCO compressed RLEs using pycocotools.mask.encode (BSD)."""
    from pycocotools import mask as mask_utils

    bin_masks = decode_instance_masks_to_orig(
        mc=mc,
        proto=proto,
        orig_boxes=orig_boxes,
        orig_h=orig_h,
        orig_w=orig_w,
        imgsz=imgsz,
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
        chunk_size=chunk_size,
    )
    if bin_masks.shape[0] == 0:
        return []
    rles = mask_utils.encode(np.asfortranarray(bin_masks.transpose(1, 2, 0)))
    for rle in rles:
        if isinstance(rle["counts"], bytes):
            rle["counts"] = rle["counts"].decode("ascii")
    return rles


def compute_map_pure(
    predictions: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    ground_truths: List[Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, float]:
    """
    Zero-dependency COCO-style mAP@50 and mAP@50:95 across images.
    predictions[i]   = (boxes [P,4] xyxy, scores [P], labels [P])
    ground_truths[i] = (boxes [G,4] xyxy, labels [G])
    """
    iou_thresholds = np.linspace(0.5, 0.95, 10)
    all_classes = set()
    for _, gl in ground_truths:
        all_classes.update(int(x) for x in gl)
    if not all_classes:
        return {"mAP50": 0.0, "mAP50_95": 0.0}

    ap_matrix = []
    for cls_id in sorted(all_classes):
        gt_by_img: Dict[int, np.ndarray] = {}
        total_gt = 0
        for img_i, (gb, gl) in enumerate(ground_truths):
            m = gl == cls_id
            if np.any(m):
                gt_by_img[img_i] = gb[m]
                total_gt += int(m.sum())
        if total_gt == 0:
            continue

        det_img, det_score, det_box = [], [], []
        for img_i, (pb, ps, pl) in enumerate(predictions):
            m = pl == cls_id
            if np.any(m):
                det_img.extend([img_i] * int(m.sum()))
                det_score.append(ps[m])
                det_box.append(pb[m])

        if not det_box:
            ap_matrix.append(np.zeros(len(iou_thresholds)))
            continue

        scores = np.concatenate(det_score)
        boxes = np.concatenate(det_box, axis=0)
        img_ids = np.array(det_img, dtype=np.int64)
        order = np.argsort(-scores)
        boxes, img_ids = boxes[order], img_ids[order]

        tp = np.zeros((len(boxes), len(iou_thresholds)), dtype=np.float32)
        matched = {
            (img_i, ti): np.zeros(len(gb), dtype=bool)
            for img_i, gb in gt_by_img.items()
            for ti in range(len(iou_thresholds))
        }

        for di in range(len(boxes)):
            ii = int(img_ids[di])
            if ii not in gt_by_img:
                continue
            gb = gt_by_img[ii]
            b = boxes[di]
            ix1 = np.maximum(b[0], gb[:, 0])
            iy1 = np.maximum(b[1], gb[:, 1])
            ix2 = np.minimum(b[2], gb[:, 2])
            iy2 = np.minimum(b[3], gb[:, 3])
            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
            area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
            area_g = np.maximum(0.0, gb[:, 2] - gb[:, 0]) * np.maximum(0.0, gb[:, 3] - gb[:, 1])
            ious = inter / (area_b + area_g - inter + 1e-7)
            best_g = int(np.argmax(ious))
            best_iou = float(ious[best_g])
            for ti, thr in enumerate(iou_thresholds):
                if best_iou >= thr and not matched[(ii, ti)][best_g]:
                    matched[(ii, ti)][best_g] = True
                    tp[di, ti] = 1.0

        cls_aps = []
        for ti in range(len(iou_thresholds)):
            tpc = np.cumsum(tp[:, ti])
            fpc = np.cumsum(1.0 - tp[:, ti])
            rec = tpc / max(total_gt, 1)
            prec = tpc / np.maximum(tpc + fpc, 1e-9)
            cls_aps.append(average_precision_101(rec, prec))
        ap_matrix.append(np.array(cls_aps))

    arr = np.stack(ap_matrix, axis=0)
    return {"mAP50": float(arr[:, 0].mean()), "mAP50_95": float(arr.mean())}


# =============================================================================
# 9. Datasets, Augmentations & Fast Auto-Downloaders
# =============================================================================

def apply_hsv_jitter(img_np: np.ndarray, h_gain: float = 0.015, s_gain: float = 0.5, v_gain: float = 0.35) -> np.ndarray:
    """Fast numpy brightness/contrast/channel jitter (no OpenCV dependency)."""
    x = img_np.astype(np.float32)
    # Brightness & saturation-like channel scaling
    v = random.uniform(1.0 - v_gain, 1.0 + v_gain)
    s = random.uniform(1.0 - s_gain, 1.0 + s_gain)
    gray = x.mean(axis=2, keepdims=True)
    x = (gray + (x - gray) * s) * v
    if h_gain > 0:
        gains = np.array([random.uniform(1 - h_gain * 4, 1 + h_gain * 4) for _ in range(3)], dtype=np.float32)
        x = x * gains[None, None, :]
    return np.clip(x, 0, 255).astype(np.uint8)


class SyntheticDetDataset(Dataset):
    """
    Zero-download deterministic synthetic dataset (5 colored geometric shapes).
    Useful for instant smoke tests, gradient checks, and verifying overfit mAP -> 0.9+.
    """

    COLORS = [
        (230, 57, 70),   # 0: red circle
        (29, 130, 210),  # 1: blue square
        (42, 157, 143),  # 2: teal triangle
        (244, 162, 97),  # 3: orange diamond
        (155, 93, 229),  # 4: purple wide rect
    ]

    def __init__(
        self,
        num_samples: int = 160,
        imgsz: int = 640,
        seed: int = 42,
        augment: bool = False,
        return_masks: bool = False,
        soft_masks: bool = False,
        roi_mask_sz: int = 0,
        roi_mask_expand: float = 1.125,
    ) -> None:
        self.num_samples = num_samples
        self.imgsz = imgsz
        self.seed = seed
        self.augment = augment
        self.return_masks = bool(return_masks)
        self.soft_masks = bool(soft_masks)
        self.roi_mask_sz = int(roi_mask_sz) if self.return_masks else 0
        self.roi_mask_expand = float(roi_mask_expand)
        self.mask_sz = imgsz // 4
        self.num_classes = len(self.COLORS)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        rng = random.Random(self.seed + idx * 9973)
        s = self.imgsz
        bg = (rng.randint(25, 65), rng.randint(25, 65), rng.randint(30, 70))
        img = Image.new("RGB", (s, s), bg)
        draw = ImageDraw.Draw(img)

        # Subtle background grid texture
        step = max(32, s // 10)
        grid_c = tuple(min(255, c + 12) for c in bg)
        for g in range(0, s, step):
            draw.line([(g, 0), (g, s)], fill=grid_c, width=1)
            draw.line([(0, g), (s, g)], fill=grid_c, width=1)

        boxes, labels, masks = [], [], []
        ms = self.mask_sz
        n_obj = rng.randint(2, 6)
        for _ in range(n_obj):
            cls_id = rng.randrange(self.num_classes)
            bw = rng.randint(max(24, s // 14), max(48, s // 4))
            bh = bw if cls_id != 4 else max(20, bw // 2)
            x1 = rng.randint(8, s - bw - 8)
            y1 = rng.randint(8, s - bh - 8)
            x2, y2 = x1 + bw, y1 + bh
            col = self.COLORS[cls_id]
            m_img = Image.new("L", (ms, ms), 0) if self.return_masks else None
            m_draw = ImageDraw.Draw(m_img) if m_img is not None else None
            sc = ms / float(s)
            mx1, my1, mx2, my2 = x1 * sc, y1 * sc, x2 * sc, y2 * sc
            if cls_id == 0:
                draw.ellipse([x1, y1, x2, y2], fill=col)
                if m_draw is not None:
                    m_draw.ellipse([mx1, my1, mx2, my2], fill=1)
            elif cls_id in (1, 4):
                draw.rectangle([x1, y1, x2, y2], fill=col)
                if m_draw is not None:
                    m_draw.rectangle([mx1, my1, mx2, my2], fill=1)
            elif cls_id == 2:
                draw.polygon([(x1 + bw // 2, y1), (x1, y2), (x2, y2)], fill=col)
                if m_draw is not None:
                    m_draw.polygon([((mx1 + mx2) * 0.5, my1), (mx1, my2), (mx2, my2)], fill=1)
            else:
                mx, my = x1 + bw // 2, y1 + bh // 2
                draw.polygon([(mx, y1), (x2, my), (mx, y2), (x1, my)], fill=col)
                if m_draw is not None:
                    mmx, mmy = (mx1 + mx2) * 0.5, (my1 + my2) * 0.5
                    m_draw.polygon([(mmx, my1), (mx2, mmy), (mmx, my2), (mx1, mmy)], fill=1)
            boxes.append([float(x1), float(y1), float(x2), float(y2)])
            labels.append(cls_id)
            if m_img is not None:
                m_arr = np.array(m_img, dtype=np.uint8)
                if self.soft_masks:
                    m_arr = (m_arr * 255).astype(np.uint8)
                masks.append(m_arr)

        arr = np.array(img, dtype=np.uint8, copy=True)
        boxes_np = np.array(boxes, dtype=np.float32)
        labels_np = np.array(labels, dtype=np.int64)
        masks_np = np.stack(masks, axis=0) if (self.return_masks and masks) else np.zeros((0, ms, ms), dtype=np.uint8)
        roi_masks_np: Optional[np.ndarray] = None
        if self.roi_mask_sz > 0:
            rsz = self.roi_mask_sz
            if len(boxes_np) > 0:
                roi_list = []
                for bi in range(len(boxes_np)):
                    bx1, by1, bx2, by2 = boxes_np[bi]
                    cx, cy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
                    rw = max(1.0, (bx2 - bx1) * self.roi_mask_expand)
                    rh = max(1.0, (by2 - by1) * self.roi_mask_expand)
                    rx1, ry1 = cx - 0.5 * rw, cy - 0.5 * rh
                    u = (np.arange(rsz, dtype=np.float32) + 0.5) / float(rsz)
                    gx_r = np.clip((rx1 + u * rw) * (ms / float(s)) - 0.5, 0.0, float(ms - 1))
                    gy_r = np.clip((ry1 + u * rh) * (ms / float(s)) - 0.5, 0.0, float(ms - 1))
                    ix_r = np.rint(gx_r).astype(np.int32)
                    iy_r = np.rint(gy_r).astype(np.int32)
                    src_m = masks_np[bi] if self.soft_masks else (masks_np[bi] * 255).astype(np.uint8)
                    roi_list.append(src_m[np.ix_(iy_r, ix_r)])
                roi_masks_np = np.stack(roi_list, axis=0).astype(np.uint8)
            else:
                roi_masks_np = np.zeros((0, rsz, rsz), dtype=np.uint8)

        if self.augment and random.random() < 0.5:
            arr = arr[:, ::-1, :].copy()
            x1_new = s - boxes_np[:, 2]
            x2_new = s - boxes_np[:, 0]
            boxes_np[:, 0], boxes_np[:, 2] = x1_new, x2_new
            if self.return_masks and len(masks_np) > 0:
                masks_np = masks_np[:, :, ::-1].copy()
            if roi_masks_np is not None and len(roi_masks_np) > 0:
                roi_masks_np = roi_masks_np[:, :, ::-1].copy()

        tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()  # uint8 [3, H, W]
        meta = {"img_id": idx, "scale": 1.0, "pad_x": 0.0, "pad_y": 0.0, "orig_w": float(s), "orig_h": float(s)}
        if self.return_masks:
            if roi_masks_np is not None:
                return (
                    tensor,
                    torch.from_numpy(boxes_np),
                    torch.from_numpy(labels_np),
                    meta,
                    torch.from_numpy(masks_np),
                    torch.from_numpy(roi_masks_np),
                )
            return tensor, torch.from_numpy(boxes_np), torch.from_numpy(labels_np), meta, torch.from_numpy(masks_np)
        return tensor, torch.from_numpy(boxes_np), torch.from_numpy(labels_np), meta


_CORE_TJ_PID: int = -1
_CORE_TJ_HANDLE = None  # False if unavailable, else (TurboJPEG(), TJPF_RGB)


def _get_core_turbojpeg():
    """Lazy per-process PyTurboJPEG handle (forkserver/worker safe)."""
    global _CORE_TJ_PID, _CORE_TJ_HANDLE
    pid = os.getpid()
    if pid != _CORE_TJ_PID:
        _CORE_TJ_PID = pid
        try:
            from turbojpeg import TJPF_RGB, TurboJPEG  # type: ignore

            _CORE_TJ_HANDLE = (TurboJPEG(), TJPF_RGB)
        except Exception:
            _CORE_TJ_HANDLE = False
    return None if _CORE_TJ_HANDLE is False else _CORE_TJ_HANDLE


def _load_rgb_fast(path: Path, raw_bytes: Optional[bytes] = None) -> np.ndarray:
    """Fast RGB uint8 loader: single-pass EXIF-safe PyTurboJPEG SIMD, OpenCV/PIL fallback."""
    tj = _get_core_turbojpeg()
    if tj is not None:
        raw = raw_bytes
        if raw is None and path.suffix.lower() in (".jpg", ".jpeg"):
            try:
                raw = path.read_bytes()
            except OSError:
                raw = None
        # Only take TurboJPEG fast path for non-EXIF JPEGs so EXIF orientation matches cv2.imread 100%
        if raw is not None and len(raw) > 2 and raw[0] == 0xFF and raw[1] == 0xD8 and b"Exif" not in raw[:256]:
            try:
                return tj[0].decode(raw, pixel_format=tj[1])
            except Exception:
                pass
        if raw is not None and raw_bytes is None:
            raw_bytes = raw
    if cv2 is not None:
        if raw_bytes is not None:
            buf = np.frombuffer(raw_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        else:
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is not None:
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if raw_bytes is not None:
        return np.array(Image.open(io.BytesIO(raw_bytes)).convert("RGB"), dtype=np.uint8, copy=True)
    return np.array(Image.open(path).convert("RGB"), dtype=np.uint8, copy=True)


def _resize_rgb_fast(img_np: np.ndarray, nw: int, nh: int) -> np.ndarray:
    if img_np.shape[1] == nw and img_np.shape[0] == nh:
        return img_np
    if cv2 is not None:
        return cv2.resize(img_np, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return np.array(Image.fromarray(img_np).resize((nw, nh), Image.BILINEAR), dtype=np.uint8, copy=True)


class BaseDetDataset(Dataset):
    """Fast OpenCV letterbox + RTMDet-style CachedMosaic (2s canvas + Copy-Paste + scale/translate) + CachedMixUp."""

    def __init__(
        self,
        imgsz: int = 640,
        augment: bool = False,
        mosaic_prob: float = 1.0,
        mixup_prob: float = 0.15,
        copy_paste_prob: float = 0.0,
        scale_jitter: float = 0.5,
        scale_min: float = 0.0,
        scale_max: float = 0.0,
        small_cp_priority: bool = False,
        multi_label: bool = False,
        clean_scale_jitter: float = 0.0,
        translate_jitter: float = 0.1,
        gpu_augment: bool = True,
        max_cached_images: int = 256,
        max_cached_mixup: int = 16,
        return_masks: bool = False,
        soft_masks: bool = False,
        roi_mask_sz: int = 0,
        roi_mask_expand: float = 1.125,
        hwc_output: bool = False,
    ) -> None:
        self.imgsz = imgsz
        self.return_masks = bool(return_masks)
        self.soft_masks = bool(soft_masks)
        self.roi_mask_sz = int(roi_mask_sz) if self.return_masks else 0
        self.roi_mask_expand = float(roi_mask_expand)
        self.hwc_output = bool(hwc_output)
        self.mask_sz = imgsz // 4
        self.augment = augment
        self.mosaic_prob = mosaic_prob if augment else 0.0
        self.mixup_prob = mixup_prob if augment else 0.0
        self.copy_paste_prob = copy_paste_prob if augment else 0.0
        self.scale_jitter = scale_jitter if augment else 0.0
        self.scale_min = float(scale_min) if augment else 0.0
        self.scale_max = float(scale_max) if augment else 0.0
        self.small_cp_priority = bool(small_cp_priority) if augment else False
        self.multi_label = bool(multi_label)
        self.clean_scale_jitter = clean_scale_jitter if augment else 0.0
        self.translate_jitter = translate_jitter if augment else 0.0
        self.hsv_aug = True if augment else False
        self.hflip_aug = True if augment else False
        self.gpu_augment = gpu_augment
        self._max_cached_images = max_cached_images
        self._max_cached_mixup = max_cached_mixup
        # Lazily populated per DataLoader worker process (zero cross-process locking)
        self._img_cache: Optional[deque] = None
        self._mix_cache: Optional[deque] = None
        self._cv2_configured = False

    def _ensure_worker_state(self) -> None:
        if not self._cv2_configured:
            if cv2 is not None:
                cv2.setNumThreads(0)
                try:
                    cv2.ocl.setUseOpenCL(False)
                except Exception:
                    pass
            self._cv2_configured = True
        if self._img_cache is None:
            self._img_cache = deque(maxlen=self._max_cached_images)
        if self._mix_cache is None:
            self._mix_cache = deque(maxlen=self._max_cached_mixup)

    def load_raw_np(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        raise NotImplementedError

    def load_raw_with_polys(
        self, idx: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, Optional[List[List[np.ndarray]]]]:
        img_np, boxes, labels, img_id = self.load_raw_np(idx)
        return img_np, boxes, labels, img_id, None

    def _rasterize_polys(
        self,
        polys: Optional[List[List[np.ndarray]]],
        boxes: np.ndarray,
    ) -> np.ndarray:
        """Rasterize per-instance polygon rings into [N, mask_sz, mask_sz] uint8 clipped to each bbox."""
        ms = self.mask_sz
        n = len(boxes)
        if n == 0:
            return np.zeros((0, ms, ms), dtype=np.uint8)
        if cv2 is None:
            raise RuntimeError("OpenCV (cv2) is required for segmentation mask rasterization")
        sc = ms / float(self.imgsz)
        out = np.zeros((n, ms, ms), dtype=np.uint8)
        if polys is None:
            return out
        if self.soft_masks:
            # Draw at 4 times the size, with pixel centers at -0.5 (shift=4).
            # This matches pycocotools and F.grid_sample(..., align_corners=False).
            ss = 4
            sc_s = sc * float(ss)
            for i in range(n):
                rings = polys[i] if i < len(polys) else []
                if not rings:
                    continue
                bx1 = max(0, min(ms, int(math.floor(float(boxes[i, 0]) * sc))))
                by1 = max(0, min(ms, int(math.floor(float(boxes[i, 1]) * sc))))
                bx2 = max(0, min(ms, int(math.ceil(float(boxes[i, 2]) * sc))))
                by2 = max(0, min(ms, int(math.ceil(float(boxes[i, 3]) * sc))))
                bw_p, bh_p = bx2 - bx1, by2 - by1
                if bw_p <= 0 or bh_p <= 0:
                    continue
                roi = np.zeros((bh_p * ss, bw_p * ss), dtype=np.uint8)
                off_s = np.array([bx1 * float(ss) + 0.5, by1 * float(ss) + 0.5], dtype=np.float32)
                scaled_rings = [
                    np.rint((r * sc_s - off_s) * 16.0).astype(np.int32)
                    for r in rings
                    if len(r) >= 3
                ]
                if scaled_rings:
                    # Fill each ring individually (union semantics match COCO multipart polygons without XOR gaps)
                    for sr in scaled_rings:
                        cv2.fillPoly(roi, [sr], 255, shift=4)
                    sub = roi.reshape(bh_p, ss, bw_p, ss).mean(axis=(1, 3))
                    out[i, by1:by2, bx1:bx2] = np.rint(sub).astype(np.uint8)
            return out

        for i in range(n):
            rings = polys[i] if i < len(polys) else []
            if not rings:
                continue
            bx1 = max(0, min(ms, int(math.floor(float(boxes[i, 0]) * sc))))
            by1 = max(0, min(ms, int(math.floor(float(boxes[i, 1]) * sc))))
            bx2 = max(0, min(ms, int(math.ceil(float(boxes[i, 2]) * sc))))
            by2 = max(0, min(ms, int(math.ceil(float(boxes[i, 3]) * sc))))
            if bx2 <= bx1 or by2 <= by1:
                continue
            m = np.zeros((ms, ms), dtype=np.uint8)
            scaled_rings = [np.rint(r * sc).astype(np.int32) for r in rings if len(r) >= 3]
            if scaled_rings:
                cv2.fillPoly(m, scaled_rings, 1)
                out[i, by1:by2, bx1:bx2] = m[by1:by2, bx1:bx2]
        return out

    def _rasterize_roi_polys(
        self,
        polys: Optional[List[List[np.ndarray]]],
        boxes: np.ndarray,
    ) -> np.ndarray:
        """Rasterize 2x supersampled ROI-local [N, R, R] uint8 [0..255] masks over expand * bbox."""
        rsz = self.roi_mask_sz
        n = len(boxes)
        if n == 0 or rsz <= 0:
            return np.zeros((n, max(0, rsz), max(0, rsz)), dtype=np.uint8)
        if cv2 is None:
            raise RuntimeError("OpenCV (cv2) is required for ROI mask rasterization")
        out = np.zeros((n, rsz, rsz), dtype=np.uint8)
        if polys is None:
            return out
        ss = 2
        rs = rsz * ss
        exp = float(self.roi_mask_expand)
        for i in range(n):
            rings = polys[i] if i < len(polys) else []
            if not rings:
                continue
            x1, y1, x2, y2 = float(boxes[i, 0]), float(boxes[i, 1]), float(boxes[i, 2]), float(boxes[i, 3])
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            rw = max(1.0, (x2 - x1) * exp)
            rh = max(1.0, (y2 - y1) * exp)
            rx1, ry1 = cx - 0.5 * rw, cy - 0.5 * rh
            sx, sy = float(rs) / rw, float(rs) / rh
            roi = np.zeros((rs, rs), dtype=np.uint8)
            off = np.array([rx1, ry1], dtype=np.float32)
            scale_xy = np.array([sx, sy], dtype=np.float32)
            for r in rings:
                if len(r) < 3:
                    continue
                pts = np.rint(((r - off) * scale_xy - 0.5) * 16.0).astype(np.int32)
                cv2.fillPoly(roi, [pts], 255, shift=4)
            sub = roi.reshape(rsz, ss, rsz, ss).mean(axis=(1, 3))
            out[i] = np.rint(sub).astype(np.uint8)
        return out

    def _load_resized(
        self, idx: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, Optional[List[List[np.ndarray]]]]:
        if self.copy_paste_prob > 0.0 or self.return_masks:
            img_np, boxes, labels, img_id, polys = self.load_raw_with_polys(idx)
        else:
            img_np, boxes, labels, img_id = self.load_raw_np(idx)
            polys = None
        h0, w0 = img_np.shape[:2]
        r = self.imgsz / float(max(w0, h0))
        nw, nh = max(1, int(round(w0 * r))), max(1, int(round(h0 * r)))
        if (nw, nh) != (w0, h0):
            img_np = _resize_rgb_fast(img_np, nw, nh)
            sx, sy = nw / float(w0), nh / float(h0)
            if len(boxes) > 0:
                boxes = boxes.copy()
                boxes[:, [0, 2]] *= sx
                boxes[:, [1, 3]] *= sy
            if polys is not None:
                scale_xy = np.array([sx, sy], dtype=np.float32)
                polys = [[ring * scale_xy for ring in obj_rings] for obj_rings in polys]
        return img_np, boxes, labels, img_id, polys

    def _load_letterboxed(self, idx: int):
        self._ensure_worker_state()
        if self.return_masks:
            img_np, boxes, labels, img_id, polys = self.load_raw_with_polys(idx)
        else:
            img_np, boxes, labels, img_id = self.load_raw_np(idx)
            polys = None
        h0, w0 = img_np.shape[:2]
        s = self.imgsz
        base_scale = min(s / float(w0), s / float(h0))
        valid: Optional[np.ndarray] = None
        if self.augment and self.clean_scale_jitter > 0.0:
            j_scale = random.uniform(max(0.4, 1.0 - self.clean_scale_jitter), 1.0 + self.clean_scale_jitter)
            scale = base_scale * j_scale
            nw, nh = max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))
            if (nw, nh) != (w0, h0):
                img_np = _resize_rgb_fast(img_np, nw, nh)
            tx = random.uniform(-self.translate_jitter, self.translate_jitter) * s if self.translate_jitter > 0.0 else 0.0
            ty = random.uniform(-self.translate_jitter, self.translate_jitter) * s if self.translate_jitter > 0.0 else 0.0
            pad_x = int(round((s - nw) * 0.5 + tx))
            pad_y = int(round((s - nh) * 0.5 + ty))
            canvas = np.full((s, s, 3), 114, dtype=np.uint8)
            dx1, dy1 = max(0, pad_x), max(0, pad_y)
            dx2, dy2 = min(s, pad_x + nw), min(s, pad_y + nh)
            sx1, sy1 = dx1 - pad_x, dy1 - pad_y
            sx2, sy2 = sx1 + (dx2 - dx1), sy1 + (dy2 - dy1)
            if dx2 > dx1 and dy2 > dy1:
                canvas[dy1:dy2, dx1:dx2] = img_np[sy1:sy2, sx1:sx2]
            if len(boxes) > 0:
                boxes = boxes.copy()
                boxes[:, [0, 2]] = boxes[:, [0, 2]] * scale + pad_x
                boxes[:, [1, 3]] = boxes[:, [1, 3]] * scale + pad_y
                boxes, valid = cut_boxes(boxes, (0, 0, s, s), min_side=2.0, min_visible=0.1)
                labels = labels[valid]
        else:
            scale = base_scale
            nw, nh = max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))
            if (nw, nh) != (w0, h0):
                img_np = _resize_rgb_fast(img_np, nw, nh)
            pad_x = (s - nw) // 2
            pad_y = (s - nh) // 2
            canvas = np.full((s, s, 3), 114, dtype=np.uint8)
            canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = img_np
            if len(boxes) > 0:
                boxes = boxes.copy()
                boxes[:, [0, 2]] = boxes[:, [0, 2]] * scale + pad_x
                boxes[:, [1, 3]] = boxes[:, [1, 3]] * scale + pad_y
                boxes, valid = cut_boxes(boxes, (0, 0, s, s), min_side=2.0, min_visible=0.0)
                labels = labels[valid]

        masks_out: Optional[np.ndarray] = None
        roi_masks_out: Optional[np.ndarray] = None
        if self.return_masks:
            if polys is not None and valid is not None:
                off = np.array([float(pad_x), float(pad_y)], dtype=np.float32)
                t_polys = [[r * float(scale) + off for r in polys[i]] for i in valid]
                masks_out = self._rasterize_polys(t_polys, boxes)
                if self.roi_mask_sz > 0:
                    roi_masks_out = self._rasterize_roi_polys(t_polys, boxes)
            else:
                masks_out = np.zeros((len(boxes), self.mask_sz, self.mask_sz), dtype=np.uint8)
                if self.roi_mask_sz > 0:
                    roi_masks_out = np.zeros((len(boxes), self.roi_mask_sz, self.roi_mask_sz), dtype=np.uint8)
        meta = {
            "img_id": img_id,
            "scale": scale,
            "pad_x": float(pad_x),
            "pad_y": float(pad_y),
            "orig_w": float(w0),
            "orig_h": float(h0),
        }
        return canvas, boxes, labels, meta, masks_out, roi_masks_out

    def _load_mosaic(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
        self._ensure_worker_state()
        assert self._img_cache is not None
        s = self.imgsz
        xc = random.randint(s // 2, 3 * s // 2)
        yc = random.randint(s // 2, 3 * s // 2)

        # Decode only 1 image per sample; pull 3 companions from per-worker FIFO cache (4x faster CPU)
        cur = self._load_resized(idx)
        if len(self._img_cache) >= 3:
            companions = random.sample(list(self._img_cache), 3)
        else:
            companions = [self._load_resized(random.randrange(len(self))) for _ in range(3)]
            for c in companions:
                self._img_cache.append(c)
        self._img_cache.append(cur)
        tiles = [cur, *companions]

        canvas = np.full((2 * s, 2 * s, 3), 114, dtype=np.uint8)
        all_boxes: List[np.ndarray] = []
        all_labels: List[np.ndarray] = []
        all_pasted: List[np.ndarray] = []
        all_polys: List[List[np.ndarray]] = []
        if (self.copy_paste_prob > 0.0 or self.return_masks) and cv2 is None:
            raise RuntimeError("OpenCV (cv2) is required when --copy-paste > 0 or --task seg")

        for slot, (img_np, boxes, labels, _, polys) in enumerate(tiles):
            pasted = 0
            if self.copy_paste_prob > 0.0 and polys is not None and random.random() < self.copy_paste_prob:
                d_img, d_boxes, d_labels, _, d_polys = random.choice(self._img_cache)
                if d_polys is not None:
                    img_np, boxes, labels, polys, pasted = copy_paste(
                        img_np, boxes, labels, polys, (d_img, d_boxes, d_labels, d_polys),
                        smallest_first=self.small_cp_priority,
                        shared_boxes=self.multi_label,
                    )
            nh, nw = img_np.shape[:2]
            (x1, y1, x2, y2), (dx, dy) = mosaic_tile(slot, (xc, yc), (nw, nh), (2 * s, 2 * s))
            canvas[y1:y2, x1:x2] = img_np[y1 - dy:y2 - dy, x1 - dx:x2 - dx]
            if len(boxes) == 0:
                continue
            shift = np.array([dx, dy, dx, dy], dtype=np.float32)
            cut, kept = cut_boxes(boxes + shift, (x1, y1, x2, y2), min_side=2.0, min_visible=0.1)
            all_boxes.append(cut)
            all_labels.append(labels[kept])
            all_pasted.append(kept >= len(boxes) - pasted)
            if self.return_masks:
                # Outlines stay uncut: they are clipped to their box when rasterized
                all_polys.extend([r + shift[:2] for r in polys[i]] if polys is not None else [] for i in kept)

        b_canvas = np.concatenate(all_boxes) if all_boxes else np.zeros((0, 4), dtype=np.float32)
        l_canvas = np.concatenate(all_labels) if all_labels else np.zeros((0,), dtype=np.int64)
        is_pasted = np.concatenate(all_pasted) if all_pasted else np.zeros((0,), dtype=bool)

        # Random scale [scale_min, scale_max] or [1 - scale_jitter, 1 + scale_jitter] + translation crop/pad
        if self.scale_min > 0.0 and self.scale_max > 0.0:
            scale = random.uniform(self.scale_min, self.scale_max)
        elif self.scale_jitter > 0.0:
            scale = random.uniform(max(0.25, 1.0 - self.scale_jitter), 1.0 + self.scale_jitter)
        else:
            scale = 1.0
        win = max(64, int(round(s / scale)))
        tx = random.uniform(-self.translate_jitter, self.translate_jitter) * s if self.translate_jitter > 0.0 else 0.0
        ty = random.uniform(-self.translate_jitter, self.translate_jitter) * s if self.translate_jitter > 0.0 else 0.0
        if win <= 2 * s:
            wx1 = max(0, min(2 * s - win, int(round(s + tx - win * 0.5))))
            wy1 = max(0, min(2 * s - win, int(round(s + ty - win * 0.5))))
            crop_np = canvas[wy1:wy1 + win, wx1:wx1 + win]
        else:
            # Support true <0.5x zoom-out by pasting 2s x 2s canvas onto a win x win gray-114 canvas
            wx1 = max(2 * s - win, min(0, int(round(s + tx - win * 0.5))))
            wy1 = max(2 * s - win, min(0, int(round(s + ty - win * 0.5))))
            crop_np = np.full((win, win, 3), 114, dtype=np.uint8)
            pad_l, pad_t = -wx1, -wy1
            crop_np[pad_t:pad_t + 2 * s, pad_l:pad_l + 2 * s] = canvas

        out_img = _resize_rgb_fast(crop_np, s, s) if win != s else crop_np.copy()

        masks_out: Optional[np.ndarray] = None
        roi_masks_out: Optional[np.ndarray] = None
        if len(b_canvas) > 0:
            gain = s / float(win)
            off = np.array([wx1, wy1, wx1, wy1], dtype=np.float32)
            boxes_out, valid = cut_boxes((b_canvas - off) * gain, (0, 0, s, s), min_side=2.0, min_visible=0.1)
            labels_out = l_canvas[valid]
            if self.return_masks:
                t_polys = [[(r - off[:2]) * float(gain) for r in all_polys[i]] for i in valid]
                masks_out = self._rasterize_polys(t_polys, boxes_out)
                if self.roi_mask_sz > 0:
                    roi_masks_out = self._rasterize_roi_polys(t_polys, boxes_out)
                if self.soft_masks:
                    is_pasted_v = is_pasted[valid]
                    if is_pasted_v.any() and (~is_pasted_v).any():
                        fg_union = masks_out[is_pasted_v].max(axis=0)
                        bg_keep = (255 - fg_union).astype(np.uint8)
                        masks_out[~is_pasted_v] = np.minimum(masks_out[~is_pasted_v], bg_keep[None, :, :])
                        if roi_masks_out is not None and cv2 is not None:
                            rsz = self.roi_mask_sz
                            exp = float(self.roi_mask_expand)
                            u_r = (np.arange(rsz, dtype=np.float32) + 0.5) / float(rsz)
                            sc_m = float(self.mask_sz) / float(self.imgsz)
                            for oi in np.nonzero(~is_pasted_v)[0]:
                                x1o, y1o, x2o, y2o = boxes_out[oi]
                                cxo, cyo = 0.5 * (x1o + x2o), 0.5 * (y1o + y2o)
                                rwo, rho = max(1.0, (x2o - x1o) * exp), max(1.0, (y2o - y1o) * exp)
                                map_x = ((cxo - 0.5 * rwo + u_r * rwo) * sc_m - 0.5).astype(np.float32)
                                map_y = ((cyo - 0.5 * rho + u_r * rho) * sc_m - 0.5).astype(np.float32)
                                mx_2d, my_2d = np.meshgrid(map_x, map_y)
                                bg_roi = cv2.remap(
                                    bg_keep, mx_2d, my_2d, interpolation=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=255,
                                )
                                roi_masks_out[oi] = np.minimum(roi_masks_out[oi], bg_roi)
        else:
            boxes_out = np.zeros((0, 4), dtype=np.float32)
            labels_out = np.zeros((0,), dtype=np.int64)
            if self.return_masks:
                masks_out = np.zeros((0, self.mask_sz, self.mask_sz), dtype=np.uint8)
                if self.roi_mask_sz > 0:
                    roi_masks_out = np.zeros((0, self.roi_mask_sz, self.roi_mask_sz), dtype=np.uint8)
        return out_img, boxes_out, labels_out, {
            "img_id": idx, "scale": 1.0, "pad_x": 0.0, "pad_y": 0.0, "cp_pasted": int(is_pasted.sum()),
        }, masks_out, roi_masks_out

    def __getitem__(self, idx: int):
        if self.augment and random.random() < self.mosaic_prob:
            arr, boxes, labels, meta, masks, roi_masks = self._load_mosaic(idx)
            assert self._mix_cache is not None
            if self.mixup_prob > 0.0:
                if len(self._mix_cache) > 0 and random.random() < self.mixup_prob:
                    arr2, boxes2, labels2, masks2, roi_masks2 = random.choice(self._mix_cache)
                    r = float(np.random.beta(32.0, 32.0))
                    if cv2 is not None:
                        arr = cv2.addWeighted(arr, r, arr2, 1.0 - r, 0.0)
                    else:
                        arr = (arr.astype(np.float32) * r + arr2.astype(np.float32) * (1.0 - r)).astype(np.uint8)
                    if len(boxes2) > 0:
                        boxes = np.concatenate([boxes, boxes2], axis=0) if len(boxes) > 0 else boxes2.copy()
                        labels = np.concatenate([labels, labels2], axis=0) if len(labels) > 0 else labels2.copy()
                        if self.return_masks and masks is not None and masks2 is not None:
                            masks = np.concatenate([masks, masks2], axis=0) if len(masks) > 0 else masks2.copy()
                        if self.roi_mask_sz > 0 and roi_masks is not None and roi_masks2 is not None:
                            roi_masks = np.concatenate([roi_masks, roi_masks2], axis=0) if len(roi_masks) > 0 else roi_masks2.copy()
                else:
                    # Only cache pure (unmixed) mosaics so MixUp never compounds >2 mosaics
                    self._mix_cache.append((arr, boxes, labels, masks, roi_masks))
        else:
            arr, boxes, labels, meta, masks, roi_masks = self._load_letterboxed(idx)

        if self.augment and not self.gpu_augment:
            if self.hsv_aug:
                arr = apply_hsv_jitter(arr)
            if self.hflip_aug and random.random() < 0.5:
                arr = arr[:, ::-1, :].copy()
                if len(boxes) > 0:
                    boxes = boxes.copy()
                    x1 = float(self.imgsz) - boxes[:, 2]
                    x2 = float(self.imgsz) - boxes[:, 0]
                    boxes[:, 0], boxes[:, 2] = x1, x2
                if self.return_masks and masks is not None and len(masks) > 0:
                    masks = masks[:, :, ::-1].copy()
                if self.roi_mask_sz > 0 and roi_masks is not None and len(roi_masks) > 0:
                    roi_masks = roi_masks[:, :, ::-1].copy()

        if self.hwc_output:
            tensor = torch.from_numpy(np.ascontiguousarray(arr))  # uint8 [H, W, 3] (zero-copy -> GPU channels_last)
        else:
            tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()  # uint8 [3, H, W]
        if self.return_masks:
            assert masks is not None
            if roi_masks is not None:
                return (
                    tensor,
                    torch.from_numpy(boxes.astype(np.float32)),
                    torch.from_numpy(labels.astype(np.int64)),
                    meta,
                    torch.from_numpy(masks),
                    torch.from_numpy(roi_masks),
                )
            return (
                tensor,
                torch.from_numpy(boxes.astype(np.float32)),
                torch.from_numpy(labels.astype(np.int64)),
                meta,
                torch.from_numpy(masks),
            )
        return (
            tensor,
            torch.from_numpy(boxes.astype(np.float32)),
            torch.from_numpy(labels.astype(np.int64)),
            meta,
        )


class YOLODataset(BaseDetDataset):
    """Standard YOLO format dataset (`images/*.jpg` + `labels/*.txt`, normalized cx cy w h)."""

    IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(
        self,
        images_dir: Path,
        labels_dir: Path,
        imgsz: int = 640,
        augment: bool = False,
        mosaic_prob: float = 1.0,
        mixup_prob: float = 0.15,
        copy_paste_prob: float = 0.0,
        scale_jitter: float = 0.5,
        scale_min: float = 0.0,
        scale_max: float = 0.0,
        small_cp_priority: bool = False,
        multi_label: bool = False,
        clean_scale_jitter: float = 0.0,
        translate_jitter: float = 0.1,
        gpu_augment: bool = True,
        hwc_output: bool = False,
    ) -> None:
        super().__init__(
            imgsz=imgsz, augment=augment, mosaic_prob=mosaic_prob,
            mixup_prob=mixup_prob, copy_paste_prob=copy_paste_prob,
            scale_jitter=scale_jitter, scale_min=scale_min, scale_max=scale_max,
            small_cp_priority=small_cp_priority,
            multi_label=multi_label,
            clean_scale_jitter=clean_scale_jitter, translate_jitter=translate_jitter,
            gpu_augment=gpu_augment, hwc_output=hwc_output,
        )
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.image_paths = sorted(
            p for p in self.images_dir.rglob("*") if p.suffix.lower() in self.IMG_EXTS
        )
        if not self.image_paths:
            raise FileNotFoundError(f"No images found in {self.images_dir}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def load_raw_np(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        img_path = self.image_paths[idx]
        img_np = _load_rgb_fast(img_path)
        h, w = img_np.shape[:2]
        rel = img_path.relative_to(self.images_dir).with_suffix(".txt")
        lbl_path = self.labels_dir / rel
        boxes, labels = [], []
        if lbl_path.exists():
            for line in lbl_path.read_text().splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id = int(float(parts[0]))
                cx, cy, bw, bh = (float(v) for v in parts[1:5])
                x1 = (cx - bw * 0.5) * w
                y1 = (cy - bh * 0.5) * h
                x2 = (cx + bw * 0.5) * w
                y2 = (cy + bh * 0.5) * h
                if x2 > x1 + 1.0 and y2 > y1 + 1.0:
                    boxes.append([x1, y1, x2, y2])
                    labels.append(cls_id)
        if boxes:
            return img_np, np.array(boxes, dtype=np.float32), np.array(labels, dtype=np.int64), idx
        return img_np, np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64), idx


class COCODetDataset(BaseDetDataset):
    """Native COCO 2017 JSON dataset (`images` folder + `instances_*.json`) with RAM cache & compact polygon Copy-Paste."""

    def __init__(
        self,
        images_dir: Path,
        ann_json: Path,
        imgsz: int = 640,
        augment: bool = False,
        mosaic_prob: float = 1.0,
        mixup_prob: float = 0.15,
        copy_paste_prob: float = 0.0,
        scale_jitter: float = 0.5,
        scale_min: float = 0.0,
        scale_max: float = 0.0,
        small_cp_priority: bool = False,
        multi_label: bool = False,
        clean_scale_jitter: float = 0.0,
        translate_jitter: float = 0.1,
        filter_empty: bool = False,
        gpu_augment: bool = True,
        ram_cache: bool = False,
        return_masks: bool = False,
        soft_masks: bool = False,
        roi_mask_sz: int = 0,
        roi_mask_expand: float = 1.125,
        hwc_output: bool = False,
    ) -> None:
        super().__init__(
            imgsz=imgsz, augment=augment, mosaic_prob=mosaic_prob,
            mixup_prob=mixup_prob, copy_paste_prob=copy_paste_prob,
            scale_jitter=scale_jitter, scale_min=scale_min, scale_max=scale_max,
            small_cp_priority=small_cp_priority,
            multi_label=multi_label,
            clean_scale_jitter=clean_scale_jitter, translate_jitter=translate_jitter,
            gpu_augment=gpu_augment, return_masks=return_masks, soft_masks=soft_masks,
            roi_mask_sz=roi_mask_sz, roi_mask_expand=roi_mask_expand,
            hwc_output=hwc_output,
        )
        self.images_dir = Path(images_dir)
        self.ann_json = Path(ann_json)
        t_json = time.perf_counter()
        data = json.loads(self.ann_json.read_text())
        need_polys = bool(return_masks or (augment and copy_paste_prob > 0.0))

        anns_by_img: Dict[int, List[Tuple[List[float], int, Optional[List[List[float]]]]]] = {}
        for ann in data["annotations"]:
            if ann.get("iscrowd", 0):
                continue
            cid = ann["category_id"]
            if cid not in COCO_CAT_TO_IDX:
                continue
            x, y, w, h = ann["bbox"]
            if w <= 1.0 or h <= 1.0:
                continue
            seg_rings: Optional[List[List[float]]] = None
            if need_polys:
                raw_seg = ann.get("segmentation")
                if isinstance(raw_seg, list):
                    rings = [r for r in raw_seg if isinstance(r, list) and len(r) >= 6 and (len(r) % 2 == 0)]
                    if rings:
                        seg_rings = rings
            anns_by_img.setdefault(ann["image_id"], []).append(
                ([float(x), float(y), float(x + w), float(y + h)], COCO_CAT_TO_IDX[cid], seg_rings)
            )

        # Flat NumPy arrays, which the data workers can share without copying
        self.sample_ids: np.ndarray
        self.sample_fnames: List[str] = []
        img_ids_list: List[int] = []
        img_ann_offs: List[int] = [0]
        ann_boxes_list: List[List[float]] = []
        ann_labels_list: List[int] = []

        ann_ring_offs: List[int] = [0]
        ring_pt_offs: List[int] = [0]
        poly_chunks: List[np.ndarray] = []
        total_pts = 0

        for img_info in data["images"]:
            img_id = int(img_info["id"])
            img_anns = anns_by_img.get(img_id, [])
            if filter_empty and not img_anns:
                continue
            img_ids_list.append(img_id)
            self.sample_fnames.append(img_info["file_name"])
            for bbox, cls_idx, seg_rings in img_anns:
                ann_boxes_list.append(bbox)
                ann_labels_list.append(cls_idx)
                if need_polys:
                    if seg_rings:
                        for ring in seg_rings:
                            pts = np.asarray(ring, dtype=np.float32).reshape(-1, 2)
                            poly_chunks.append(pts)
                            total_pts += pts.shape[0]
                            ring_pt_offs.append(total_pts)
                    ann_ring_offs.append(len(ring_pt_offs) - 1)
            img_ann_offs.append(len(ann_labels_list))

        self.sample_ids = np.asarray(img_ids_list, dtype=np.int64)
        self._img_ann_offs = np.asarray(img_ann_offs, dtype=np.int32)
        self._ann_boxes = (
            np.asarray(ann_boxes_list, dtype=np.float32)
            if ann_boxes_list else np.zeros((0, 4), dtype=np.float32)
        )
        self._ann_labels = (
            np.asarray(ann_labels_list, dtype=np.int64)
            if ann_labels_list else np.zeros((0,), dtype=np.int64)
        )

        if need_polys:
            self._ann_ring_offs = np.asarray(ann_ring_offs, dtype=np.int32)
            self._ring_pt_offs = np.asarray(ring_pt_offs, dtype=np.int32)
            self._poly_pts = (
                np.concatenate(poly_chunks, axis=0)
                if poly_chunks else np.zeros((0, 2), dtype=np.float32)
            )
            poly_mb = (
                self._poly_pts.nbytes + self._ring_pt_offs.nbytes + self._ann_ring_offs.nbytes
            ) / (1024 ** 2)
            print(
                f"[data] Packed {len(self._ann_labels)} COCO instances / {len(self._ring_pt_offs) - 1} polygon rings "
                f"into flat NumPy ({poly_mb:.1f} MB) in {time.perf_counter() - t_json:.1f}s",
                flush=True,
            )
        else:
            self._ann_ring_offs = None
            self._ring_pt_offs = None
            self._poly_pts = None

        self.jpeg_cache: Optional[List[bytes]] = None
        if ram_cache:
            t0 = time.perf_counter()
            self.jpeg_cache = [(self.images_dir / fname).read_bytes() for fname in self.sample_fnames]
            total_gb = sum(len(b) for b in self.jpeg_cache) / (1024 ** 3)
            print(
                f"[data] Cached {len(self.jpeg_cache)} JPEGs in RAM ({total_gb:.2f} GB) in {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    def __len__(self) -> int:
        return len(self.sample_fnames)

    def load_raw_np(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        img_id = int(self.sample_ids[idx])
        fname = self.sample_fnames[idx]
        raw_bytes = self.jpeg_cache[idx] if self.jpeg_cache is not None else None
        img_np = _load_rgb_fast(self.images_dir / fname, raw_bytes=raw_bytes)
        a0, a1 = int(self._img_ann_offs[idx]), int(self._img_ann_offs[idx + 1])
        if a1 > a0:
            boxes = self._ann_boxes[a0:a1].copy()
            labels = self._ann_labels[a0:a1].copy()
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)
            labels = np.zeros((0,), dtype=np.int64)
        return img_np, boxes, labels, img_id

    def load_raw_with_polys(
        self, idx: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, Optional[List[List[np.ndarray]]]]:
        img_np, boxes, labels, img_id = self.load_raw_np(idx)
        if self._poly_pts is None or self._ann_ring_offs is None or self._ring_pt_offs is None:
            return img_np, boxes, labels, img_id, None
        a0, a1 = int(self._img_ann_offs[idx]), int(self._img_ann_offs[idx + 1])
        polys: List[List[np.ndarray]] = []
        for ai in range(a0, a1):
            r0, r1 = int(self._ann_ring_offs[ai]), int(self._ann_ring_offs[ai + 1])
            if r1 > r0:
                rings = [
                    self._poly_pts[int(self._ring_pt_offs[ri]):int(self._ring_pt_offs[ri + 1])]
                    for ri in range(r0, r1)
                ]
                polys.append(rings)
            else:
                polys.append([])
        return img_np, boxes, labels, img_id, polys


def collate_det_batch(batch):
    """Pad variable-length GT boxes (and optional instance masks + ROI-local high-res masks) per image."""
    imgs = torch.stack([b[0] for b in batch], dim=0)
    metas = [b[3] for b in batch]
    has_masks = len(batch[0]) >= 5
    has_roi = len(batch[0]) >= 6
    max_gt = max((len(b[1]) for b in batch), default=0)
    bs = len(batch)

    gt_boxes = torch.zeros((bs, max_gt, 4), dtype=torch.float32)
    gt_labels = torch.zeros((bs, max_gt, 1), dtype=torch.long)
    gt_mask = torch.zeros((bs, max_gt, 1), dtype=torch.bool)
    if has_masks:
        mh, mw = int(batch[0][4].shape[-2]), int(batch[0][4].shape[-1])
        gt_masks = torch.zeros((bs, max_gt, mh, mw), dtype=torch.uint8)
        if has_roi:
            rh, rw = int(batch[0][5].shape[-2]), int(batch[0][5].shape[-1])
            gt_roi_masks = torch.zeros((bs, max_gt, rh, rw), dtype=torch.uint8)
            for i, (_, boxes, labels, _, masks, roi_masks) in enumerate(batch):
                n = len(boxes)
                if n > 0:
                    gt_boxes[i, :n] = boxes
                    gt_labels[i, :n, 0] = labels
                    gt_mask[i, :n, 0] = True
                    gt_masks[i, :n] = masks
                    gt_roi_masks[i, :n] = roi_masks
            return imgs, gt_boxes, gt_labels, gt_mask, gt_masks, gt_roi_masks, metas
        for i, (_, boxes, labels, _, masks) in enumerate(batch):
            n = len(boxes)
            if n > 0:
                gt_boxes[i, :n] = boxes
                gt_labels[i, :n, 0] = labels
                gt_mask[i, :n, 0] = True
                gt_masks[i, :n] = masks
        return imgs, gt_boxes, gt_labels, gt_mask, gt_masks, metas
    for i, (_, boxes, labels, _) in enumerate(batch):
        n = len(boxes)
        if n > 0:
            gt_boxes[i, :n] = boxes
            gt_labels[i, :n, 0] = labels
            gt_mask[i, :n, 0] = True
    return imgs, gt_boxes, gt_labels, gt_mask, metas


def _download_and_unzip(url: str, dest_dir: Path, zip_name: str) -> Tuple[float, float]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / zip_name
    t_dl = 0.0
    if not zip_path.exists():
        t0 = time.perf_counter()
        print(f"[data] Downloading {url} -> {zip_path}", flush=True)
        if shutil.which("aria2c"):
            subprocess.run(
                [
                    "aria2c", "-x16", "-s16", "-k1M",
                    "--console-log-level=warn", "--summary-interval=30",
                    "-d", str(dest_dir), "-o", zip_name, url,
                ],
                check=True,
            )
        elif shutil.which("curl"):
            subprocess.run(["curl", "-fSL", "--retry", "3", "-o", str(zip_path), url], check=True)
        else:
            urllib.request.urlretrieve(url, zip_path)
        t_dl = time.perf_counter() - t0
        size_mb = zip_path.stat().st_size / (1024 * 1024)
        print(
            f"[data] Downloaded {zip_name} ({size_mb:.1f} MB) in {t_dl:.1f}s ({size_mb / max(t_dl, 1e-3):.1f} MB/s)",
            flush=True,
        )

    t1 = time.perf_counter()
    if shutil.which("unzip"):
        subprocess.run(["unzip", "-q", "-o", str(zip_path), "-d", str(dest_dir)], check=True)
    else:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dest_dir)
    t_uz = time.perf_counter() - t1
    print(f"[data] Extracted {zip_name} in {t_uz:.1f}s", flush=True)
    zip_path.unlink(missing_ok=True)
    return t_dl, t_uz


def prepare_coco2017(data_dir: Path) -> Path:
    root = data_dir / "coco2017"
    files = [
        ("http://images.cocodataset.org/annotations/annotations_trainval2017.zip", root / "annotations" / "instances_val2017.json", "annotations_trainval2017.zip"),
        ("http://images.cocodataset.org/zips/val2017.zip", root / "val2017", "val2017.zip"),
        ("http://images.cocodataset.org/zips/train2017.zip", root / "train2017", "train2017.zip"),
    ]
    missing = [(url, zname) for url, marker, zname in files if not marker.exists()]
    if missing:
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(missing)) as ex:
            futs = [ex.submit(_download_and_unzip, url, root, zname) for url, zname in missing]
            for f in futs:
                f.result()
        print(f"[data] COCO 2017 ready in {time.perf_counter() - t0:.1f}s total (parallel)", flush=True)
    return root


# =============================================================================
# 10. Training Utilities: EMA, Optimizer, Scheduler, Eval, Checkpoint, HF Sync
# =============================================================================

class ModelEMA:
    """Vectorized Exponential Moving Average (`torch._foreach_lerp_` = 1 fused kernel vs 800)."""

    def __init__(self, model: nn.Module, decay: float = 0.9999, tau: float = 2000.0) -> None:
        raw = getattr(model, "_orig_mod", model)
        self.ema = copy.deepcopy(raw).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.tau = tau
        self.updates = 0
        self._ema_fp: List[torch.Tensor] = []
        self._src_fp: List[torch.Tensor] = []
        self._ema_other: List[torch.Tensor] = []
        self._src_other: List[torch.Tensor] = []
        self._bind(raw)

    def _bind(self, raw_model: nn.Module) -> None:
        self._ema_fp.clear()
        self._src_fp.clear()
        self._ema_other.clear()
        self._src_other.clear()
        src_sd = raw_model.state_dict()
        for k, v in self.ema.state_dict().items():
            src_v = src_sd[k]
            # AnnealedLABBias.alpha is a schedule, not a weight: copy it, do not average it
            if v.dtype.is_floating_point and not k.endswith(".alpha"):
                self._ema_fp.append(v)
                self._src_fp.append(src_v)
            else:
                self._ema_other.append(v)
                self._src_other.append(src_v)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / self.tau))
        if self._ema_fp:
            torch._foreach_lerp_(self._ema_fp, self._src_fp, 1.0 - d)
        if self._ema_other:
            if hasattr(torch, "_foreach_copy_"):
                torch._foreach_copy_(self._ema_other, self._src_other)
            else:
                for ev, sv in zip(self._ema_other, self._src_other):
                    ev.copy_(sv)


def _newton_schulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization (Keller Jordan Muon, MIT)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    use_bf16 = g.is_cuda and torch.cuda.get_device_capability(g.device)[0] >= 8
    x = g.to(torch.bfloat16) if use_bf16 else g.float()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x


def _batched_newton_schulz5(
    mats: List[torch.Tensor],
    steps: int = 5,
    out_dtypes: Optional[List[torch.dtype]] = None,
) -> List[torch.Tensor]:
    """`_newton_schulz5` for many matrices. Those of the same shape run together, which is about 3 times faster."""
    a, b, c = 3.4445, -4.7750, 2.0315
    results: List[Optional[torch.Tensor]] = [None] * len(mats)
    buckets: Dict[Tuple[int, int, torch.device, bool], List[Tuple[int, torch.Tensor, bool]]] = {}
    cap_cache: Dict[torch.device, bool] = {}

    for idx, g in enumerate(mats):
        dev = g.device
        use_bf16 = cap_cache.get(dev)
        if use_bf16 is None:
            use_bf16 = g.is_cuda and torch.cuda.get_device_capability(dev)[0] >= 8
            cap_cache[dev] = use_bf16
        r, col = g.size(0), g.size(1)
        transposed = r > col
        sm, lg = (col, r) if transposed else (r, col)
        buckets.setdefault((sm, lg, dev, use_bf16), []).append((idx, g, transposed))

    for (_sm, _lg, _dev, use_bf16), items in buckets.items():
        work_dtype = torch.bfloat16 if use_bf16 else torch.float32
        xs = [
            (g.T if transposed else g).to(dtype=work_dtype)
            for (_idx, g, transposed) in items
        ]
        X = torch.stack(xs, dim=0)
        norms = X.flatten(1).norm(dim=1).view(-1, 1, 1)
        X = X / (norms + 1e-7)
        for _ in range(steps):
            A = torch.bmm(X, X.transpose(1, 2))
            B_mat = torch.bmm(A, A)
            B_mat.mul_(c).add_(A, alpha=b)
            X = torch.bmm(B_mat, X).add_(X, alpha=a)
        for (idx, _g, transposed), out_x in zip(items, X.unbind(0)):
            if transposed:
                out_x = out_x.T
            if out_dtypes is not None:
                out_x = out_x.to(dtype=out_dtypes[idx])
            results[idx] = out_x

    return [r for r in results if r is not None]


class MuAdamW(torch.optim.Optimizer):
    """Hybrid Muon + AdamW optimizer (MIT Muon + Moonlight arXiv:2502.16982 RMS scaling).

    - Param groups with `use_muon=True` (hidden dense 2D/4D conv/linear weights) use
      Nesterov momentum + batched 5-step Newton-Schulz orthogonalization with Moonlight
      RMS update matching `0.2 * sqrt(max(m, n))` + decoupled weight decay, allowing the
      exact same learning rate and differential backbone LR schedule as AdamW.
    - Param groups with `use_muon=False` (1D BN/biases, depthwise convs, final output
      projections) use fused CUDA decoupled AdamW (with CPU fallback).
    """

    def __init__(
        self,
        params: Sequence[Dict[str, Any]],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.05,
        muon_momentum: float = 0.95,
        ns_steps: int = 5,
    ) -> None:
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            muon_momentum=muon_momentum,
            ns_steps=ns_steps,
            use_muon=False,
        )
        super().__init__(params, defaults)
        self._ns_graph_cache: Dict[Any, Tuple[torch.cuda.CUDAGraph, List[torch.Tensor], List[torch.Tensor]]] = {}

    def _run_muon_ns5(
        self,
        ps: List[torch.Tensor],
        upds: List[torch.Tensor],
        ns_steps: int,
    ) -> List[torch.Tensor]:
        """Run batched Newton-Schulz5, auto-capturing a reusable CUDAGraph on CUDA."""
        all_cuda = bool(ps) and all(p.is_cuda for p in ps)
        if (
            all_cuda
            and len(ps) >= 4
            and hasattr(torch.cuda, "CUDAGraph")
            and not torch.cuda.is_current_stream_capturing()
        ):
            dev = ps[0].device
            if all(p.device == dev for p in ps):
                key = (ns_steps, dev, tuple((id(p), tuple(p.shape), p.dtype) for p in ps))
                cached = self._ns_graph_cache.get(key)
                if cached is None:
                    # Cap cache size so transient probe/freeze subsets never leak VRAM
                    if len(self._ns_graph_cache) >= 2:
                        self._ns_graph_cache.clear()
                    static_in = [torch.empty_like(u) for u in upds]
                    static_out = [torch.empty_like(p) for p in ps]
                    out_dtypes = [p.dtype for p in ps]
                    torch._foreach_copy_(static_in, upds)
                    s = torch.cuda.Stream(device=dev)
                    s.wait_stream(torch.cuda.current_stream(device=dev))
                    with torch.cuda.stream(s):
                        for _ in range(2):
                            mats = [u.reshape(u.size(0), -1) for u in static_in]
                            orths = _batched_newton_schulz5(mats, steps=ns_steps, out_dtypes=out_dtypes)
                            for dst, o in zip(static_out, orths):
                                dst.copy_(o.reshape_as(dst))
                    torch.cuda.current_stream(device=dev).wait_stream(s)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        mats = [u.reshape(u.size(0), -1) for u in static_in]
                        orths = _batched_newton_schulz5(mats, steps=ns_steps, out_dtypes=out_dtypes)
                        for dst, o in zip(static_out, orths):
                            dst.copy_(o.reshape_as(dst))
                    cached = (graph, static_in, static_out)
                    self._ns_graph_cache[key] = cached
                graph, static_in, static_out = cached
                torch._foreach_copy_(static_in, upds)
                graph.replay()
                return static_out
        mats_2d = [u.reshape(u.size(0), -1) for u in upds]
        out_dtypes = [p.dtype for p in ps]
        orths_2d = _batched_newton_schulz5(mats_2d, steps=ns_steps, out_dtypes=out_dtypes)
        return [o.reshape_as(p) for o, p in zip(orths_2d, ps)]

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        use_foreach = (
            hasattr(torch, "_foreach_lerp_")
            and hasattr(torch, "_foreach_lerp")
            and hasattr(torch, "_foreach_mul_")
            and hasattr(torch, "_foreach_add_")
        )
        has_fused_adamw = hasattr(torch, "_fused_adamw_")

        # Collect the matrices of all groups, so the orthogonalization runs once
        # and not once per group
        muon_batches: Dict[int, Tuple[List[torch.Tensor], List[torch.Tensor], List[float], List[float]]] = {}

        for group in self.param_groups:
            lr = float(group["lr"])
            if lr == 0.0:
                continue
            wd = float(group["weight_decay"])
            if group.get("use_muon", False):
                mom = float(group.get("muon_momentum", 0.95))
                ns_steps = int(group.get("ns_steps", 5))
                ps: List[torch.Tensor] = []
                gs: List[torch.Tensor] = []
                bufs: List[torch.Tensor] = []
                for p in group["params"]:
                    g = p.grad
                    if g is None:
                        continue
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    ps.append(p)
                    gs.append(g)
                    bufs.append(state["momentum_buffer"])
                if not ps:
                    continue

                if use_foreach:
                    torch._foreach_lerp_(bufs, gs, 1.0 - mom)
                    upds = list(torch._foreach_lerp(gs, bufs, mom))
                else:
                    upds = []
                    for g, buf in zip(gs, bufs):
                        buf.lerp_(g, 1.0 - mom)
                        upds.append(g.lerp(buf, mom))

                mb = muon_batches.setdefault(ns_steps, ([], [], [], []))
                wd_factor = 1.0 - lr * wd
                for p, u in zip(ps, upds):
                    r = p.size(0)
                    col = p.numel() // r
                    mb[0].append(p)
                    mb[1].append(u)
                    mb[2].append(-lr * 0.2 * math.sqrt(max(r, col)))
                    mb[3].append(wd_factor)
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                cuda_buckets: Dict[Tuple[torch.device, torch.dtype], Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]] = {}
                fallback_items: List[Tuple[torch.Tensor, torch.Tensor]] = []

                for p in group["params"]:
                    g = p.grad
                    if g is None:
                        continue
                    if has_fused_adamw and p.is_cuda and not p.is_complex():
                        state = self.state[p]
                        if len(state) == 0:
                            state["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                            state["exp_avg"] = torch.zeros_like(p)
                            state["exp_avg_sq"] = torch.zeros_like(p)
                        else:
                            # Resume from older checkpoints storing int or CPU step
                            st_step = state.get("step", 0)
                            if not isinstance(st_step, torch.Tensor):
                                state["step"] = torch.tensor(float(st_step), dtype=torch.float32, device=p.device)
                            elif st_step.device != p.device or st_step.dtype != torch.float32:
                                state["step"] = st_step.to(device=p.device, dtype=torch.float32)
                        key = (p.device, p.dtype)
                        bucket = cuda_buckets.get(key)
                        if bucket is None:
                            bucket = ([], [], [], [], [])
                            cuda_buckets[key] = bucket
                        bucket[0].append(p)
                        bucket[1].append(g)
                        bucket[2].append(state["exp_avg"])
                        bucket[3].append(state["exp_avg_sq"])
                        bucket[4].append(state["step"])
                    else:
                        fallback_items.append((p, g))

                for b_ps, b_gs, b_m1, b_m2, b_steps in cuda_buckets.values():
                    torch._foreach_add_(b_steps, 1)
                    torch._fused_adamw_(
                        b_ps,
                        b_gs,
                        b_m1,
                        b_m2,
                        [],
                        b_steps,
                        amsgrad=False,
                        lr=lr,
                        beta1=beta1,
                        beta2=beta2,
                        weight_decay=wd,
                        eps=eps,
                        maximize=False,
                        grad_scale=None,
                        found_inf=None,
                    )

                for p, g in fallback_items:
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    st_step = state["step"]
                    if isinstance(st_step, torch.Tensor):
                        st_step.add_(1.0)
                        step_t = float(st_step.item())
                    else:
                        state["step"] = st_step + 1
                        step_t = float(state["step"])
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    bc1 = 1.0 - beta1 ** step_t
                    bc2 = 1.0 - beta2 ** step_t
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    p.addcdiv_(exp_avg, denom, value=-lr / bc1)

        # Execute globally-batched Muon Newton-Schulz5 + foreach param update
        for ns_steps, (all_ps, all_upds, all_scales, all_wd_factors) in muon_batches.items():
            orths = self._run_muon_ns5(all_ps, all_upds, ns_steps)
            if use_foreach:
                if any(f != 1.0 for f in all_wd_factors):
                    torch._foreach_mul_(all_ps, all_wd_factors)
                torch._foreach_mul_(orths, all_scales)
                torch._foreach_add_(all_ps, orths)
            else:
                for p, orth, sc, wdf in zip(all_ps, orths, all_scales, all_wd_factors):
                    if wdf != 1.0:
                        p.mul_(wdf)
                    p.add_(orth, alpha=sc)
        return loss


_SEG_HEAD_PREFIXES = (
    "head.proto.",
    "head.mask_towers.",
    "head.mask_stems.",
    "head.mask_preds.",
    "head.mask_ctx_s16_to_s8.",
    "head.box_to_mask.",
    "head.sem_aux.",
    "head.mask_iou_preds.",
)


def _is_seg_head_param(pname: str) -> bool:
    return any(pname.startswith(prefix) for prefix in _SEG_HEAD_PREFIXES)


_POSE_HEAD_PREFIXES = (
    "head.kpt_stems.",
    "head.kpt_towers.",
    "head.kpt_preds.",
    "head.kpt_proxy_preds.",
    "head.kpt_vis_preds.",
    "head.kpt_pose_projs.",
    "head.kpt_ctx_s16_to_s8.",
    "head.kpt_ctx_s32_to_s16.",
    "head.box_to_kpt.",
    "head.kpt_oks_preds.",
    "head.kpt_hm_aux.",
    "head.dcc.",
)


def _is_pose_head_param(pname: str) -> bool:
    return any(pname.startswith(prefix) for prefix in _POSE_HEAD_PREFIXES)


_OBB_HEAD_PREFIXES = (
    "head.angle_stems.",
    "head.angle_strip_ctx.",
    "head.angle_preds.",
    "head.angle_ctx_s32_to_s16.",
    "head.angle_ctx_s16_to_s8.",
    "head.box_to_angle.",
    "head.obb_iou_preds.",
)


def _is_obb_head_param(pname: str) -> bool:
    return any(pname.startswith(prefix) for prefix in _OBB_HEAD_PREFIXES)


def _is_muon_matrix_param(name: str, param: torch.Tensor) -> bool:
    """True for hidden dense 2D/4D Conv/Linear weights suitable for Newton-Schulz Muon."""
    if param.ndim < 2 or name.endswith(".bias") or ".bn." in name:
        return False
    # Exclude depthwise convolutions (in_ch_per_group == 1) and scalar/1-channel projections
    if param.ndim == 4 and (param.shape[0] <= 1 or param.shape[1] <= 1):
        return False
    if param.ndim == 2 and min(param.shape[0], param.shape[1]) <= 1:
        return False
    # Exclude final output prediction heads, DCC attention/coord projections & zero-init residual shortcuts
    if any(
        tok in name
        for tok in (
            ".cls_preds.",
            ".box_preds.",
            ".mask_preds.",
            ".mask_iou_preds.",
            ".kpt_preds.",
            ".kpt_proxy_preds.",
            ".kpt_vis_preds.",
            ".kpt_pose_projs.",
            ".kpt_oks_preds.",
            ".kpt_hm_aux.out.",
            "head.dcc.",
            ".angle_preds.",
            ".obb_iou_preds.",
            ".angle_ctx_s32_to_s16.",
            ".angle_ctx_s16_to_s8.",
            ".box_to_angle.",
            ".ctx_s16_to_s8.",
            ".mask_ctx_s16_to_s8.",
            ".kpt_ctx_s16_to_s8.",
            ".kpt_ctx_s32_to_s16.",
            ".box_to_mask.",
            ".box_to_kpt.",
            ".p2_to_box.",
            ".p2_to_n3.",
            ".proto.out_proj.",
            ".sem_aux.out.",
            "proto_base",
            "gamma_",
        )
    ):
        return False
    if (".box_towers." in name or ".mask_towers." in name or ".kpt_towers." in name) and param.ndim == 4 and param.shape[-2:] == (1, 1):
        return False
    if ".angle_strip_ctx." in name and ".pw." in name:
        return False
    return True


def build_optimizer(
    model: LibreYOLO26,
    lr: float,
    lr_backbone_mult: float,
    weight_decay: float,
    fused: bool = True,
    *,
    optimizer: str = "adamw",
    momentum: float = 0.9,
    nesterov: bool = False,
    lr_neck_mult: float = 1.0,
    lr_head_trunk_mult: float = -1.0,
    backbone_stage_mults: str = "",
    l2sp_param_ids: Optional[set] = None,
    force_split_neck: bool = False,
    include_cls_in_head_trunk: bool = False,
    pretrained_fast_stem: bool = False,
    extra_adamw_params: Optional[Sequence[torch.nn.Parameter]] = None,
) -> torch.optim.Optimizer:
    """Build optimizer with differential backbone/stage-LLRD/neck/head-trunk LR, L2-SP zero-WD, and zero BN/bias decay."""
    optimizer = optimizer.lower()
    split_neck = bool(force_split_neck) or abs(float(lr_neck_mult) - 1.0) > 1e-9
    split_head_trunk = float(lr_head_trunk_mult) >= 0.0
    ht_mult = float(lr_head_trunk_mult) if split_head_trunk else 1.0
    stage_mults: Optional[Tuple[float, float, float, float]] = None
    if str(backbone_stage_mults or "").strip():
        vals = [float(v.strip()) for v in str(backbone_stage_mults).split(",") if v.strip()]
        if len(vals) != 4:
            raise ValueError(f"--backbone-stage-mults expects 4 comma-separated floats (s0,s1,s2,s3), got {backbone_stage_mults!r}")
        stage_mults = (vals[0], vals[1], vals[2], vals[3])
    l2sp_ids = l2sp_param_ids or set()

    def _bb_stage_idx(pname: str) -> int:
        if "stages_0" in pname or "stages.0" in pname or ".stem." in pname:
            return 0
        if "stages_1" in pname or "stages.1" in pname:
            return 1
        if "stages_2" in pname or "stages.2" in pname:
            return 2
        return 3

    def _is_cls_pred(pname: str) -> bool:
        return pname.startswith("head.cls_preds.")

    def _is_pretrained_head_trunk(pname: str) -> bool:
        if not split_head_trunk or not pname.startswith("head."):
            return False
        if not include_cls_in_head_trunk and pname.startswith("head.cls_preds."):
            return False
        return (
            (not _is_seg_head_param(pname))
            and (not _is_pose_head_param(pname))
            and (not _is_obb_head_param(pname))
        )

    # Bucket parameters by (lr_mult, use_muon, decay_flag, is_bb, is_nk, is_cls_pred, is_seg_head, is_pose_head, is_obb_head)
    buckets: Dict[Tuple[float, bool, bool, bool, bool, bool, bool, bool, bool], List[torch.nn.Parameter]] = {}
    is_cuda = False
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_cuda = is_cuda or param.is_cuda
        is_bb = name.startswith("backbone.") and not (
            getattr(model, "fast_stem", False)
            and not pretrained_fast_stem
            and name.startswith("backbone.net.stem.")
        )
        is_nk = (not is_bb) and split_neck and name.startswith("neck.")
        is_ht = (not is_bb) and (not is_nk) and _is_pretrained_head_trunk(name)
        is_cp = _is_cls_pred(name)
        is_sh = _is_seg_head_param(name)
        is_ph = _is_pose_head_param(name)
        is_oh = _is_obb_head_param(name) or (getattr(model, "task", "det") == "obb" and is_cp)
        if is_bb:
            p_mult = stage_mults[_bb_stage_idx(name)] if stage_mults is not None else float(lr_backbone_mult)
        elif is_nk:
            p_mult = float(lr_neck_mult)
        elif is_ht:
            p_mult = ht_mult
        else:
            p_mult = 1.0
        # Anchored L2-SP parameters use 0 decay toward 0 (decoupled L2-SP pulls toward w_init instead)
        no_decay = (param.ndim <= 1) or name.endswith(".bias") or (".bn." in name) or (id(param) in l2sp_ids)
        use_muon = (optimizer == "muadamw") and _is_muon_matrix_param(name, param)
        key = (p_mult, use_muon, not no_decay, is_bb, is_nk, is_cp, is_sh, is_ph, is_oh)
        buckets.setdefault(key, []).append(param)

    groups = []
    for (p_mult, use_muon, apply_wd, is_bb, is_nk, is_cp, is_sh, is_ph, is_oh), plist in buckets.items():
        g: Dict[str, Any] = {
            "params": plist,
            "lr": lr * p_mult,
            "weight_decay": weight_decay if apply_wd else 0.0,
            "is_backbone": is_bb,
            "is_neck": is_nk,
            "is_cls_pred": is_cp,
            "is_seg_head": is_sh,
            "is_pose_head": is_ph,
            "is_obb_head": is_oh,
        }
        if optimizer == "muadamw":
            g["use_muon"] = use_muon
        groups.append(g)

    if extra_adamw_params:
        extra_list = [p for p in extra_adamw_params if p.requires_grad]
        if extra_list:
            is_cuda = is_cuda or any(p.is_cuda for p in extra_list)
            eg: Dict[str, Any] = {
                "params": extra_list,
                "lr": lr,
                "weight_decay": 0.0,
                "is_backbone": False,
                "is_neck": False,
                "is_cls_pred": False,
                "is_seg_head": False,
                "is_pose_head": True,
            }
            if optimizer == "muadamw":
                eg["use_muon"] = False
            groups.append(eg)

    if optimizer == "muadamw":
        return MuAdamW(groups, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=weight_decay, muon_momentum=0.95, ns_steps=5)
    use_fused = bool(fused and is_cuda)
    if optimizer == "sgd":
        return torch.optim.SGD(groups, lr=lr, momentum=momentum, nesterov=nesterov, fused=use_fused)
    if optimizer != "adamw":
        raise ValueError(f"Unknown optimizer: {optimizer!r}")
    try:
        return torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8, fused=use_fused)
    except TypeError:
        return torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)


@torch.no_grad()
def gpu_prepare_batch(
    imgs: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    gt_mask: torch.Tensor,
    device: torch.device,
    imgsz: int,
    augment: bool = False,
    channels_last: bool = False,
    gt_masks: Optional[torch.Tensor] = None,
    hsv_aug: bool = True,
    hflip_aug: bool = True,
    gt_roi_masks: Optional[torch.Tensor] = None,
):
    """Async uint8->GPU transfer + /255.0 + vectorized GPU HSV jitter & synchronized HFlip (boxes + masks + ROI masks)."""
    imgs = imgs.to(device, non_blocking=True)
    if imgs.ndim == 4 and imgs.shape[-1] == 3 and imgs.shape[1] != 3:
        imgs = imgs.permute(0, 3, 1, 2)  # zero-copy channels_last view from HWC
    gt_boxes = gt_boxes.to(device, non_blocking=True)
    gt_labels = gt_labels.to(device, non_blocking=True)
    gt_mask = gt_mask.to(device, non_blocking=True)
    if gt_masks is not None:
        gt_masks = gt_masks.to(device, non_blocking=True)
    if gt_roi_masks is not None:
        gt_roi_masks = gt_roi_masks.to(device, non_blocking=True)

    if imgs.dtype == torch.uint8:
        imgs = imgs.float().mul_(1.0 / 255.0)

    if augment:
        b = imgs.shape[0]
        if hsv_aug:
            # Vectorized brightness, saturation, and subtle per-channel gain jitter on GPU
            v = torch.empty((b, 1, 1, 1), device=device).uniform_(0.65, 1.35)
            s = torch.empty((b, 1, 1, 1), device=device).uniform_(0.50, 1.50)
            c_gain = torch.empty((b, 3, 1, 1), device=device).uniform_(0.94, 1.06)
            gray = imgs.mean(dim=1, keepdim=True)
            imgs = ((gray + (imgs - gray) * s) * v * c_gain).clamp_(0.0, 1.0)

        if hflip_aug:
            # Random horizontal flip per image in batch (branchless, synchronized across img + boxes + masks)
            flip = torch.rand((b,), device=device) < 0.5
            imgs = torch.where(flip.view(b, 1, 1, 1), imgs.flip(-1), imgs)
            if gt_boxes.shape[1] > 0:
                x1_f = float(imgsz) - gt_boxes[..., 2]
                x2_f = float(imgsz) - gt_boxes[..., 0]
                flipped_boxes = torch.stack((x1_f, gt_boxes[..., 1], x2_f, gt_boxes[..., 3]), dim=-1)
                gt_boxes = torch.where(flip.view(b, 1, 1), flipped_boxes, gt_boxes)
            if gt_masks is not None and gt_masks.shape[1] > 0:
                gt_masks = torch.where(flip.view(b, 1, 1, 1), gt_masks.flip(-1), gt_masks)
            if gt_roi_masks is not None and gt_roi_masks.shape[1] > 0:
                gt_roi_masks = torch.where(flip.view(b, 1, 1, 1), gt_roi_masks.flip(-1), gt_roi_masks)

    if channels_last and not imgs.is_contiguous(memory_format=torch.channels_last):
        imgs = imgs.to(memory_format=torch.channels_last)
    if gt_roi_masks is not None:
        return imgs, gt_boxes, gt_labels, gt_mask, gt_masks, gt_roi_masks
    if gt_masks is not None:
        return imgs, gt_boxes, gt_labels, gt_mask, gt_masks
    return imgs, gt_boxes, gt_labels, gt_mask


def set_lr_scale(
    optimizer: torch.optim.Optimizer,
    base_lrs: List[float],
    scale: float,
    is_backbone_group: Optional[Sequence[bool]] = None,
    backbone_scale: float = 1.0,
    is_neck_group: Optional[Sequence[bool]] = None,
    neck_scale: float = 1.0,
    non_cls_scale: float = 1.0,
    non_seg_scale: float = 1.0,
    non_pose_scale: float = 1.0,
    non_obb_scale: float = 1.0,
) -> None:
    for idx, (group, base_lr) in enumerate(zip(optimizer.param_groups, base_lrs)):
        is_bb = (
            bool(is_backbone_group[idx])
            if is_backbone_group is not None
            else bool(group.get("is_backbone", False))
        )
        is_nk = (
            bool(is_neck_group[idx])
            if is_neck_group is not None
            else bool(group.get("is_neck", False))
        )
        is_cp = bool(group.get("is_cls_pred", False))
        is_sh = bool(group.get("is_seg_head", False))
        is_ph = bool(group.get("is_pose_head", False))
        is_oh = bool(group.get("is_obb_head", False))
        mult = backbone_scale if is_bb else (neck_scale if is_nk else 1.0)
        if not is_cp:
            mult *= non_cls_scale
        if not is_sh:
            mult *= non_seg_scale
        if not is_ph:
            mult *= non_pose_scale
        if not is_oh:
            mult *= non_obb_scale
        group["lr"] = base_lr * scale * mult


def select_device(requested: str) -> Tuple[torch.device, Optional[torch.dtype], bool]:
    """Return (device, amp_dtype, use_grad_scaler)."""
    if requested == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(requested)

    if dev.type == "cuda":
        # Require native hardware BF16 (Ampere sm_80+); avoid slow emulated BF16 on Turing (T4 sm_75)
        try:
            native_bf16 = bool(torch.cuda.get_device_capability(dev)[0] >= 8 and torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:
            native_bf16 = bool(torch.cuda.get_device_capability(dev)[0] >= 8 and torch.cuda.is_bf16_supported())
        if native_bf16:
            return dev, torch.bfloat16, False
        return dev, torch.float16, True
    return dev, None, False


@torch.no_grad()
def compute_precise_bn_stats(
    model: nn.Module,
    loader: DataLoader,
    num_samples: int,
    device: torch.device,
    amp_dtype: Optional[torch.dtype] = None,
    channels_last: bool = False,
    excluded_prefixes: Sequence[str] = (),
) -> int:
    """Recompute exact BatchNorm running stats over `num_samples` clean train images (ported from LibreYOLO)."""
    if num_samples <= 0:
        return 0
    bns = [
        module
        for name, module in model.named_modules()
        if isinstance(module, nn.modules.batchnorm._BatchNorm)
        and not any(name.startswith(p) for p in excluded_prefixes)
        and module.running_mean is not None
        and module.running_var is not None
    ]
    if not bns:
        return 0

    module_modes = [(m, m.training) for m in model.modules()]
    model.train()
    for name, m in model.named_modules():
        if (isinstance(m, nn.modules.batchnorm._BatchNorm) and any(name.startswith(p) for p in excluded_prefixes)) or type(m).__name__ == "DropPath":
            m.eval()

    momentums = [bn.momentum for bn in bns]
    counters = [None if bn.num_batches_tracked is None else bn.num_batches_tracked.clone() for bn in bns]
    sums = [torch.zeros_like(bn.running_mean, dtype=torch.float32) for bn in bns]
    sq_sums = [torch.zeros_like(bn.running_var, dtype=torch.float32) for bn in bns]
    counts = [torch.zeros((), dtype=torch.long, device=bn.running_mean.device) for bn in bns]
    handles = []

    def _make_hook(idx: int):
        def _acc(_mod, inputs) -> None:
            if not inputs or not torch.is_tensor(inputs[0]):
                return
            x = inputs[0].detach().float()
            if x.ndim < 2 or x.shape[1] != sums[idx].numel():
                return
            dims = (0, *range(2, x.ndim))
            sums[idx].add_(x.sum(dim=dims))
            sq_sums[idx].add_(x.square().sum(dim=dims))
            counts[idx].add_(x.numel() // x.shape[1])
        return _acc

    for i, bn in enumerate(bns):
        bn.momentum = 0.0
        handles.append(bn.register_forward_pre_hook(_make_hook(i)))

    seen = 0
    try:
        for batch in loader:
            imgs = batch[0]
            remaining = num_samples - seen
            if remaining <= 0:
                break
            if imgs.shape[0] > remaining:
                imgs = imgs[:remaining]
            imgs = imgs.to(device, non_blocking=True)
            if imgs.ndim == 4 and imgs.shape[-1] == 3 and imgs.shape[1] != 3:
                imgs = imgs.permute(0, 3, 1, 2)
            if imgs.dtype == torch.uint8:
                imgs = imgs.float().mul_(1.0 / 255.0)
            if channels_last and not imgs.is_contiguous(memory_format=torch.channels_last):
                imgs = imgs.to(memory_format=torch.channels_last)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                model(imgs)
            seen += int(imgs.shape[0])
            if seen >= num_samples:
                break

        updated = 0
        for i, bn in enumerate(bns):
            c = int(counts[i].item())
            if c <= 0:
                continue
            mean = sums[i] / c
            var = ((sq_sums[i] - sums[i].square() / c) / max(c - 1, 1)).clamp_min_(0.0)
            bn.running_mean.copy_(mean.to(dtype=bn.running_mean.dtype))
            bn.running_var.copy_(var.to(dtype=bn.running_var.dtype))
            updated += 1
    finally:
        for h in handles:
            h.remove()
        for bn, mom, cnt in zip(bns, momentums, counters):
            bn.momentum = mom
            if cnt is not None:
                bn.num_batches_tracked.copy_(cnt)
        for m, was_train in module_modes:
            m.training = was_train

    print(f"[precise-bn] Recomputed running stats for {updated} BN layers from {seen} images", flush=True)
    return updated


_COCO_GT_CACHE: Dict[Tuple[str, bool], Any] = {}


def _get_cached_coco_gt(coco_ann_json: Path, use_faster: bool):
    key = (str(coco_ann_json), use_faster)
    gt = _COCO_GT_CACHE.get(key)
    if gt is None:
        if use_faster:
            from faster_coco_eval import COCO as FasterCOCO  # type: ignore

            gt = FasterCOCO(str(coco_ann_json))
        else:
            from pycocotools.coco import COCO

            gt = COCO(str(coco_ann_json))
        _COCO_GT_CACHE[key] = gt
    return gt


@torch.inference_mode()
def evaluate_model(
    model: LibreYOLO26,
    val_loader: DataLoader,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    coco_ann_json: Optional[Path] = None,
    conf_thresh: float = 0.001,
    iou_thresh: float = 0.65,
    channels_last: bool = False,
    eval_max_masks: int = 300,
    mask_iou_alpha: float = 0.35,
    pose_oks_alpha: float = 0.35,
    obb_iou_alpha: float = 0.0,
    eval_max_det: int = 1000,
) -> Dict[str, float]:
    """Run validation; uses faster-coco-eval C++ backend (fallback pycocotools) on COCO/Objects365."""
    if getattr(model, "task", "det") == "pose" and getattr(model, "num_keypoints", 0) > 0:
        from ly26.tasks.pose import evaluate_pose_model

        return evaluate_pose_model(
            model,
            val_loader,
            device,
            amp_dtype,
            coco_ann_json=coco_ann_json,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
            channels_last=channels_last,
            pose_oks_alpha=pose_oks_alpha,
        )
    if getattr(model, "task", "det") == "obb":
        from ly26.tasks.obb import evaluate_obb_model

        return evaluate_obb_model(
            model,
            val_loader,
            device,
            amp_dtype,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
            max_det=eval_max_det,
            channels_last=channels_last,
            obb_iou_alpha=obb_iou_alpha,
        )
    model.eval()
    is_seg = getattr(model, "task", "det") == "seg" and getattr(model, "num_masks", 0) > 0
    need_pure = coco_ann_json is None
    preds_pure, gts_pure = [], []
    coco_results = []
    coco_seg_results = []
    coco_seg_results_100 = []
    max_masks = max(1, int(eval_max_masks))
    idx_to_cat_id = getattr(getattr(val_loader.dataset, "store", None), "idx_to_cat_id", None)
    mask_util = None
    if is_seg and coco_ann_json is not None:
        try:
            from pycocotools import mask as mask_util  # type: ignore[no-redef]
        except ImportError:
            try:
                from faster_coco_eval.core import mask as mask_util  # type: ignore[no-redef]
            except ImportError as exc:
                raise RuntimeError(
                    "Segmentation COCO evaluation requires either `pycocotools` or `faster-coco-eval` mask encoder."
                ) from exc
    synth_mask_ious: List[float] = []

    for batch in val_loader:
        if len(batch) == 7:
            imgs, gt_boxes, gt_labels, gt_mask, gt_masks_b, _gt_roi_b, metas = batch
        elif len(batch) == 6:
            imgs, gt_boxes, gt_labels, gt_mask, gt_masks_b, metas = batch
        else:
            imgs, gt_boxes, gt_labels, gt_mask, metas = batch
            gt_masks_b = None
        imgs = imgs.to(device, non_blocking=True)
        if imgs.ndim == 4 and imgs.shape[-1] == 3 and imgs.shape[1] != 3:
            imgs = imgs.permute(0, 3, 1, 2)
        imgsz = int(imgs.shape[-1])
        if imgs.dtype == torch.uint8:
            imgs = imgs.float().mul_(1.0 / 255.0)
        if channels_last and not imgs.is_contiguous(memory_format=torch.channels_last):
            imgs = imgs.to(memory_format=torch.channels_last)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(imgs)
        if is_seg:
            if len(out) == 5:
                boxes_xyxy, scores, mc_all, protos, miou_all = out
            else:
                boxes_xyxy, scores, mc_all, protos = out
                miou_all = None
            dets = postprocess_seg(
                boxes_xyxy.float(), scores.float(), mc_all.float(),
                conf_thresh=conf_thresh, iou_thresh=iou_thresh,
                mask_iou=(miou_all.float() if miou_all is not None else None),
            )
        else:
            boxes_xyxy, scores = out
            protos = None
            dets = postprocess(boxes_xyxy.float(), scores.float(), conf_thresh=conf_thresh, iou_thresh=iou_thresh)

        for i, det in enumerate(dets):
            if is_seg:
                if len(det) == 5:
                    b, s, c, m_c, mi_c = det
                else:
                    b, s, c, m_c = det
                    mi_c = None
            else:
                b, s, c = det
                m_c = None
                mi_c = None
            b_np = b.cpu().numpy()
            s_np = s.cpu().numpy()
            c_np = c.cpu().numpy()
            mi_np = mi_c.cpu().numpy() if mi_c is not None else None

            if need_pure:
                preds_pure.append((b_np, s_np, c_np))
                m = gt_mask[i, :, 0].bool()
                gts_pure.append((gt_boxes[i, m].numpy(), gt_labels[i, m, 0].numpy()))
                if is_seg and gt_masks_b is not None and protos is not None and m_c is not None and len(b_np) > 0 and m.any():
                    top_k = min(len(b_np), 20)
                    gm_np = gt_masks_b[i, m].numpy()
                    pm = (torch.einsum("km,mhw->khw", m_c[:top_k].float(), protos[i].float()) > 0.0).cpu().numpy()
                    gb_np = gt_boxes[i, m].numpy()
                    for gi in range(len(gb_np)):
                        ix1 = np.maximum(b_np[:top_k, 0], gb_np[gi, 0])
                        iy1 = np.maximum(b_np[:top_k, 1], gb_np[gi, 1])
                        ix2 = np.minimum(b_np[:top_k, 2], gb_np[gi, 2])
                        iy2 = np.minimum(b_np[:top_k, 3], gb_np[gi, 3])
                        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
                        ab = np.maximum(0.0, b_np[:top_k, 2] - b_np[:top_k, 0]) * np.maximum(0.0, b_np[:top_k, 3] - b_np[:top_k, 1])
                        ag = max(1e-6, float((gb_np[gi, 2] - gb_np[gi, 0]) * (gb_np[gi, 3] - gb_np[gi, 1])))
                        bi = int(np.argmax(inter / (ab + ag - inter + 1e-6)))
                        p_m = pm[bi].astype(bool)
                        g_m = gm_np[gi].astype(bool)
                        union = np.logical_or(p_m, g_m).sum()
                        synth_mask_ious.append(float(np.logical_and(p_m, g_m).sum() / max(int(union), 1)))
                continue

            if len(b_np) > 0:
                meta = metas[i]
                scale, px, py = float(meta["scale"]), float(meta["pad_x"]), float(meta["pad_y"])
                orig = b_np.copy()
                orig[:, [0, 2]] = (orig[:, [0, 2]] - px) / scale
                orig[:, [1, 3]] = (orig[:, [1, 3]] - py) / scale
                if "orig_w" in meta and "orig_h" in meta:
                    orig[:, [0, 2]] = np.clip(orig[:, [0, 2]], 0.0, float(meta["orig_w"]))
                    orig[:, [1, 3]] = np.clip(orig[:, [1, 3]], 0.0, float(meta["orig_h"]))
                ws = orig[:, 2] - orig[:, 0]
                hs = orig[:, 3] - orig[:, 1]
                valid_mask = (ws > 0.0) & (hs > 0.0)
                if not np.any(valid_mask):
                    continue
                img_id_i = int(meta["img_id"])
                x1s = np.round(orig[valid_mask, 0], 2).tolist()
                y1s = np.round(orig[valid_mask, 1], 2).tolist()
                w_l = np.round(ws[valid_mask], 2).tolist()
                h_l = np.round(hs[valid_mask], 2).tolist()
                sc_l = np.round(s_np[valid_mask], 5).tolist()
                cl_l = c_np[valid_mask].tolist()
                if idx_to_cat_id is not None:
                    coco_results.extend(
                        {
                            "image_id": img_id_i,
                            "category_id": idx_to_cat_id[ci],
                            "bbox": [x1, y1, w, h],
                            "score": sc,
                        }
                        for x1, y1, w, h, sc, ci in zip(x1s, y1s, w_l, h_l, sc_l, cl_l)
                    )
                else:
                    coco_results.extend(
                        {
                            "image_id": img_id_i,
                            "category_id": COCO80_CAT_IDS[ci],
                            "bbox": [x1, y1, w, h],
                            "score": sc,
                        }
                        for x1, y1, w, h, sc, ci in zip(x1s, y1s, w_l, h_l, sc_l, cl_l)
                    )
                if is_seg and protos is not None and m_c is not None:
                    valid_idx = np.nonzero(valid_mask)[0]
                    if mi_np is not None and mask_iou_alpha > 0.0:
                        a_mi = float(mask_iou_alpha)
                        seg_scores = np.power(np.clip(s_np, 1e-7, 1.0), 1.0 - a_mi) * np.power(np.clip(mi_np, 1e-7, 1.0), a_mi)
                        order_seg = np.argsort(-seg_scores[valid_idx])
                        seg_idx = valid_idx[order_seg[:max_masks]].tolist()
                    else:
                        seg_scores = s_np
                        seg_idx = valid_idx[:max_masks].tolist()
                    orig_h = int(round(float(meta["orig_h"])))
                    orig_w = int(round(float(meta["orig_w"])))
                    orig_t = torch.from_numpy(orig[seg_idx]).to(device=device, dtype=torch.float32)
                    rles = decode_instance_masks_to_rles(
                        mc=m_c[seg_idx],
                        proto=protos[i],
                        orig_boxes=orig_t,
                        orig_h=orig_h,
                        orig_w=orig_w,
                        imgsz=imgsz,
                        scale=scale,
                        pad_x=px,
                        pad_y=py,
                    )
                    for rank_j, (di, rle) in enumerate(zip(seg_idx, rles)):
                        c_id = int(idx_to_cat_id[int(c_np[di])]) if idx_to_cat_id is not None else int(COCO80_CAT_IDS[int(c_np[di])])
                        rec = {
                            "image_id": img_id_i,
                            "category_id": c_id,
                            "segmentation": rle,
                            "score": float(seg_scores[di]),
                        }
                        coco_seg_results.append(rec)
                        if max_masks > 100 and rank_j < 100:
                            coco_seg_results_100.append(dict(rec))

    if coco_ann_json is not None:
        if not coco_results:
            empty = {"mAP50_95": 0.0, "mAP50": 0.0, "mAP75": 0.0, "APs": 0.0, "APm": 0.0, "APl": 0.0}
            if is_seg:
                empty.update({"box_mAP50_95": 0.0, "box_mAP50": 0.0, "box_mAP75": 0.0})
            return empty

        use_faster = False
        COCOevalCls = None
        if os.environ.get("LY26_DISABLE_FASTER_COCO_EVAL", "0") != "1":
            try:
                from faster_coco_eval import COCOeval_faster  # type: ignore

                use_faster = True
                COCOevalCls = COCOeval_faster
            except ImportError:
                use_faster = False

        if not use_faster:
            try:
                from pycocotools.cocoeval import COCOeval

                COCOevalCls = COCOeval
            except ImportError:
                COCOevalCls = None

        if COCOevalCls is not None:
            coco_gt = _get_cached_coco_gt(coco_ann_json, use_faster=use_faster)
            coco_dt = coco_gt.loadRes(coco_results)
            ce_box = COCOevalCls(coco_gt, coco_dt, "bbox")
            ce_box.evaluate()
            ce_box.accumulate()
            ce_box.summarize()
            box_res = {
                "mAP50_95": float(ce_box.stats[0]),
                "mAP50": float(ce_box.stats[1]),
                "mAP75": float(ce_box.stats[2]),
                "APs": float(ce_box.stats[3]),
                "APm": float(ce_box.stats[4]),
                "APl": float(ce_box.stats[5]),
            }
            if is_seg:
                if not coco_seg_results:
                    return {
                        "mAP50_95": 0.0, "mAP50": 0.0, "mAP75": 0.0,
                        "APs": 0.0, "APm": 0.0, "APl": 0.0,
                        "box_mAP50_95": box_res["mAP50_95"],
                        "box_mAP50": box_res["mAP50"],
                        "box_mAP75": box_res["mAP75"],
                    }
                coco_dt_seg = coco_gt.loadRes(coco_seg_results)
                ce_seg = COCOevalCls(coco_gt, coco_dt_seg, "segm")
                ce_seg.evaluate()
                ce_seg.accumulate()
                ce_seg.summarize()
                seg_out = {
                    "mAP50_95": float(ce_seg.stats[0]),
                    "mAP50": float(ce_seg.stats[1]),
                    "mAP75": float(ce_seg.stats[2]),
                    "APs": float(ce_seg.stats[3]),
                    "APm": float(ce_seg.stats[4]),
                    "APl": float(ce_seg.stats[5]),
                    "box_mAP50_95": box_res["mAP50_95"],
                    "box_mAP50": box_res["mAP50"],
                    "box_mAP75": box_res["mAP75"],
                }
                if max_masks > 100 and coco_seg_results_100:
                    coco_dt_seg100 = coco_gt.loadRes(coco_seg_results_100)
                    ce_seg100 = COCOevalCls(coco_gt, coco_dt_seg100, "segm")
                    ce_seg100.evaluate()
                    ce_seg100.accumulate()
                    ce_seg100.summarize()
                    seg_out["mAP50_95_top100"] = float(ce_seg100.stats[0])
                return seg_out
            return box_res
        print("[eval] faster-coco-eval/pycocotools not installed; falling back to pure-PyTorch mAP", flush=True)

    res = compute_map_pure(preds_pure, gts_pure)
    if is_seg:
        res["mask_iou"] = float(np.mean(synth_mask_ious)) if synth_mask_ious else 0.0
    return res


def migrate_legacy_p2_state_dict(
    state_dict: Dict[str, torch.Tensor],
    model: nn.Module,
) -> Dict[str, torch.Tensor]:
    """
    Convert older PixelUnshuffle(2) + 1x1 Conv p2_proj weights
    (shape [C_out, C_in*4, 1, 1]) to plain 2x2 stride-2 Conv (shape [C_out, C_in, 2, 2]).
    """
    target_sd = model.state_dict()
    key = "neck.p2_proj.conv.weight"
    if key in state_dict and key in target_sd:
        w = state_dict[key]
        tgt = target_sd[key]
        if (
            w.ndim == 4
            and tgt.ndim == 4
            and tuple(w.shape) == (tgt.shape[0], tgt.shape[1] * 4, 1, 1)
            and tuple(tgt.shape[-2:]) == (2, 2)
        ):
            state_dict = dict(state_dict)
            state_dict[key] = w.view(tgt.shape).contiguous()
            print(f"[migrate] Converted older {key}: {tuple(w.shape)} -> {tuple(tgt.shape)} (lossless)", flush=True)
    return state_dict


def migrate_legacy_p2_optimizer(
    opt_state: Dict[str, Any],
    optimizer: torch.optim.Optimizer,
) -> Dict[str, Any]:
    """Reshape AdamW moment buffers matching a migrated older p2_proj weight."""
    saved_groups = opt_state.get("param_groups", [])
    cur_groups = optimizer.param_groups
    state = opt_state.get("state", {})
    if len(saved_groups) != len(cur_groups):
        return opt_state
    for sg, cg in zip(saved_groups, cur_groups):
        saved_ids = sg.get("params", [])
        cur_params = cg.get("params", [])
        if len(saved_ids) != len(cur_params):
            continue
        for pid, p in zip(saved_ids, cur_params):
            if p.ndim == 4 and tuple(p.shape[-2:]) == (2, 2) and pid in state:
                pstate = state[pid]
                for buf_key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    buf = pstate.get(buf_key)
                    if (
                        isinstance(buf, torch.Tensor)
                        and buf.ndim == 4
                        and tuple(buf.shape) == (p.shape[0], p.shape[1] * 4, 1, 1)
                    ):
                        pstate[buf_key] = buf.contiguous().view(p.shape)
    return opt_state


def align_optimizer_state_layout(optimizer: torch.optim.Optimizer) -> None:
    """Match optimizer moment and momentum buffers to the loaded parameter layout."""
    for group in optimizer.param_groups:
        for p in group["params"]:
            pstate = optimizer.state.get(p)
            if not pstate:
                continue
            for buf_key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq", "momentum_buffer"):
                buf = pstate.get(buf_key)
                if isinstance(buf, torch.Tensor) and buf.shape == p.shape:
                    pstate[buf_key] = torch.empty_like(p).copy_(buf)


class AsyncHFSyncer:
    """Uploads checkpoints to Hugging Face in the background.

    It links each file first, so a later save cannot change it, and keeps only the newest waiting version.
    """

    def __init__(self, repo_id: str, run_name: str, stage_dir: Path) -> None:
        import queue
        import shutil
        import threading

        self.repo_id = repo_id
        self.run_name = run_name
        self.stage_dir = stage_dir
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        self._shutil = shutil
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = False
        self._seq = 0
        self._pending: dict[str, Path] = {}
        self._failed = 0
        self._uploaded = 0
        self._thread = threading.Thread(target=self._run, name="hf-async-sync", daemon=True)
        self._thread.start()

    def enqueue(self, files: Sequence[Path]) -> None:
        staged: list[tuple[str, Path]] = []
        for src in files:
            if not src.exists():
                continue
            self._seq += 1
            dst = self.stage_dir / f"{self._seq:06d}_{src.name}"
            try:
                os.link(src, dst)
            except OSError:
                self._shutil.copy2(src, dst)
            staged.append((src.name, dst))
        if not staged:
            return
        with self._lock:
            for remote_name, staged_path in staged:
                old = self._pending.get(remote_name)
                if old is not None and old.exists():
                    try:
                        old.unlink()
                    except OSError:
                        pass
                self._pending[remote_name] = staged_path
            self._event.set()

    def _run(self) -> None:
        from huggingface_hub import HfApi
        api = HfApi()
        repo_ready = False
        while True:
            self._event.wait(timeout=1.0)
            with self._lock:
                batch = list(self._pending.items())
                self._pending.clear()
                self._event.clear()
                done = self._stop and not batch
            if done:
                return
            if not batch:
                continue
            try:
                if not repo_ready:
                    api.create_repo(repo_id=self.repo_id, repo_type="model", private=True, exist_ok=True)
                    repo_ready = True
                names = []
                for remote_name, staged_path in batch:
                    if not staged_path.exists():
                        continue
                    try:
                        api.upload_file(
                            path_or_fileobj=str(staged_path),
                            path_in_repo=f"{self.run_name}/{remote_name}",
                            repo_id=self.repo_id,
                            repo_type="model",
                        )
                        names.append(remote_name)
                        self._uploaded += 1
                    except Exception as exc:
                        self._failed += 1
                        print(f"[hf-async] Warning: upload failed for {remote_name} ({exc})", flush=True)
                    finally:
                        try:
                            staged_path.unlink()
                        except OSError:
                            pass
                if names:
                    print(f"[hf-async] Synced {names} -> {self.repo_id}/{self.run_name}", flush=True)
            except Exception as exc:
                self._failed += 1
                print(f"[hf-async] Warning: Hub init failed ({exc})", flush=True)
                for _, staged_path in batch:
                    try:
                        staged_path.unlink()
                    except OSError:
                        pass

    def flush(self, timeout: float = 900.0) -> None:
        with self._lock:
            self._stop = True
            self._event.set()
        self._thread.join(timeout=timeout)


# =============================================================================
# 11. CLI Modes: --info, --export-onnx, --benchmark, Train
# =============================================================================

def run_info(
    head_type: str,
    num_classes: int,
    backbone_override: str = "",
    p2_fusion: bool = False,
    target_size: str = "",
) -> None:
    print(
        f"\nLibreYOLO26 Parameter Breakdown (head_type={head_type!r}, "
        f"p2_fusion={p2_fusion}, num_classes={num_classes}):"
    )
    print(f"{'Size':<6} {'Backbone (HGNetv2)':<32} {'Total':>8} {'Backbone':>14} {'Neck':>14} {'Head':>14}")
    print("-" * 93)
    for size in ("n", "s", "m", "l", "xl", "2xl"):
        bb = backbone_override if (backbone_override and (not target_size or size == resolve_size(target_size))) else ""
        m = LibreYOLO26(
            size=size,
            num_classes=num_classes,
            pretrained=False,
            head_type=head_type,
            backbone_override=bb,
            p2_fusion=p2_fusion,
        )
        s = m.param_summary()
        tot = s["total"]
        print(
            f"{size:<6} {m.backbone_name:<32} "
            f"{tot/1e6:>7.2f}M "
            f"{s['backbone']/1e6:>6.2f}M ({100*s['backbone']/tot:4.1f}%) "
            f"{s['neck']/1e6:>6.2f}M ({100*s['neck']/tot:4.1f}%) "
            f"{s['head']/1e6:>6.2f}M ({100*s['head']/tot:4.1f}%)"
        )
    print()


def parse_hf_uri(uri: str) -> Tuple[str, str]:
    """Parse `hf://<owner>/<repo>/<filename>` into `(repo_id, filename)`."""
    if not uri.startswith("hf://"):
        raise ValueError(f"Not an hf:// URI: {uri!r}")
    rest = uri[len("hf://"):].strip("/")
    parts = rest.split("/", 2)
    if len(parts) < 3 or not parts[0] or not parts[1] or not parts[2]:
        raise ValueError(f"Expected hf://<owner>/<repo>/<file_path>, got {uri!r}")
    return f"{parts[0]}/{parts[1]}", parts[2]


def resolve_checkpoint_path(
    ckpt_path: str | Path,
    is_main: bool = True,
    is_ddp: bool = False,
) -> Path:
    """Resolve a local checkpoint path or download an `hf://<owner>/<repo>/<file>` URI."""
    s = str(ckpt_path)
    if not s.startswith("hf://"):
        return Path(s)
    repo_id, filename = parse_hf_uri(s)
    from huggingface_hub import hf_hub_download

    if is_ddp:
        import torch.distributed as dist

        if is_main:
            local = hf_hub_download(repo_id=repo_id, filename=filename)
        dist.barrier()
        if not is_main:
            local = hf_hub_download(repo_id=repo_id, filename=filename)
    else:
        local = hf_hub_download(repo_id=repo_id, filename=filename)
    return Path(local)


def load_model_from_checkpoint(
    ckpt_path: str | Path,
    device: torch.device | str = "cpu",
    use_ema: bool = True,
) -> Tuple[LibreYOLO26, Dict[str, Any]]:
    """Load a LibreYOLO26 checkpoint."""
    resolved = resolve_checkpoint_path(ckpt_path)
    ckpt = torch.load(resolved, map_location="cpu", weights_only=True)
    meta = ckpt if isinstance(ckpt, dict) else {}
    model = LibreYOLO26(
        size=str(meta.get("size", "m")),
        num_classes=int(meta.get("num_classes", 80)),
        pretrained=False,
        head_type=str(meta.get("head_type", "dw")),
        head_act=str(meta.get("head_act", "silu")),
        dense_p45_cls=bool(meta.get("dense_p45_cls", False)),
        head_cls_widths=meta.get("head_cls_widths"),
        head_box_widths=meta.get("head_box_widths"),
        fast_stem=bool(meta.get("fast_stem", False)),
        fast_stem_act=str(meta.get("fast_stem_act", "relu")),
        fast_stem_mid_ch=int(meta.get("fast_stem_mid_ch", 32)),
        fast_stem_refine=bool(meta.get("fast_stem_refine", False)),
        backbone_trim_s2=int(meta.get("backbone_trim_s2", 0)),
        backbone_override=str(meta.get("backbone", "")),
        p2_fusion=bool(meta.get("p2_fusion", False)),
        neck_type=str(meta.get("neck_type", "csp")),
        neck_act=str(meta.get("neck_act", "silu")),
        neck_depth=meta.get("neck_depth"),
        neck_channels=meta.get("neck_channels"),
        p5_context=str(meta.get("p5_context", "none")),
        neck_down=str(meta.get("neck_down", "conv")),
        dense_p45=bool(meta.get("dense_p45", False)),
        pan5_hidden=int(meta.get("pan5_hidden", 0)),
        sppf_shortcut=bool(meta.get("sppf_shortcut", False)),
        pan_p5_context=str(meta.get("pan_p5_context", "none")),
        p4_context=str(meta.get("p4_context", "none")),
        pan_p4_context=str(meta.get("pan_p4_context", "none")),
        p4_attn_depth=int(meta.get("p4_attn_depth", 2)),
        p5_attn_depth=int(meta.get("p5_attn_depth", 1)),
        neck_hypergraph=bool(meta.get("neck_hypergraph", False)),
        signed_ltrb=bool(meta.get("signed_ltrb", False)),
        strip_lab=bool(meta.get("strip_lab", False)),
        lab_anneal_epochs=int(meta.get("lab_anneal_epochs", 0)),
        normalize_input=bool(meta.get("normalize_input", True)),
        task=str(meta.get("task", "det")),
        num_masks=int(meta.get("num_masks", 32)),
        proto_fusion=str(meta.get("proto_fusion", "v3_edge")),
        proto_ch=int(meta.get("proto_ch", 0)),
        proto_block=str(meta.get("proto_block", "hybrid")),
        mask_ch=int(meta.get("mask_ch", 0)),
        mask_tower_type=str(meta.get("mask_tower_type", "dense")),
        box_to_mask=bool(meta.get("box_to_mask", False)),
        sem_aux=bool(meta.get("sem_aux", False)),
        mask_iou=bool(meta.get("mask_iou", False)),
        num_keypoints=int(meta.get("num_keypoints", 17)),
        kpt_ch=int(meta.get("kpt_ch", 0)),
        kpt_blocks=int(meta.get("kpt_blocks", 2)),
        kpt_tower_type=str(meta.get("kpt_tower_type", "stride_aware")),
        box_to_kpt=bool(meta.get("box_to_kpt", False)),
        pose_oks_iou=bool(meta.get("pose_oks_iou", False)),
        pose_p45_only=bool(meta.get("pose_p45_only", False)),
        pose_dcc=bool(meta.get("pose_dcc", False)),
        pose_dcc_in_ch=int(meta.get("pose_dcc_in_ch", 0)),
        pose_dcc_feat_ch=int(meta.get("pose_dcc_feat_ch", 128)),
        pose_dcc_bins=meta.get("pose_dcc_bins", "192,256"),
        pose_hm_aux=any(
            k.startswith("head.kpt_hm_aux.")
            for k in ((meta.get("ema_model") if use_ema else None) or meta.get("model") or ckpt)
        ),
        pose_uncert_loss="none",
        obb_angle_ch=int(meta.get("obb_angle_ch", 48)),
        obb_angle_tower_type=str(meta.get("obb_angle_tower_type", "stride_aware")),
        box_to_angle=bool(meta.get("box_to_angle", False)),
        obb_iou=bool(meta.get("obb_iou", False)),
        csp_shortcut=bool(meta.get("csp_shortcut", False)),
        neck_up4_mode=str(meta.get("neck_up4_mode", "nearest")),
        neck_stage_depths=meta.get("neck_stage_depths"),
        head_p3_dw_k=int(meta.get("head_p3_dw_k", 3)),
        p2_bridge=str(meta.get("p2_bridge", "none")),
    ).eval()
    state = (meta.get("ema_model") if use_ema else None) or meta.get("model") or ckpt
    state = migrate_legacy_p2_state_dict(state, model)
    if getattr(model.head, "kpt_proxy_preds", None) is not None and not any(
        k.startswith("head.kpt_proxy_preds.") for k in state
    ):
        model.head.kpt_proxy_preds = None
    if getattr(model.head, "dcc", None) is not None:
        if getattr(model.head.dcc, "sigma_fc", None) is not None and not any(
            k.startswith("head.dcc.sigma_fc.") for k in state
        ):
            model.head.dcc.sigma_fc = None
        if getattr(model.head.dcc, "pose_to_kpts_bn", None) is not None and not any(
            k.startswith("head.dcc.pose_to_kpts_bn.") for k in state
        ):
            model.head.dcc.pose_to_kpts_bn = None
    model.load_state_dict(state, strict=True)
    return model.to(device), meta


def run_export_onnx(args: argparse.Namespace) -> None:
    out_path = Path(args.export_onnx)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.weights:
        model, meta = load_model_from_checkpoint(args.weights, device="cpu", use_ema=True)
        print(
            f"[export] Loaded weights from {args.weights} "
            f"(size={model.size}, bb={model.backbone_name}, fast_stem={model.fast_stem}/{model.fast_stem_act}/m{model.fast_stem_mid_ch}/r{int(model.fast_stem_refine)}, neck={model.neck_type}/{model.neck_act} "
            f"d={model.neck_depth} sd={model.neck_stage_depths} ch={model.neck_channels} sc={model.csp_shortcut} up4={model.neck_up4_mode}, "
            f"p2={model.p2_fusion} p2_bridge={model.p2_bridge}, "
            f"head={model.head_type}/{model.head_act} dense_p45_cls={model.dense_p45_cls} dwk={model.head_p3_dw_k}, "
            f"signed_ltrb={model.signed_ltrb})",
            flush=True,
        )
    else:
        model = LibreYOLO26(
            size=args.size,
            num_classes=(1 if getattr(args, "task", "det") == "pose" else args.num_classes),
            pretrained=not args.no_pretrained,
            head_type=args.head_type,
            head_act=getattr(args, "head_act", "silu"),
            dense_p45_cls=bool(getattr(args, "dense_p45_cls", False)),
            head_cls_widths=getattr(args, "head_cls_widths", "") or None,
            head_box_widths=getattr(args, "head_box_widths", "") or None,
            head_p3_dw_k=int(getattr(args, "head_p3_dw_k", 3)),
            p2_bridge=str(getattr(args, "p2_bridge", "none")),
            fast_stem=bool(getattr(args, "fast_stem", False)),
            fast_stem_act=str(getattr(args, "fast_stem_act", "relu")),
            fast_stem_mid_ch=int(getattr(args, "fast_stem_mid_ch", 32)),
            fast_stem_refine=bool(getattr(args, "fast_stem_refine", False)),
            backbone_trim_s2=int(getattr(args, "backbone_trim_s2", 0)),
            backbone_override=args.backbone,
            p2_fusion=args.p2_fusion,
            neck_type=args.neck_type,
            neck_act=args.neck_act,
            neck_depth=args.neck_depth or None,
            neck_stage_depths=getattr(args, "neck_stage_depths", "") or None,
            neck_channels=args.neck_channels or None,
            csp_shortcut=bool(getattr(args, "csp_shortcut", False)),
            neck_up4_mode=str(getattr(args, "neck_up4_mode", "nearest")),
            neck_drop_path=float(getattr(args, "neck_drop_path", 0.0)),
            p5_context=args.p5_context,
            neck_down=getattr(args, "neck_down", "conv"),
            dense_p45=args.dense_p45, pan5_hidden=args.pan5_hidden,
            sppf_shortcut=bool(getattr(args, "sppf_shortcut", False)),
            pan_p5_context=getattr(args, "pan_p5_context", "none"),
            p4_context=getattr(args, "p4_context", "none"),
            pan_p4_context=getattr(args, "pan_p4_context", "none"),
            p4_attn_depth=int(getattr(args, "p4_attn_depth", 2)),
            p5_attn_depth=int(getattr(args, "p5_attn_depth", 1)),
            neck_hypergraph=bool(getattr(args, "neck_hypergraph", False)),
            signed_ltrb=bool(getattr(args, "signed_ltrb", False)),
            strip_lab=getattr(args, "strip_lab", False),
            normalize_input=not getattr(args, "no_input_norm", False),
            task=getattr(args, "task", "det"),
            num_masks=getattr(args, "num_masks", 32),
            proto_fusion=str(getattr(args, "proto_fusion", "v3_edge")),
            proto_ch=int(getattr(args, "proto_ch", 0)),
            proto_block=str(getattr(args, "proto_block", "hybrid")),
            mask_ch=int(getattr(args, "mask_ch", 0)),
            mask_tower_type=str(getattr(args, "mask_tower_type", "dense")),
            box_to_mask=bool(getattr(args, "box_to_mask", False)),
            sem_aux=False,
            mask_iou=bool(getattr(args, "mask_iou", False)),
            num_keypoints=int(getattr(args, "num_keypoints", 17)),
            kpt_ch=int(getattr(args, "kpt_ch", 0)),
            kpt_blocks=int(getattr(args, "kpt_blocks", 2)),
            kpt_tower_type=str(getattr(args, "kpt_tower_type", "stride_aware")),
            box_to_kpt=bool(getattr(args, "box_to_kpt", False)),
            pose_oks_iou=bool(getattr(args, "pose_oks_iou", False)),
            pose_p45_only=bool(getattr(args, "pose_p45_only", False)),
            pose_dcc=bool(getattr(args, "pose_dcc", False)),
            pose_dcc_in_ch=int(getattr(args, "pose_dcc_in_ch", 0)),
            pose_dcc_feat_ch=int(getattr(args, "pose_dcc_feat_ch", 128)),
            pose_dcc_bins=str(getattr(args, "pose_dcc_bins", "192,256")),
            pose_hm_aux=False,
            pose_uncert_loss="none",
            obb_angle_ch=int(getattr(args, "obb_angle_ch", 48)),
            obb_angle_tower_type=str(getattr(args, "obb_angle_tower_type", "stride_aware")),
            box_to_angle=bool(getattr(args, "box_to_angle", False)),
            obb_iou=bool(getattr(args, "obb_iou", False)),
        ).eval()

    x = torch.rand(1, 3, args.imgsz, args.imgsz)
    with torch.no_grad():
        ref_outs = model(x)

    include_norm = not getattr(args, "export_no_norm", False)
    export_mod = CleanExportWrapper(model, imgsz=args.imgsz, include_norm=include_norm).eval()
    with torch.no_grad():
        x_eval = x if (include_norm or not model.backbone.normalize_input) else (x - model.backbone.img_mean) / model.backbone.img_std
        fused_outs = export_mod(x_eval)
    fuse_diff = max((r - f).abs().max().item() for r, f in zip(ref_outs, fused_outs))
    print(f"[export] Clean static-anchor + Rep/Conv+BN fusion max abs diff: {fuse_diff:.2e}", flush=True)

    if model.num_masks > 0:
        out_names = (
            ["boxes", "scores", "mask_coeffs", "protos", "mask_iou"]
            if getattr(model, "mask_iou", False)
            else ["boxes", "scores", "mask_coeffs", "protos"]
        )
    elif model.num_keypoints > 0:
        if getattr(model, "pose_dcc", False):
            out_names = (
                ["boxes", "scores", "pose_vecs", "kpt_vis", "pose_oks"]
                if getattr(model, "pose_oks_iou", False)
                else ["boxes", "scores", "pose_vecs", "kpt_vis"]
            )
        else:
            out_names = (
                ["boxes", "scores", "keypoints", "pose_oks"]
                if getattr(model, "pose_oks_iou", False)
                else ["boxes", "scores", "keypoints"]
            )
    elif getattr(model, "task", "det") == "obb":
        out_names = (
            ["obbs", "scores", "obb_iou"]
            if getattr(model, "obb_iou", False)
            else ["obbs", "scores"]
        )
    else:
        out_names = ["boxes", "scores"]
    export_kwargs = dict(
        input_names=["images"],
        output_names=out_names,
        opset_version=17,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(export_mod, (x_eval,), str(out_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(export_mod, (x_eval,), str(out_path), **export_kwargs)

    # Do not run onnxslim on these graphs. In our tests it changed
    # the P2 branch and cost 12 AP on COCO. TensorRT
    # does the same optimizations itself.

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[export] Saved ONNX -> {out_path} ({size_mb:.1f} MB)", flush=True)

    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        ort_outs = sess.run(None, {"images": x_eval.numpy()})
        ort_diff = max(float(np.max(np.abs(o - f.numpy()))) for o, f in zip(ort_outs, fused_outs))
        print(f"[export] ONNX Runtime CPU parity max abs diff: {ort_diff:.2e}", flush=True)
    except ImportError:
        print("[export] onnxruntime not installed; skipping ORT parity check", flush=True)


def run_benchmark(args: argparse.Namespace) -> None:
    device, amp_dtype, _ = select_device(args.device)
    model = LibreYOLO26(
        size=args.size,
        num_classes=(1 if getattr(args, "task", "det") == "pose" else args.num_classes),
        pretrained=False,
        head_type=args.head_type,
        head_act=getattr(args, "head_act", "silu"),
        dense_p45_cls=bool(getattr(args, "dense_p45_cls", False)),
        head_cls_widths=getattr(args, "head_cls_widths", "") or None,
        head_box_widths=getattr(args, "head_box_widths", "") or None,
        head_p3_dw_k=int(getattr(args, "head_p3_dw_k", 3)),
        p2_bridge=str(getattr(args, "p2_bridge", "none")),
        fast_stem=bool(getattr(args, "fast_stem", False)),
        fast_stem_act=str(getattr(args, "fast_stem_act", "relu")),
        fast_stem_mid_ch=int(getattr(args, "fast_stem_mid_ch", 32)),
        fast_stem_refine=bool(getattr(args, "fast_stem_refine", False)),
        backbone_trim_s2=int(getattr(args, "backbone_trim_s2", 0)),
        backbone_override=args.backbone,
        p2_fusion=args.p2_fusion,
        neck_type=args.neck_type,
        neck_act=args.neck_act,
        neck_depth=args.neck_depth or None,
        neck_stage_depths=getattr(args, "neck_stage_depths", "") or None,
        neck_channels=args.neck_channels or None,
        csp_shortcut=bool(getattr(args, "csp_shortcut", False)),
        neck_up4_mode=str(getattr(args, "neck_up4_mode", "nearest")),
        p5_context=args.p5_context,
        neck_down=getattr(args, "neck_down", "conv"),
        dense_p45=args.dense_p45,
        pan5_hidden=args.pan5_hidden,
        sppf_shortcut=bool(getattr(args, "sppf_shortcut", False)),
        pan_p5_context=getattr(args, "pan_p5_context", "none"),
        p4_context=getattr(args, "p4_context", "none"),
        pan_p4_context=getattr(args, "pan_p4_context", "none"),
        p4_attn_depth=int(getattr(args, "p4_attn_depth", 2)),
        p5_attn_depth=int(getattr(args, "p5_attn_depth", 1)),
        neck_hypergraph=bool(getattr(args, "neck_hypergraph", False)),
        signed_ltrb=bool(getattr(args, "signed_ltrb", False)),
        strip_lab=getattr(args, "strip_lab", False),
        normalize_input=not getattr(args, "no_input_norm", False),
        task=getattr(args, "task", "det"),
        num_masks=getattr(args, "num_masks", 32),
        proto_fusion=str(getattr(args, "proto_fusion", "v3_edge")),
        proto_ch=int(getattr(args, "proto_ch", 0)),
        proto_block=str(getattr(args, "proto_block", "hybrid")),
        mask_ch=int(getattr(args, "mask_ch", 0)),
        mask_tower_type=str(getattr(args, "mask_tower_type", "dense")),
        box_to_mask=bool(getattr(args, "box_to_mask", False)),
        sem_aux=False,
        num_keypoints=int(getattr(args, "num_keypoints", 17)),
        kpt_ch=int(getattr(args, "kpt_ch", 0)),
        kpt_blocks=int(getattr(args, "kpt_blocks", 2)),
        kpt_tower_type=str(getattr(args, "kpt_tower_type", "stride_aware")),
        box_to_kpt=bool(getattr(args, "box_to_kpt", False)),
        pose_oks_iou=bool(getattr(args, "pose_oks_iou", False)),
        pose_p45_only=bool(getattr(args, "pose_p45_only", False)),
        pose_dcc=bool(getattr(args, "pose_dcc", False)),
        pose_dcc_in_ch=int(getattr(args, "pose_dcc_in_ch", 0)),
        pose_dcc_feat_ch=int(getattr(args, "pose_dcc_feat_ch", 128)),
        pose_dcc_bins=str(getattr(args, "pose_dcc_bins", "192,256")),
        pose_hm_aux=False,
        pose_uncert_loss="none",
        obb_angle_ch=int(getattr(args, "obb_angle_ch", 48)),
        obb_angle_tower_type=str(getattr(args, "obb_angle_tower_type", "stride_aware")),
        box_to_angle=bool(getattr(args, "box_to_angle", False)),
        obb_iou=bool(getattr(args, "obb_iou", False)),
    ).eval().fuse().to(device)
    x = torch.randn(args.batch, 3, args.imgsz, args.imgsz, device=device)

    with torch.no_grad():
        for _ in range(5):
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()

        iters = 20
        t0 = time.perf_counter()
        for _ in range(iters):
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()
        dt = (time.perf_counter() - t0) / iters

    s = model.param_summary()
    seg_note = (
        f", task=seg, proto={model.proto_fusion}/{model.proto_block}(c={model.proto_ch},nm={model.num_masks}), "
        f"mt={model.mask_tower_type}(mc={model.mask_ch},b2m={model.box_to_mask})"
        if model.task == "seg"
        else (
            f", task=pose, K={model.num_keypoints}, kt={model.kpt_tower_type}(kc={model.kpt_ch},b2k={model.box_to_kpt},oks={model.pose_oks_iou})"
            if model.task == "pose"
            else (
                f", task=obb, at={model.obb_angle_tower_type}(ac={model.obb_angle_ch},b2a={model.box_to_angle},oi={model.obb_iou})"
                if model.task == "obb"
                else ""
            )
        )
    )
    print(
        f"[bench] LibreYOLO26-{args.size} ({args.head_type}{seg_note}, {s['total']/1e6:.2f}M) | "
        f"device={device} amp={amp_dtype} batch={args.batch} imgsz={args.imgsz} | "
        f"{dt*1000:.2f} ms/batch ({args.batch / dt:.1f} img/s)",
        flush=True,
    )


class IndexedTarDetDataset(BaseDetDataset):
    """Top-level picklable BaseDetDataset subclass backed by IndexedTarStore (DDP forkserver-safe)."""

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        imgsz: int = 640,
        augment: bool = False,
        mosaic_prob: float = 1.0,
        mixup_prob: float = 0.15,
        copy_paste_prob: float = 0.0,
        scale_jitter: float = 0.5,
        clean_scale_jitter: float = 0.0,
        translate_jitter: float = 0.1,
        gpu_augment: bool = True,
        subset_indices: Optional[np.ndarray] = None,
        ignore_orientation: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(
            imgsz=imgsz,
            augment=augment,
            mosaic_prob=mosaic_prob,
            mixup_prob=mixup_prob,
            copy_paste_prob=copy_paste_prob,
            scale_jitter=scale_jitter,
            clean_scale_jitter=clean_scale_jitter,
            translate_jitter=translate_jitter,
            gpu_augment=gpu_augment,
            **kwargs,
        )
        from ly26.indexed_tar_dataset import IndexedTarStore

        self.store = IndexedTarStore(
            root=root,
            split=split,
            subset_indices=subset_indices,
            ignore_orientation=ignore_orientation,
        )
        self.num_classes = self.store.num_classes
        self.class_names = self.store.class_names

    def __len__(self) -> int:
        return len(self.store)

    def load_raw_np(self, idx: int):
        rgb = self.store.decode_rgb(idx)
        boxes, labels, img_id, h_exp, w_exp = self.store.get_meta_and_boxes_px(idx)
        h_act, w_act = rgb.shape[:2]
        if (h_act, w_act) != (h_exp, w_exp) and len(boxes) > 0:
            boxes[:, [0, 2]] *= w_act / float(w_exp)
            boxes[:, [1, 3]] *= h_act / float(h_exp)
        return rgb, boxes, labels, img_id


def build_datasets(args: argparse.Namespace):
    data_dir = Path(args.data_dir)
    coco_val_json: Optional[Path] = None
    gpu_aug = not args.no_gpu_augment
    hwc_out = bool(getattr(args, "channels_last", False))
    is_seg = getattr(args, "task", "det") == "seg"
    is_pose = getattr(args, "task", "det") == "pose"
    is_obb = getattr(args, "task", "det") == "obb"
    if is_obb:
        from ly26.tasks.obb import SyntheticOBBDataset, YOLOOBBDataset

        if args.dataset == "synthetic":
            nc_obb = int(getattr(args, "num_classes", 15))
            train_ds = SyntheticOBBDataset(
                num_samples=args.synthetic_train,
                imgsz=args.imgsz,
                num_classes=nc_obb,
                seed=args.seed,
                augment=True,
                hwc_output=hwc_out,
            )
            val_ds = SyntheticOBBDataset(
                num_samples=args.synthetic_val,
                imgsz=args.imgsz,
                num_classes=nc_obb,
                seed=args.seed + 10_000,
                augment=False,
                hwc_output=hwc_out,
            )
            return train_ds, val_ds, nc_obb, None
        if args.dataset in ("dota1", "yolo"):
            root = data_dir
            if args.dataset == "dota1" and not (root / "images" / "train").exists():
                for cand in (
                    data_dir / "DOTAv1_r2",
                    data_dir / "DOTAv1_ms",
                    data_dir / "DOTAv1_bal",
                    data_dir / "DOTAv1_ss",
                    data_dir / "dota1",
                    data_dir / "DOTAv1",
                    data_dir / "dota_v1",
                ):
                    if (cand / "images" / "train").exists():
                        root = cand
                        break
            val_imgs = root / "images" / "val"
            val_lbls = root / "labels" / "val"
            if not val_imgs.exists():
                val_imgs, val_lbls = root / "images" / "valid", root / "labels" / "valid"
            train_ds = YOLOOBBDataset(
                root / "images" / "train",
                root / "labels" / "train",
                imgsz=args.imgsz,
                augment=True,
                mosaic_prob=args.mosaic_prob,
                mixup_prob=args.mixup_prob,
                copy_paste_prob=float(getattr(args, "obb_copy_paste", 0.25)),
                degrees=float(getattr(args, "obb_degrees", 180.0)),
                scale_jitter=args.scale_jitter,
                scale_min=float(getattr(args, "scale_min", 0.0)),
                scale_max=float(getattr(args, "scale_max", 0.0)),
                clean_scale_jitter=float(getattr(args, "clean_scale_jitter", 0.0)),
                vflip_prob=float(getattr(args, "obb_vflip_prob", 0.50)),
                hflip_prob=0.50,
                rot90_prob=float(getattr(args, "obb_rot90_prob", 0.50)),
                rawfull_mult=int(getattr(args, "obb_rawfull_mult", 1)),
                rare_mult=int(getattr(args, "obb_rare_mult", 1)),
                min_side=float(getattr(args, "obb_min_side", 1.0)),
                min_long_side=float(getattr(args, "obb_min_long_side", 2.0)),
                hwc_output=hwc_out,
            )
            val_ds = YOLOOBBDataset(
                val_imgs,
                val_lbls,
                imgsz=args.imgsz,
                augment=False,
                mosaic_prob=0.0,
                mixup_prob=0.0,
                degrees=0.0,
                scale_jitter=0.0,
                vflip_prob=0.0,
                hflip_prob=0.0,
                rot90_prob=0.0,
                hwc_output=hwc_out,
            )
            nc_obb = 15 if args.dataset == "dota1" else int(args.num_classes)
            return train_ds, val_ds, nc_obb, None
        raise ValueError(
            f"--task obb supports datasets 'synthetic', 'yolo', or 'dota1' (got dataset={args.dataset!r})."
        )
    if is_seg and args.dataset not in ("synthetic", "coco2017"):
        raise ValueError(
            f"--task seg requires polygon mask targets, which are supported for 'coco2017' and 'synthetic' (got dataset={args.dataset!r})."
        )
    if is_pose:
        from ly26.tasks.pose import (
            COCOPoseDataset,
            SyntheticPoseDataset,
            resolve_coco_root,
            resolve_coco_split_dir,
        )

        if args.dataset not in ("synthetic", "coco2017"):
            raise ValueError(
                f"--task pose requires keypoint targets, which are supported for 'coco2017' and 'synthetic' (got dataset={args.dataset!r})."
            )
        if args.dataset == "synthetic":
            train_ds = SyntheticPoseDataset(
                num_samples=args.synthetic_train,
                imgsz=args.imgsz,
                seed=args.seed,
                augment=True,
                num_keypoints=int(getattr(args, "num_keypoints", 17)),
            )
            val_ds = SyntheticPoseDataset(
                num_samples=args.synthetic_val,
                imgsz=args.imgsz,
                seed=args.seed + 10_000,
                augment=False,
                num_keypoints=int(getattr(args, "num_keypoints", 17)),
            )
            return train_ds, val_ds, 1, None
        root = resolve_coco_root(data_dir)
        train_json = root / "annotations" / "person_keypoints_train2017.json"
        val_json = root / "annotations" / "person_keypoints_val2017.json"
        train_ds = COCOPoseDataset(
            resolve_coco_split_dir(root, "train2017"),
            train_json,
            imgsz=args.imgsz,
            augment=True,
            mosaic_prob=args.mosaic_prob,
            mixup_prob=args.mixup_prob,
            scale_jitter=args.scale_jitter,
            scale_min=float(getattr(args, "scale_min", 0.0)),
            scale_max=float(getattr(args, "scale_max", 0.0)),
            clean_scale_jitter=float(getattr(args, "clean_scale_jitter", 0.0)),
            translate_jitter=args.translate_jitter,
            degrees=float(getattr(args, "pose_degrees", 0.0)),
            filter_empty=True,
            pose_bg_ratio=float(getattr(args, "pose_bg_ratio", 0.05)),
            seed=args.seed,
            gpu_augment=gpu_aug,
            ram_cache=args.ram_cache,
            hwc_output=hwc_out,
        )
        val_ds = COCOPoseDataset(
            resolve_coco_split_dir(root, "val2017"),
            val_json,
            imgsz=args.imgsz,
            augment=False,
            mosaic_prob=0.0,
            mixup_prob=0.0,
            filter_empty=False,
            gpu_augment=False,
            hwc_output=hwc_out,
        )
        return train_ds, val_ds, 1, val_json
    soft_masks = bool(getattr(args, "soft_masks", False)) and is_seg
    roi_mask_sz = int(getattr(args, "roi_mask_sz", 0)) if is_seg else 0
    roi_mask_expand = float(getattr(args, "roi_mask_expand", 1.125))

    if args.dataset == "synthetic":
        train_ds = SyntheticDetDataset(
            num_samples=args.synthetic_train, imgsz=args.imgsz, seed=args.seed, augment=True,
            return_masks=is_seg, soft_masks=soft_masks,
            roi_mask_sz=roi_mask_sz, roi_mask_expand=roi_mask_expand,
        )
        val_ds = SyntheticDetDataset(
            num_samples=args.synthetic_val, imgsz=args.imgsz, seed=args.seed + 10_000, augment=False,
            return_masks=is_seg, soft_masks=soft_masks,
            roi_mask_sz=roi_mask_sz, roi_mask_expand=roi_mask_expand,
        )
        num_classes = train_ds.num_classes
    elif args.dataset == "coco2017":
        root = prepare_coco2017(data_dir)
        train_ds = COCODetDataset(
            root / "train2017", root / "annotations" / "instances_train2017.json",
            imgsz=args.imgsz, augment=True,
            mosaic_prob=args.mosaic_prob, mixup_prob=args.mixup_prob,
            copy_paste_prob=args.copy_paste,
            scale_jitter=args.scale_jitter,
            scale_min=float(getattr(args, "scale_min", 0.0)),
            scale_max=float(getattr(args, "scale_max", 0.0)),
            small_cp_priority=bool(getattr(args, "small_cp_priority", False)),
            multi_label=bool(getattr(args, "multi_label", False)),
            clean_scale_jitter=getattr(args, 'clean_scale_jitter', 0.0), translate_jitter=args.translate_jitter,
            filter_empty=True, gpu_augment=gpu_aug, ram_cache=args.ram_cache,
            return_masks=is_seg, soft_masks=soft_masks,
            roi_mask_sz=roi_mask_sz, roi_mask_expand=roi_mask_expand,
            hwc_output=hwc_out,
        )
        coco_val_json = root / "annotations" / "instances_val2017.json"
        val_ds = COCODetDataset(
            root / "val2017", coco_val_json, imgsz=args.imgsz, augment=False, mosaic_prob=0.0, mixup_prob=0.0, gpu_augment=False, hwc_output=hwc_out,
        )
        num_classes = 80
    elif args.dataset in ("obj365", "obj365_minival", "obj365_fullval"):
        val_split = "val" if args.dataset == "obj365_fullval" else "minival"
        train_ds = IndexedTarDetDataset(
            data_dir,
            split="train",
            imgsz=args.imgsz,
            augment=True,
            mosaic_prob=args.mosaic_prob,
            mixup_prob=args.mixup_prob,
            copy_paste_prob=args.copy_paste,
            scale_jitter=args.scale_jitter,
            scale_min=float(getattr(args, "scale_min", 0.0)),
            scale_max=float(getattr(args, "scale_max", 0.0)),
            small_cp_priority=bool(getattr(args, "small_cp_priority", False)),
            multi_label=bool(getattr(args, "multi_label", False)),
            clean_scale_jitter=getattr(args, "clean_scale_jitter", 0.0),
            translate_jitter=args.translate_jitter,
            gpu_augment=gpu_aug,
            hwc_output=hwc_out,
        )
        val_ds = IndexedTarDetDataset(
            data_dir,
            split=val_split,
            imgsz=args.imgsz,
            augment=False,
            mosaic_prob=0.0,
            mixup_prob=0.0,
            gpu_augment=False,
            hwc_output=hwc_out,
        )
        coco_val_json = data_dir / "meta" / ("zhiyuan_objv2_val.json" if val_split == "val" else "minival.json")
        num_classes = train_ds.num_classes
    elif args.dataset == "yolo":
        train_ds = YOLODataset(
            data_dir / "images" / "train", data_dir / "labels" / "train",
            imgsz=args.imgsz, augment=True,
            mosaic_prob=args.mosaic_prob, mixup_prob=args.mixup_prob,
            copy_paste_prob=args.copy_paste,
            scale_jitter=args.scale_jitter,
            scale_min=float(getattr(args, "scale_min", 0.0)),
            scale_max=float(getattr(args, "scale_max", 0.0)),
            small_cp_priority=bool(getattr(args, "small_cp_priority", False)),
            multi_label=bool(getattr(args, "multi_label", False)),
            clean_scale_jitter=getattr(args, 'clean_scale_jitter', 0.0), translate_jitter=args.translate_jitter,
            gpu_augment=gpu_aug, hwc_output=hwc_out,
        )
        val_imgs = data_dir / "images" / "val"
        val_lbls = data_dir / "labels" / "val"
        if not val_imgs.exists():
            val_imgs, val_lbls = data_dir / "images" / "valid", data_dir / "labels" / "valid"
        val_ds = YOLODataset(val_imgs, val_lbls, imgsz=args.imgsz, augment=False, mosaic_prob=0.0, mixup_prob=0.0, gpu_augment=False, hwc_output=hwc_out)
        num_classes = args.num_classes
    else:
        raise ValueError(f"Unknown dataset={args.dataset!r}")

    return train_ds, val_ds, num_classes, coco_val_json


def _worker_init_fn(worker_id: int) -> None:
    seed = (torch.initial_seed() + worker_id) % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)
    if cv2 is not None:
        try:
            cv2.setNumThreads(0)
            cv2.ocl.setUseOpenCL(False)
        except Exception:
            pass


def _make_dataloader(
    dataset: Dataset,
    batch: int,
    shuffle: bool,
    workers: int,
    pin: bool,
    prefetch: int,
    drop_last: bool,
    sampler=None,
    generator: Optional[torch.Generator] = None,
    use_forkserver: bool = False,
    collate_fn=None,
) -> DataLoader:
    kwargs = dict(
        batch_size=batch,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=workers,
        pin_memory=pin,
        drop_last=drop_last,
        collate_fn=collate_fn or collate_det_batch,
    )
    if generator is not None:
        kwargs["generator"] = generator
    if workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = prefetch
        kwargs["worker_init_fn"] = _worker_init_fn
        if use_forkserver and os.name == "posix" and sys.platform.startswith("linux"):
            kwargs["multiprocessing_context"] = "forkserver"
    return DataLoader(dataset, **kwargs)


def run_profile(args: argparse.Namespace) -> None:
    """
    Surgical training throughput profiler:
      1. Measures real steady-state un-synchronized throughput (img/s) over N steps.
      2. Measures per-phase CUDA-event breakdown (data, h2d+aug, fwd, loss, bwd, opt+ema).
      3. Projects 100-epoch COCO 2017 wall time & Colab G4 compute-unit cost.
    """
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    device, amp_dtype, use_scaler = select_device(args.device)
    use_cuda = device.type == "cuda"
    use_cl = bool(args.channels_last and use_cuda)
    gpu_aug = not args.no_gpu_augment

    train_ds, _, num_classes, _ = build_datasets(args)
    train_loader = _make_dataloader(
        train_ds, batch=args.batch, shuffle=True, workers=args.workers,
        pin=use_cuda, prefetch=args.prefetch, drop_last=len(train_ds) >= args.batch,
    )

    raw_model = LibreYOLO26(
        size=args.size,
        num_classes=num_classes,
        pretrained=not args.no_pretrained,
        head_type=args.head_type,
        head_act=getattr(args, "head_act", "silu"),
        dense_p45_cls=bool(getattr(args, "dense_p45_cls", False)),
        head_cls_widths=getattr(args, "head_cls_widths", "") or None,
        head_box_widths=getattr(args, "head_box_widths", "") or None,
        head_p3_dw_k=int(getattr(args, "head_p3_dw_k", 3)),
        p2_bridge=str(getattr(args, "p2_bridge", "none")),
        fast_stem=bool(getattr(args, "fast_stem", False)),
        fast_stem_act=str(getattr(args, "fast_stem_act", "relu")),
        fast_stem_mid_ch=int(getattr(args, "fast_stem_mid_ch", 32)),
        fast_stem_refine=bool(getattr(args, "fast_stem_refine", False)),
        backbone_trim_s2=int(getattr(args, "backbone_trim_s2", 0)),
        freeze_stem=not args.no_freeze_stem,
        backbone_override=args.backbone,
        p2_fusion=args.p2_fusion,
        drop_path_rate=args.drop_path,
        neck_type=args.neck_type,
        neck_act=args.neck_act,
        neck_depth=args.neck_depth or None,
        neck_stage_depths=getattr(args, "neck_stage_depths", "") or None,
        neck_channels=args.neck_channels or None,
        csp_shortcut=bool(getattr(args, "csp_shortcut", False)),
        neck_up4_mode=str(getattr(args, "neck_up4_mode", "nearest")),
        neck_drop_path=float(getattr(args, "neck_drop_path", 0.0)),
        p5_context=args.p5_context,
        neck_down=getattr(args, "neck_down", "conv"),
        dense_p45=args.dense_p45,
        pan5_hidden=args.pan5_hidden,
        sppf_shortcut=bool(getattr(args, "sppf_shortcut", False)),
        pan_p5_context=getattr(args, "pan_p5_context", "none"),
        p4_context=getattr(args, "p4_context", "none"),
        pan_p4_context=getattr(args, "pan_p4_context", "none"),
        p4_attn_depth=int(getattr(args, "p4_attn_depth", 2)),
        p5_attn_depth=int(getattr(args, "p5_attn_depth", 1)),
        neck_hypergraph=bool(getattr(args, "neck_hypergraph", False)),
        signed_ltrb=bool(getattr(args, "signed_ltrb", False)),
        strip_lab=getattr(args, "strip_lab", False),
        lab_anneal_epochs=getattr(args, "lab_anneal_epochs", 0),
        normalize_input=not getattr(args, "no_input_norm", False),
        backbone_ckpt=getattr(args, "backbone_ckpt", ""),
        task=getattr(args, "task", "det"),
        num_masks=getattr(args, "num_masks", 32),
        proto_fusion=str(getattr(args, "proto_fusion", "v3_edge")),
        proto_ch=int(getattr(args, "proto_ch", 0)),
        proto_block=str(getattr(args, "proto_block", "hybrid")),
        mask_ch=int(getattr(args, "mask_ch", 0)),
        mask_tower_type=str(getattr(args, "mask_tower_type", "dense")),
        box_to_mask=bool(getattr(args, "box_to_mask", False)),
        sem_aux=bool(getattr(args, "sem_aux", False)),
    ).to(device)
    if use_cl:
        raw_model = raw_model.to(memory_format=torch.channels_last)

    ema = ModelEMA(raw_model, decay=args.ema_decay)
    is_seg_prof = raw_model.task == "seg"
    if is_seg_prof:
        criterion: nn.Module = SegmentationLoss(
            num_classes=num_classes,
            strides=raw_model.head.strides,
            box_weight=float(getattr(args, "box_weight", 7.5)),
            cls_weight=float(getattr(args, "cls_weight", 0.5)),
            l1_weight=float(getattr(args, "l1_weight", 0.75)),
            seg_weight=float(getattr(args, "seg_weight", 7.5)),
            dice_weight=float(getattr(args, "seg_dice_weight", 0.0)),
            soft_masks=bool(getattr(args, "soft_masks", False)),
            signed_ltrb=raw_model.signed_ltrb,
            cls_loss=str(getattr(args, "cls_loss", "bce")),
            vfl_alpha=float(getattr(args, "vfl_alpha", 0.75)),
            vfl_gamma=float(getattr(args, "vfl_gamma", 2.0)),
            small_p3_conflict=bool(getattr(args, "small_p3_conflict", False)),
            small_box_boost=float(getattr(args, "small_box_boost", 0.0)),
            nwd_weight=float(getattr(args, "nwd_weight", 0.0)),
            tal_alpha=float(getattr(args, "tal_alpha", 0.5)),
            tal_beta=float(getattr(args, "tal_beta", 6.0)),
            roi_weight=float(getattr(args, "seg_roi_weight", 0.0)),
            roi_edge_weight=float(getattr(args, "seg_roi_edge_weight", 1.0)),
            roi_expand=float(getattr(args, "roi_mask_expand", 1.125)),
            sem_aux_weight=float(getattr(args, "sem_aux_weight", 0.0)),
            mask_prior_weight=float(getattr(args, "mask_prior_weight", 0.0)),
        ).to(device)
    else:
        criterion = DetectionLoss(
            num_classes=num_classes,
            strides=raw_model.head.strides,
            signed_ltrb=bool(getattr(args, "signed_ltrb", False)),
            l1_weight=float(getattr(args, "l1_weight", 0.75)),
        ).to(device)
    optimizer = build_optimizer(
        raw_model, args.lr, args.lr_backbone_mult, args.weight_decay, fused=not args.no_fused_optim,
        optimizer=args.optimizer, momentum=args.momentum, nesterov=args.nesterov,
        lr_neck_mult=args.lr_neck_mult,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if use_cuda else None

    train_model: nn.Module = raw_model
    if args.compile != "none":
        t_c = time.perf_counter()
        train_model = torch.compile(raw_model, mode=args.compile)
        print(f"[profile] torch.compile(mode={args.compile!r}) initialized in {time.perf_counter()-t_c:.1f}s (compiles on warmup)", flush=True)

    train_model.train()
    data_iter = iter(train_loader)

    def next_batch():
        nonlocal data_iter
        try:
            return next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            return next(data_iter)

    def _prepare_prof_batch(batch_raw):
        if len(batch_raw) == 7:
            im, gb, gl, gm, gmk, groi, _ = batch_raw
            return gpu_prepare_batch(
                im, gb, gl, gm, device, args.imgsz,
                augment=(gpu_aug and args.dataset != "synthetic"), channels_last=use_cl,
                gt_masks=gmk, gt_roi_masks=groi,
            )
        if len(batch_raw) == 6:
            im, gb, gl, gm, gmk, _ = batch_raw
            im, gb, gl, gm, gmk = gpu_prepare_batch(
                im, gb, gl, gm, device, args.imgsz,
                augment=(gpu_aug and args.dataset != "synthetic"), channels_last=use_cl,
                gt_masks=gmk,
            )
            return im, gb, gl, gm, gmk, None
        im, gb, gl, gm, _ = batch_raw
        im, gb, gl, gm = gpu_prepare_batch(
            im, gb, gl, gm, device, args.imgsz,
            augment=(gpu_aug and args.dataset != "synthetic"), channels_last=use_cl,
        )
        return im, gb, gl, gm, None, None

    warmup = max(3, min(10, args.profile_steps // 2))
    steps = args.profile_steps

    # 1. Warmup (triggers cuDNN autotuning & torch.compile Inductor/CUDA Graph capture)
    t_w = time.perf_counter()
    for _ in range(warmup):
        batch_raw = next_batch()
        if args.compile == "reduce-overhead" and hasattr(torch, "compiler") and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
            torch.compiler.cudagraph_mark_step_begin()
        imgs, gt_boxes, gt_labels, gt_mask, gt_masks_b, gt_roi_b = _prepare_prof_batch(batch_raw)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            preds = train_model(imgs)
            if is_seg_prof:
                loss, _ = criterion(preds, gt_boxes, gt_labels, gt_mask, gt_masks_b, gt_roi_b)
            else:
                loss, _ = criterion(preds, gt_boxes, gt_labels, gt_mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=10.0)
        optimizer.step()
        ema.update(raw_model)
    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
    warmup_s = time.perf_counter() - t_w

    # 2. Steady-state un-synchronized wall throughput (true overlapped pipeline speed)
    t0 = time.perf_counter()
    for _ in range(steps):
        batch_raw = next_batch()
        if args.compile == "reduce-overhead" and hasattr(torch, "compiler") and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
            torch.compiler.cudagraph_mark_step_begin()
        imgs, gt_boxes, gt_labels, gt_mask, gt_masks_b, gt_roi_b = _prepare_prof_batch(batch_raw)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            preds = train_model(imgs)
            if is_seg_prof:
                loss, _ = criterion(preds, gt_boxes, gt_labels, gt_mask, gt_masks_b, gt_roi_b)
            else:
                loss, _ = criterion(preds, gt_boxes, gt_labels, gt_mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=10.0)
        optimizer.step()
        ema.update(raw_model)
    if use_cuda:
        torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1000.0 / steps
    ips = args.batch * 1000.0 / max(wall_ms, 1e-6)
    vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if use_cuda else 0.0

    # 3. Synchronized per-phase breakdown (10 steps) to pinpoint exact bottleneck
    p_steps = min(10, steps)
    phases = {"data": 0.0, "h2d_aug": 0.0, "fwd": 0.0, "loss": 0.0, "bwd": 0.0, "opt_ema": 0.0}
    for _ in range(p_steps):
        if use_cuda:
            torch.cuda.synchronize()
        t_a = time.perf_counter()
        batch_raw = next_batch()
        phases["data"] += (time.perf_counter() - t_a) * 1000.0

        if use_cuda:
            e0, e1, e2, e3, e4, e5 = (torch.cuda.Event(enable_timing=True) for _ in range(6))
            e0.record()
        if args.compile == "reduce-overhead" and hasattr(torch, "compiler") and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
            torch.compiler.cudagraph_mark_step_begin()
        imgs, gt_boxes, gt_labels, gt_mask, gt_masks_b, gt_roi_b = _prepare_prof_batch(batch_raw)
        if use_cuda:
            e1.record()
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            preds = train_model(imgs)
            if use_cuda:
                e2.record()
            if is_seg_prof:
                loss, _ = criterion(preds, gt_boxes, gt_labels, gt_mask, gt_masks_b, gt_roi_b)
            else:
                loss, _ = criterion(preds, gt_boxes, gt_labels, gt_mask)
            if use_cuda:
                e3.record()
        loss.backward()
        if use_cuda:
            e4.record()
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=10.0)
        optimizer.step()
        ema.update(raw_model)
        if use_cuda:
            e5.record()
            torch.cuda.synchronize()
            phases["h2d_aug"] += e0.elapsed_time(e1)
            phases["fwd"] += e1.elapsed_time(e2)
            phases["loss"] += e2.elapsed_time(e3)
            phases["bwd"] += e3.elapsed_time(e4)
            phases["opt_ema"] += e4.elapsed_time(e5)

    for k in phases:
        phases[k] /= p_steps
    gpu_sum = phases["h2d_aug"] + phases["fwd"] + phases["loss"] + phases["bwd"] + phases["opt_ema"]
    coco_100ep_hrs = (118_287 * 100) / max(ips, 1e-6) / 3600.0
    g4_cu = coco_100ep_hrs * 10.05

    print(
        f"[profile] cfg: size={args.size} batch={args.batch} workers={args.workers} "
        f"mosaic={args.mosaic_prob} cl={use_cl} compile={args.compile} "
        f"fused_opt={not args.no_fused_optim} gpu_aug={gpu_aug} ram_cache={args.ram_cache}",
        flush=True,
    )
    print(
        f"[profile] throughput: {ips:7.1f} img/s | wall={wall_ms:6.2f} ms/step | "
        f"vram={vram_gb:5.2f} GB | warmup={warmup_s:.1f}s | "
        f"proj_100ep_coco={coco_100ep_hrs:.2f}h (~{g4_cu:.1f} G4 CU)",
        flush=True,
    )
    print(
        f"[profile] phases (ms): data={phases['data']:.2f} | h2d+aug={phases['h2d_aug']:.2f} | "
        f"fwd={phases['fwd']:.2f} | loss={phases['loss']:.2f} | bwd={phases['bwd']:.2f} | "
        f"opt+ema={phases['opt_ema']:.2f} | gpu_sum={gpu_sum:.2f} (gpu_util~{100.0*gpu_sum/max(wall_ms,1e-6):.0f}%)",
        flush=True,
    )


def run_train(args: argparse.Namespace) -> None:
    import contextlib
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data.distributed import DistributedSampler

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    is_main = (rank == 0)

    if is_ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))

    try:
        random.seed(args.seed + rank * 997)
        np.random.seed(args.seed + rank * 997)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed + rank * 997)
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")

        if is_ddp:
            device = torch.device(f"cuda:{local_rank}")
            bf16_ok = torch.cuda.is_bf16_supported()
            amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
            use_scaler = not bf16_ok
        else:
            device, amp_dtype, use_scaler = select_device(args.device)

        use_cuda = device.type == "cuda"
        use_cl = bool(args.channels_last and use_cuda)
        gpu_aug = not args.no_gpu_augment

        ms_sizes: List[int] = [int(x.strip()) for x in args.multi_scale.split(",") if x.strip()]
        for sz in ms_sizes:
            if sz <= 0 or sz % 32 != 0:
                raise ValueError(f"--multi-scale sizes must be positive multiples of 32, got {sz}")
        if ms_sizes and args.compile != "none":
            try:
                torch._dynamo.config.cache_size_limit = max(64, len(ms_sizes) * 8)
                torch._dynamo.config.accumulated_cache_size_limit = max(128, len(ms_sizes) * 16)
            except Exception:
                pass

        gpu_name = torch.cuda.get_device_name(local_rank if is_ddp else 0) if use_cuda else str(device)
        if is_main:
            print(
                f"[init] Device: {gpu_name} (world_size={world_size}) | AMP: {amp_dtype} | "
                f"channels_last={use_cl} | compile={args.compile} | fused_opt={not args.no_fused_optim} | "
                f"gpu_aug={gpu_aug} | multi_scale={ms_sizes or [args.imgsz]}",
                flush=True,
            )

        train_ds, val_ds, num_classes, coco_val_json = build_datasets(args)
        is_pose_task_cfg = getattr(args, "task", "det") == "pose"
        is_obb_task_cfg = getattr(args, "task", "det") == "obb"
        if is_pose_task_cfg:
            from ly26.tasks.pose import (
                PoseLoss,
                collate_pose_batch,
                gpu_prepare_pose_batch,
                remap_det_to_pose_state_dict,
            )
            dl_collate_fn = collate_pose_batch
        elif is_obb_task_cfg:
            from ly26.tasks.obb import (
                OBBLoss,
                collate_obb_batch,
                gpu_prepare_obb_batch,
                remap_det_to_obb_state_dict,
            )
            dl_collate_fn = collate_obb_batch
        else:
            dl_collate_fn = collate_det_batch
        if is_main:
            print(
                f"[data] dataset={args.dataset} | train={len(train_ds)} | val={len(val_ds)} | classes={num_classes} | "
                f"mosaic={args.mosaic_prob} mixup={args.mixup_prob} cp={args.copy_paste} scale={args.scale_jitter}",
                flush=True,
            )

        train_sampler = (
            DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True, seed=args.seed)
            if is_ddp else None
        )
        dl_gen = torch.Generator()
        dl_gen.manual_seed(args.seed + rank * 1009)
        train_loader = _make_dataloader(
            train_ds, batch=args.batch, shuffle=True, workers=args.workers,
            pin=use_cuda, prefetch=args.prefetch, drop_last=len(train_ds) >= args.batch,
            sampler=train_sampler, generator=dl_gen, use_forkserver=is_ddp,
            collate_fn=dl_collate_fn,
        )
        val_batch = min(16, max(args.batch, 8)) if int(args.imgsz) >= 1024 else min(64, max(args.batch, 32))
        val_loader = (
            _make_dataloader(
                val_ds, batch=val_batch, shuffle=False, workers=min(8, args.workers),
                pin=use_cuda, prefetch=args.prefetch, drop_last=False,
                collate_fn=dl_collate_fn,
            )
            if is_main else None
        )

        # Ensure rank 0 downloads pretrained timm backbone first, then others load from cache
        if is_ddp and not is_main:
            dist.barrier()
        raw_model = LibreYOLO26(
            size=args.size,
            num_classes=num_classes,
            pretrained=not args.no_pretrained,
            head_type=args.head_type,
            head_act=getattr(args, "head_act", "silu"),
            dense_p45_cls=bool(getattr(args, "dense_p45_cls", False)),
            head_cls_widths=getattr(args, "head_cls_widths", "") or None,
            head_box_widths=getattr(args, "head_box_widths", "") or None,
            head_p3_dw_k=int(getattr(args, "head_p3_dw_k", 3)),
            p2_bridge=str(getattr(args, "p2_bridge", "none")),
            fast_stem=bool(getattr(args, "fast_stem", False)),
            fast_stem_act=str(getattr(args, "fast_stem_act", "relu")),
            fast_stem_mid_ch=int(getattr(args, "fast_stem_mid_ch", 32)),
            fast_stem_refine=bool(getattr(args, "fast_stem_refine", False)),
            backbone_trim_s2=int(getattr(args, "backbone_trim_s2", 0)),
            freeze_stem=not args.no_freeze_stem,
            backbone_override=args.backbone,
            p2_fusion=args.p2_fusion,
            drop_path_rate=args.drop_path,
            neck_type=args.neck_type,
            neck_act=args.neck_act,
            neck_depth=args.neck_depth or None,
            neck_stage_depths=getattr(args, "neck_stage_depths", "") or None,
            neck_channels=args.neck_channels or None,
            csp_shortcut=bool(getattr(args, "csp_shortcut", False)),
            neck_up4_mode=str(getattr(args, "neck_up4_mode", "nearest")),
            neck_drop_path=float(getattr(args, "neck_drop_path", 0.0)),
            p5_context=args.p5_context,
            neck_down=getattr(args, "neck_down", "conv"),
            dense_p45=args.dense_p45, pan5_hidden=args.pan5_hidden,
            sppf_shortcut=bool(getattr(args, "sppf_shortcut", False)),
            pan_p5_context=getattr(args, "pan_p5_context", "none"),
            p4_context=getattr(args, "p4_context", "none"),
            pan_p4_context=getattr(args, "pan_p4_context", "none"),
            p4_attn_depth=int(getattr(args, "p4_attn_depth", 2)),
            p5_attn_depth=int(getattr(args, "p5_attn_depth", 1)),
            neck_hypergraph=bool(getattr(args, "neck_hypergraph", False)),
            signed_ltrb=bool(getattr(args, "signed_ltrb", False)),
            strip_lab=getattr(args, "strip_lab", False),
            lab_anneal_epochs=getattr(args, "lab_anneal_epochs", 0),
            normalize_input=not getattr(args, "no_input_norm", False),
            backbone_ckpt=getattr(args, "backbone_ckpt", ""),
            task=getattr(args, "task", "det"),
            num_masks=getattr(args, "num_masks", 32),
            proto_fusion=str(getattr(args, "proto_fusion", "v3_edge")),
            proto_ch=int(getattr(args, "proto_ch", 0)),
            proto_block=str(getattr(args, "proto_block", "hybrid")),
            mask_ch=int(getattr(args, "mask_ch", 0)),
            mask_tower_type=str(getattr(args, "mask_tower_type", "dense")),
            box_to_mask=bool(getattr(args, "box_to_mask", False)),
            sem_aux=bool(getattr(args, "sem_aux", False)),
            mask_iou=bool(getattr(args, "mask_iou", False)),
            num_keypoints=int(getattr(args, "num_keypoints", 17)),
            kpt_ch=int(getattr(args, "kpt_ch", 0)),
            kpt_blocks=int(getattr(args, "kpt_blocks", 2)),
            kpt_tower_type=str(getattr(args, "kpt_tower_type", "stride_aware")),
            box_to_kpt=bool(getattr(args, "box_to_kpt", False)),
            pose_oks_iou=bool(getattr(args, "pose_oks_iou", False)),
            pose_uncert_loss=str(getattr(args, "pose_uncert_loss", "none")),
            pose_p45_only=bool(getattr(args, "pose_p45_only", False)),
            pose_dcc=bool(getattr(args, "pose_dcc", False)),
            pose_dcc_in_ch=int(getattr(args, "pose_dcc_in_ch", 0)),
            pose_dcc_feat_ch=int(getattr(args, "pose_dcc_feat_ch", 128)),
            pose_dcc_bins=str(getattr(args, "pose_dcc_bins", "192,256")),
            pose_hm_aux=bool(getattr(args, "pose_hm_aux", False)),
            obb_angle_ch=int(getattr(args, "obb_angle_ch", 48)),
            obb_angle_tower_type=str(getattr(args, "obb_angle_tower_type", "stride_aware")),
            box_to_angle=bool(getattr(args, "box_to_angle", False)),
            obb_iou=bool(getattr(args, "obb_iou", False)),
        ).to(device)
        if is_ddp and is_main:
            dist.barrier()

        init_ckpt_arg = str(getattr(args, "init_ckpt", "") or "")
        init_use_raw = bool(getattr(args, "init_use_raw", False))
        l2sp_weight = max(0.0, float(getattr(args, "l2sp_weight", 0.0)))
        init_matched_keys: set = set()
        l2sp_init_tensors: Dict[str, torch.Tensor] = {}
        if init_ckpt_arg and (not args.resume or l2sp_weight > 0.0):
            init_path = resolve_checkpoint_path(init_ckpt_arg, is_main=is_main, is_ddp=is_ddp)
            init_data = torch.load(init_path, map_location="cpu", weights_only=True)
            if init_use_raw:
                init_sd = init_data.get("model") or init_data.get("ema_model") or init_data
            else:
                init_sd = init_data.get("ema_model") or init_data.get("model") or init_data
            init_sd = migrate_legacy_p2_state_dict(init_sd, raw_model)
            cur_sd = raw_model.state_dict()
            src_is_3scale = any(k.startswith("head.cls_preds.2.") for k in init_sd)
            need_p45_shift = (raw_model.task == "pose") and bool(raw_model.pose_p45_only) and src_is_3scale
            matched_sd = {}
            for k, v in init_sd.items():
                if need_p45_shift and (
                    k.startswith("head.box_towers.")
                    or k.startswith("head.cls_stems.")
                    or k.startswith("head.cls_preds.")
                    or k.startswith("head.scale_aligns.")
                ):
                    continue
                if k in cur_sd and tuple(v.shape) == tuple(cur_sd[k].shape):
                    matched_sd[k] = v
            mapped_o365_sd: Dict[str, torch.Tensor] = {}
            mapped_pose_sd: Dict[str, torch.Tensor] = {}
            if bool(getattr(args, "map_o365_head", False)) and raw_model.task != "pose":
                mapped_o365_sd = remap_o365_cls_head_state_dict(init_sd, cur_sd)
                matched_sd.update(mapped_o365_sd)
            if raw_model.task == "pose":
                mapped_pose_sd = remap_det_to_pose_state_dict(
                    init_sd, cur_sd, person_idx=0, p45_only=need_p45_shift
                )
                matched_sd.update(mapped_pose_sd)
            elif raw_model.task == "obb":
                matched_sd = remap_det_to_obb_state_dict(init_sd, cur_sd)
            init_matched_keys = set(matched_sd.keys())
            if l2sp_weight > 0.0:
                l2sp_init_tensors = matched_sd
            if not args.resume:
                inc = raw_model.load_state_dict(matched_sd, strict=False)
                if is_main:
                    map_note = f", mapped_o365_cls={len(mapped_o365_sd)} (80/80 COCO)" if mapped_o365_sd else ""
                    if mapped_pose_sd:
                        p45_tag = "P4/P5 shift + idx=0" if need_p45_shift else "idx=0"
                        map_note += f", mapped_pose_head={len(mapped_pose_sd)} ({p45_tag})"
                    src_note = "raw" if init_use_raw else "ema"
                    print(
                        f"[init-ckpt] Warm-started ({src_note}) from {init_ckpt_arg} "
                        f"(matched={len(matched_sd)}/{len(cur_sd)} tensors{map_note}, "
                        f"missing={len(inc.missing_keys)}, skipped_src={len(init_sd) - len(matched_sd)})",
                        flush=True,
                    )
        elif args.resume and l2sp_weight > 0.0:
            raise ValueError(
                "Resuming with --l2sp-weight > 0 requires --init-ckpt so L2-SP reference tensors and optimizer groups match."
            )

        if use_cl:
            raw_model = raw_model.to(memory_format=torch.channels_last)

        l2sp_refs: Dict[int, torch.Tensor] = {}
        if l2sp_weight > 0.0 and init_matched_keys:
            for pname, p in raw_model.named_parameters():
                if (
                    p.requires_grad
                    and pname in init_matched_keys
                    and not pname.startswith("head.cls_preds.")
                    and not _is_seg_head_param(pname)
                    and not _is_pose_head_param(pname)
                    and not _is_obb_head_param(pname)
                    and p.ndim > 1
                    and not pname.endswith(".bias")
                    and ".bn." not in pname
                ):
                    ref_src = l2sp_init_tensors.get(pname)
                    if ref_src is not None:
                        ref_t = ref_src.to(device=p.device, dtype=p.dtype).detach().clone()
                        if use_cl and ref_t.ndim == 4:
                            ref_t = ref_t.to(memory_format=torch.channels_last)
                        l2sp_refs[id(p)] = ref_t
                    else:
                        l2sp_refs[id(p)] = p.detach().clone()
            if is_main:
                mode_lbl = "restored on resume" if args.resume else "anchored"
                print(
                    f"[l2-sp] {mode_lbl.capitalize()} {len(l2sp_refs)} pretrained weight tensors to init (l2sp_weight={l2sp_weight})",
                    flush=True,
                )
        del l2sp_init_tensors

        stem_distill_steps = max(0, int(getattr(args, "stem_distill_steps", 0)))
        teacher_stem_ref = getattr(raw_model.backbone, "_teacher_stem_ref", None)
        raw_model.backbone._teacher_stem_ref = None
        if stem_distill_steps > 0 and raw_model.fast_stem and not args.resume and not init_ckpt_arg:
            if teacher_stem_ref:
                if is_main:
                    teacher_stem = teacher_stem_ref[0].to(device).eval()
                    if use_cl:
                        teacher_stem = teacher_stem.to(memory_format=torch.channels_last)
                    student_stem = raw_model.backbone.net.stem
                    student_stem.train()
                    distill_opt = torch.optim.AdamW(student_stem.parameters(), lr=3e-3, weight_decay=1e-4)
                    t_sd = time.perf_counter()
                    first_mse = last_mse = first_cos = last_cos = 0.0
                    sd_workers = min(8, args.workers)
                    sd_kw: Dict[str, Any] = dict(
                        batch_size=args.batch,
                        shuffle=True,
                        num_workers=sd_workers,
                        pin_memory=use_cuda,
                        drop_last=len(train_ds) >= args.batch,
                        collate_fn=collate_det_batch,
                    )
                    if sd_workers > 0:
                        sd_kw["worker_init_fn"] = _worker_init_fn
                        if is_ddp and os.name == "posix" and sys.platform.startswith("linux"):
                            sd_kw["multiprocessing_context"] = "forkserver"
                    sd_loader = DataLoader(train_ds, **sd_kw)
                    dl_iter = iter(sd_loader)
                    for s_idx in range(1, stem_distill_steps + 1):
                        try:
                            sd_batch = next(dl_iter)
                        except StopIteration:
                            dl_iter = iter(sd_loader)
                            sd_batch = next(dl_iter)
                        sd_imgs = sd_batch[0].to(device, non_blocking=True)
                        if sd_imgs.ndim == 4 and sd_imgs.shape[-1] == 3 and sd_imgs.shape[1] != 3:
                            sd_imgs = sd_imgs.permute(0, 3, 1, 2)
                        if sd_imgs.dtype == torch.uint8:
                            sd_imgs = sd_imgs.float().mul_(1.0 / 255.0)
                        else:
                            sd_imgs = sd_imgs.float()
                        if use_cl and not sd_imgs.is_contiguous(memory_format=torch.channels_last):
                            sd_imgs = sd_imgs.to(memory_format=torch.channels_last)
                        if raw_model.backbone.normalize_input:
                            sd_imgs = (sd_imgs - raw_model.backbone.img_mean) / raw_model.backbone.img_std
                        prog = float(s_idx - 1) / float(max(1, stem_distill_steps - 1))
                        cur_sd_lr = 1e-4 + 0.5 * (3e-3 - 1e-4) * (1.0 + math.cos(math.pi * prog))
                        for g in distill_opt.param_groups:
                            g["lr"] = cur_sd_lr
                        distill_opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                            with torch.no_grad():
                                y_t = teacher_stem(sd_imgs)
                            y_s = student_stem(sd_imgs)
                            loss_sd = F.mse_loss(y_s.float(), y_t.float())
                        loss_sd.backward()
                        distill_opt.step()
                        if s_idx == 1 or s_idx == stem_distill_steps:
                            with torch.no_grad():
                                cos_v = F.cosine_similarity(
                                    y_s.float().flatten(1), y_t.float().flatten(1), dim=1
                                ).mean().item()
                            if s_idx == 1:
                                first_mse, first_cos = float(loss_sd.item()), float(cos_v)
                            if s_idx == stem_distill_steps:
                                last_mse, last_cos = float(loss_sd.item()), float(cos_v)
                    del teacher_stem, distill_opt, dl_iter, sd_loader
                    if use_cuda:
                        torch.cuda.synchronize()
                    print(
                        f"[stem-distill] Warm-started FastStem (act={raw_model.fast_stem_act}, mid={raw_model.fast_stem_mid_ch}, "
                        f"refine={raw_model.fast_stem_refine}) over {stem_distill_steps} steps in {time.perf_counter()-t_sd:.1f}s | "
                        f"MSE {first_mse:.4f} -> {last_mse:.4f} | cos {first_cos:.4f} -> {last_cos:.4f}",
                        flush=True,
                    )
                if is_ddp:
                    dist.barrier()
                    for t in list(raw_model.backbone.net.stem.parameters()) + list(raw_model.backbone.net.stem.buffers()):
                        dist.broadcast(t.data, src=0)
                    dist.barrier()
            elif is_main:
                print("[stem-distill] Skipped (no pretrained teacher stem available)", flush=True)
        del teacher_stem_ref

        if is_main:
            ps = raw_model.param_summary()
            bb_src = f", bb_ckpt={raw_model.backbone_ckpt}" if raw_model.backbone_ckpt else ""
            print(
                f"[model] LibreYOLO26-{args.size} (task={raw_model.task}, {args.head_type}, bb={raw_model.backbone_name}{bb_src}, "
                f"norm={raw_model.normalize_input}, p2_fusion={raw_model.p2_fusion}, signed_ltrb={raw_model.signed_ltrb}, drop_path={raw_model.drop_path_rate}, "
                f"eval_iou={args.eval_iou_thresh:.2f}) | "
                f"total={ps['total']/1e6:.2f}M (backbone={ps['backbone']/1e6:.2f}M, "
                f"neck={ps['neck']/1e6:.2f}M, head={ps['head']/1e6:.2f}M)",
                flush=True,
            )

        grad_accum = max(1, int(args.grad_accum))
        eff_batch = args.batch * grad_accum * world_size
        ema_tau = args.ema_tau if args.ema_tau > 0.0 else 2000.0 * (64.0 / float(max(1, eff_batch)))
        freeze_bb_epochs = int(getattr(args, "freeze_backbone_epochs", 0))
        if freeze_bb_epochs < 0:
            raise ValueError(f"--freeze-backbone-epochs must be >= 0, got {freeze_bb_epochs}")
        permanent_freeze_bb = freeze_bb_epochs >= args.epochs
        if permanent_freeze_bb:
            raw_model.backbone.backbone_frozen = True
            for p in raw_model.backbone.parameters():
                p.requires_grad_(False)
            if is_main:
                print(
                    f"[freeze] Permanently freezing entire backbone (params + BN) for all {args.epochs} epochs",
                    flush=True,
                )
        backbone_trainable_params = [
            p
            for n, p in raw_model.backbone.named_parameters()
            if p.requires_grad and not (raw_model.fast_stem and n.startswith("net.stem."))
        ]

        ema = ModelEMA(raw_model, decay=args.ema_decay, tau=ema_tau) if is_main else None
        if is_main:
            print(
                f"[ema] decay={args.ema_decay} | tau={ema_tau:.1f} steps "
                f"(batch={args.batch}, grad_accum={grad_accum}, world_size={world_size}, eff_batch={eff_batch})",
                flush=True,
            )
        is_seg_task = raw_model.task == "seg"
        is_pose_task = raw_model.task == "pose"
        is_obb_task = raw_model.task == "obb"
        target_pose_tal_w = float(getattr(args, "pose_tal_weight", 0.25))
        target_pose_cls_oks_w = float(getattr(args, "pose_cls_oks_weight", 0.5))
        if is_seg_task:
            criterion: nn.Module = SegmentationLoss(
                num_classes=num_classes,
                strides=raw_model.head.strides,
                box_weight=float(getattr(args, "box_weight", 7.5)),
                cls_weight=float(getattr(args, "cls_weight", 0.5)),
                l1_weight=float(getattr(args, "l1_weight", 0.75)),
                seg_weight=float(getattr(args, "seg_weight", 7.5)),
                dice_weight=float(getattr(args, "seg_dice_weight", 0.0)),
                soft_masks=bool(getattr(args, "soft_masks", False)),
                signed_ltrb=raw_model.signed_ltrb,
                cls_loss=str(getattr(args, "cls_loss", "bce")),
                vfl_alpha=float(getattr(args, "vfl_alpha", 0.75)),
                vfl_gamma=float(getattr(args, "vfl_gamma", 2.0)),
                small_p3_conflict=bool(getattr(args, "small_p3_conflict", False)),
                small_box_boost=float(getattr(args, "small_box_boost", 0.0)),
                nwd_weight=float(getattr(args, "nwd_weight", 0.0)),
                tal_alpha=float(getattr(args, "tal_alpha", 0.5)),
                tal_beta=float(getattr(args, "tal_beta", 6.0)),
                roi_weight=float(getattr(args, "seg_roi_weight", 0.0)),
                roi_edge_weight=float(getattr(args, "seg_roi_edge_weight", 1.0)),
                roi_expand=float(getattr(args, "roi_mask_expand", 1.125)),
                sem_aux_weight=float(getattr(args, "sem_aux_weight", 0.0)),
                mask_prior_weight=float(getattr(args, "mask_prior_weight", 0.0)),
                mask_iou_weight=float(getattr(args, "mask_iou_weight", 0.0)),
            ).to(device)
        elif is_pose_task:
            criterion = PoseLoss(
                num_classes=num_classes,
                num_keypoints=raw_model.num_keypoints,
                strides=raw_model.head.strides,
                box_weight=float(getattr(args, "box_weight", 7.5)),
                cls_weight=float(getattr(args, "cls_weight", 0.5)),
                l1_weight=float(getattr(args, "l1_weight", 0.75)),
                kpt_weight=float(getattr(args, "kpt_weight", 12.0)),
                kobj_weight=float(getattr(args, "kobj_weight", 1.0)),
                pose_uncert_loss="none",
                pose_oks_iou_weight=float(getattr(args, "pose_oks_iou_weight", 1.0)),
                pose_tal_weight=target_pose_tal_w,
                pose_cls_oks_weight=target_pose_cls_oks_w,
                pose_dcc=raw_model.pose_dcc,
                pose_mle_weight=float(getattr(args, "pose_mle_weight", 5.0)),
                pose_dcc_oks_weight=float(getattr(args, "pose_dcc_oks_weight", 6.0)),
                pose_hm_aux_weight=float(getattr(args, "pose_hm_aux_weight", 0.0)),
                dcc_module=raw_model.head.dcc,
                signed_ltrb=raw_model.signed_ltrb,
                cls_loss=str(getattr(args, "cls_loss", "bce")),
                vfl_alpha=float(getattr(args, "vfl_alpha", 0.75)),
                vfl_gamma=float(getattr(args, "vfl_gamma", 2.0)),
                small_p3_conflict=bool(getattr(args, "small_p3_conflict", False)),
                small_box_boost=float(getattr(args, "small_box_boost", 0.0)),
                nwd_weight=float(getattr(args, "nwd_weight", 0.0)),
                tal_alpha=float(getattr(args, "tal_alpha", 0.5)),
                tal_beta=float(getattr(args, "tal_beta", 6.0)),
            ).to(device)
        elif is_obb_task:
            criterion = OBBLoss(
                num_classes=num_classes,
                strides=raw_model.head.strides,
                box_weight=float(getattr(args, "box_weight", 7.5)),
                cls_weight=float(getattr(args, "cls_weight", 0.5)),
                obb_iou_weight=float(getattr(args, "obb_iou_weight", 1.0)),
                obb_iou_neg_weight=float(getattr(args, "obb_iou_neg_weight", 0.0)),
                ltrb_l1_weight=float(getattr(args, "obb_ltrb_l1_weight", 0.0)),
                angle_cos4_weight=float(getattr(args, "obb_angle_cos4_weight", 0.15)),
                signed_ltrb=raw_model.signed_ltrb,
                tal_alpha=float(getattr(args, "tal_alpha", 0.5)),
                tal_beta=float(getattr(args, "tal_beta", 6.0)),
                small_box_rescue=True,
                small_p3_conflict=True,
            ).to(device)
        else:
            criterion = DetectionLoss(
                num_classes=num_classes,
                strides=raw_model.head.strides,
                box_weight=float(getattr(args, "box_weight", 7.5)),
                cls_weight=float(getattr(args, "cls_weight", 0.5)),
                l1_weight=float(getattr(args, "l1_weight", 0.75)),
                signed_ltrb=raw_model.signed_ltrb,
                cls_loss=str(getattr(args, "cls_loss", "bce")),
                vfl_alpha=float(getattr(args, "vfl_alpha", 0.75)),
                vfl_gamma=float(getattr(args, "vfl_gamma", 2.0)),
                small_p3_conflict=bool(getattr(args, "small_p3_conflict", False)),
                small_box_boost=float(getattr(args, "small_box_boost", 0.0)),
                nwd_weight=float(getattr(args, "nwd_weight", 0.0)),
                tal_alpha=float(getattr(args, "tal_alpha", 0.5)),
                tal_beta=float(getattr(args, "tal_beta", 6.0)),
                multi_label=bool(getattr(args, "multi_label", False)),
            ).to(device)

        class _TeacherRawForward(nn.Module):
            def __init__(self, m: LibreYOLO26) -> None:
                super().__init__()
                self.m = m

            def forward(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
                return self.m.forward_raw(x)

        teacher_model: Optional[LibreYOLO26] = None
        teacher_fwd: Optional[nn.Module] = None
        distill_criterion: Optional[DetectionDistillLoss] = None
        if args.teacher_ckpt and args.distill_weight > 0.0:
            teacher_path = resolve_checkpoint_path(args.teacher_ckpt, is_main=is_main, is_ddp=is_ddp)
            teacher_model, t_meta = load_model_from_checkpoint(teacher_path, device=device, use_ema=True)
            teacher_model.fuse()
            for p in teacher_model.parameters():
                p.requires_grad_(False)
            if use_cl:
                teacher_model = teacher_model.to(memory_format=torch.channels_last)
            teacher_fwd = _TeacherRawForward(teacher_model).eval()
            distill_criterion = DetectionDistillLoss(
                strides=raw_model.head.strides,
                temp=args.distill_temp,
                box_weight=args.distill_box_weight,
                student_signed_ltrb=raw_model.signed_ltrb,
                teacher_signed_ltrb=teacher_model.signed_ltrb,
            ).to(device)
            if is_main:
                print(
                    f"[distill] Loaded frozen teacher {args.teacher_ckpt} "
                    f"(bb={teacher_model.backbone_name}, best_mAP={t_meta.get('best_map', '?')}) | "
                    f"weight={args.distill_weight}, T={args.distill_temp}, box_w={args.distill_box_weight}",
                    flush=True,
                )
        neck_freeze_ep = max(0.0, float(getattr(args, "neck_freeze_epochs", 0.0)))
        neck_warmup_ep = max(0.0, float(getattr(args, "neck_warmup_epochs", 0.0)))
        neck_warmup_start = max(0.0, min(1.0, float(getattr(args, "neck_warmup_start", 0.0))))
        use_neck_schedule = (neck_freeze_ep > 0.0) or (neck_warmup_ep > 0.0)
        lr_head_trunk_mult = float(getattr(args, "lr_head_trunk_mult", -1.0))
        backbone_stage_mults = str(getattr(args, "backbone_stage_mults", "") or "")
        cls_probe_epochs = max(0, int(getattr(args, "cls_probe_epochs", 0)))
        seg_probe_epochs = max(0, int(getattr(args, "seg_probe_epochs", 0))) if is_seg_task else 0
        pose_probe_epochs = max(0, int(getattr(args, "pose_probe_epochs", 0))) if is_pose_task else 0
        obb_probe_epochs = max(0, int(getattr(args, "obb_probe_epochs", 0))) if is_obb_task else 0
        non_cls_trainable_params = [
            p for n, p in raw_model.named_parameters() if p.requires_grad and not n.startswith("head.cls_preds.")
        ]
        non_seg_trainable_params = [
            p for n, p in raw_model.named_parameters() if p.requires_grad and not _is_seg_head_param(n)
        ]
        non_pose_trainable_params = [
            p for n, p in raw_model.named_parameters() if p.requires_grad and not _is_pose_head_param(n)
        ]
        non_obb_trainable_params = [
            p
            for n, p in raw_model.named_parameters()
            if p.requires_grad and not (_is_obb_head_param(n) or n.startswith("head.cls_preds."))
        ]
        criterion_trainable_params = [p for p in criterion.parameters() if p.requires_grad]
        optimizer = build_optimizer(
            raw_model, args.lr, args.lr_backbone_mult, args.weight_decay, fused=not args.no_fused_optim,
            optimizer=args.optimizer, momentum=args.momentum, nesterov=args.nesterov,
            lr_neck_mult=args.lr_neck_mult,
            lr_head_trunk_mult=lr_head_trunk_mult,
            backbone_stage_mults=backbone_stage_mults,
            l2sp_param_ids=set(l2sp_refs.keys()),
            force_split_neck=use_neck_schedule,
            include_cls_in_head_trunk=((is_seg_task or is_pose_task) and not bool(getattr(args, "map_o365_head", False))),
            pretrained_fast_stem=(bool(getattr(args, "init_ckpt", "")) and int(getattr(args, "stem_distill_steps", 0)) == 0),
            extra_adamw_params=criterion_trainable_params,
        )
        if is_main:
            nk_note = f" | lr_neck_mult={args.lr_neck_mult}" if abs(args.lr_neck_mult - 1.0) > 1e-9 else ""
            if lr_head_trunk_mult >= 0.0:
                nk_note += f" | lr_head_trunk_mult={lr_head_trunk_mult}"
            if backbone_stage_mults:
                nk_note += f" | bb_stage_mults={backbone_stage_mults}"
            if l2sp_weight > 0.0:
                nk_note += f" | l2sp={l2sp_weight}"
            if cls_probe_epochs > 0:
                nk_note += f" | cls_probe_ep={cls_probe_epochs}"
            if seg_probe_epochs > 0:
                nk_note += f" | seg_probe_ep={seg_probe_epochs}"
            if pose_probe_epochs > 0:
                nk_note += f" | pose_probe_ep={pose_probe_epochs}"
            if obb_probe_epochs > 0:
                nk_note += f" | obb_probe_ep={obb_probe_epochs}"
            if criterion_trainable_params:
                nk_note += f" | flow_params={sum(p.numel() for p in criterion_trainable_params)}"
            if use_neck_schedule:
                nk_note += f" | neck_sched=hold({neck_warmup_start:.2f}x,{neck_freeze_ep:g}ep)->ramp({neck_warmup_ep:g}ep)"
            print(
                f"[optimizer] {type(optimizer).__name__} | lr={args.lr} | "
                f"lr_backbone_mult={args.lr_backbone_mult}{nk_note} | weight_decay={args.weight_decay}",
                flush=True,
            )
        steps_per_epoch = max(1, (len(train_loader) + grad_accum - 1) // grad_accum)
        sgd_recipe = {
            "epochs": args.epochs,
            "steps_per_epoch": steps_per_epoch,
            "warmup_epochs": args.warmup_epochs,
            "lr": args.lr,
            "lr_backbone_mult": args.lr_backbone_mult,
            "lr_neck_mult": args.lr_neck_mult,
            "lr_head_trunk_mult": lr_head_trunk_mult,
            "neck_freeze_epochs": neck_freeze_ep,
            "neck_warmup_epochs": neck_warmup_ep,
            "neck_warmup_start": neck_warmup_start,
            "weight_decay": args.weight_decay,
            "momentum": args.momentum,
            "nesterov": args.nesterov,
            "close_mosaic": args.close_mosaic,
        }
        base_lrs = [g["lr"] for g in optimizer.param_groups]
        is_backbone_group = [bool(g.get("is_backbone", False)) for g in optimizer.param_groups]
        is_neck_group = [bool(g.get("is_neck", False)) for g in optimizer.param_groups]
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if use_cuda else None

        out_dir = Path(args.output_dir)
        if is_main:
            out_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = out_dir / "metrics.jsonl"

        start_epoch = 1
        best_map = -1.0
        if args.resume:
            resolved_resume = resolve_checkpoint_path(args.resume, is_main=is_main, is_ddp=is_ddp)
            ckpt = torch.load(resolved_resume, map_location=device, weights_only=True)
            saved_optimizer = ckpt.get("optimizer_name", "adamw")  # Older checkpoints all used AdamW.
            if saved_optimizer != args.optimizer:
                raise ValueError(f"Cannot resume {saved_optimizer} checkpoint with {args.optimizer} optimizer")
            if args.optimizer == "sgd":
                saved_recipe = ckpt["sgd_recipe"]
                for key, value in sgd_recipe.items():
                    if saved_recipe.get(key) != value:
                        raise ValueError(
                            f"Cannot resume SGD with changed {key}: "
                            f"checkpoint={saved_recipe.get(key)}, requested={value}"
                        )
            raw_sd = migrate_legacy_p2_state_dict(ckpt["model"], raw_model)
            raw_model.load_state_dict(raw_sd)
            if ckpt.get("criterion_state") and criterion_trainable_params:
                criterion.load_state_dict(ckpt["criterion_state"], strict=False)
            if ema is not None:
                ema_sd = migrate_legacy_p2_state_dict(ckpt["ema_model"], ema.ema)
                ema.ema.load_state_dict(ema_sd)
                ema.updates = int(ckpt.get("ema_updates", 0))
            opt_sd = migrate_legacy_p2_optimizer(ckpt["optimizer"], optimizer)
            optimizer.load_state_dict(opt_sd)
            align_optimizer_state_layout(optimizer)
            saved_freeze = ckpt.get("freeze_backbone_epochs")
            if saved_freeze is not None and int(saved_freeze) != freeze_bb_epochs:
                raise RuntimeError(
                    f"Resume freeze_backbone_epochs mismatch: ckpt={saved_freeze} vs args={freeze_bb_epochs}"
                )
            if scaler is not None and scaler.is_enabled() and ckpt.get("scaler"):
                scaler.load_state_dict(ckpt["scaler"])
            start_epoch = int(ckpt["epoch"]) + 1
            best_map = float(ckpt.get("best_map", -1.0))
            resume_seed = args.seed + start_epoch + rank * 997
            random.seed(resume_seed)
            np.random.seed(resume_seed)
            torch.manual_seed(resume_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(resume_seed)
            if is_main:
                print(
                    f"[resume] Resumed from {args.resume} at epoch {start_epoch} "
                    f"(best_mAP={best_map:.4f}, ema_updates={ema.updates if ema else 0}, seed={resume_seed})",
                    flush=True,
                )

        ddp_model: Optional[DDP] = None
        train_model: nn.Module = raw_model
        if is_ddp:
            # DCC executes eagerly on dynamic positive anchors inside PoseLoss, so disable
            # static_graph when pose_dcc=True to guarantee DDP all-reduces head.dcc every step.
            ddp_static_graph = (grad_accum == 1) and (not raw_model.pose_dcc)
            ddp_model = DDP(
                raw_model,
                device_ids=[local_rank],
                output_device=local_rank,
                gradient_as_bucket_view=True,
                bucket_cap_mb=64,
                broadcast_buffers=False,
                static_graph=ddp_static_graph,
                find_unused_parameters=False,
            )
            if amp_dtype == torch.bfloat16 and not args.no_ddp_bf16_comm:
                from torch.distributed.algorithms.ddp_comm_hooks import default_hooks as ddp_hooks
                ddp_model.register_comm_hook(state=None, hook=ddp_hooks.bf16_compress_hook)
                if is_main:
                    print(
                        f"[ddp] Registered BF16 gradient compression hook "
                        f"(bucket_cap_mb=64, broadcast_buffers=False, static_graph={ddp_static_graph})",
                        flush=True,
                    )
            train_model = ddp_model
        if is_ddp and criterion_trainable_params:
            for p in criterion_trainable_params:
                dist.broadcast(p.data, src=0)
            dist.barrier()
        if args.compile != "none":
            train_model = torch.compile(train_model, mode=args.compile, dynamic=False)
            if not ms_sizes and hasattr(criterion, "enable_compiled_loss"):
                criterion.enable_compiled_loss(args.compile)
            if teacher_fwd is not None:
                teacher_fwd = torch.compile(teacher_fwd, mode=args.compile, dynamic=False)

        total_steps = max(1, args.epochs * steps_per_epoch)
        warmup_steps = max(1, int(args.warmup_epochs * steps_per_epoch))
        global_step = (start_epoch - 1) * steps_per_epoch
        lab_anneal_steps = (
            max(1, int(raw_model.lab_anneal_epochs * steps_per_epoch))
            if (raw_model.strip_lab and raw_model.lab_anneal_epochs > 0)
            else 0
        )
        cur_lab_alpha = (
            max(0.0, 1.0 - float(global_step) / float(lab_anneal_steps))
            if lab_anneal_steps > 0
            else 0.0
        )
        if lab_anneal_steps > 0:
            raw_model.set_lab_anneal_alpha(cur_lab_alpha)
            if ema is not None:
                ema.ema.set_lab_anneal_alpha(cur_lab_alpha)
            if is_main:
                print(
                    f"[lab-anneal] Armed over {raw_model.lab_anneal_epochs} epochs ({lab_anneal_steps} steps) | "
                    f"init_alpha={cur_lab_alpha:.4f}",
                    flush=True,
                )

        hf_syncer = (
            AsyncHFSyncer(args.hf_repo, args.run_name, out_dir / ".hf_stage")
            if (is_main and args.hf_repo)
            else None
        )
        mosaic_closed = False
        no_aug_epochs = max(0, int(getattr(args, "no_aug_epochs", 0)))
        no_aug_disable_hflip = bool(getattr(args, "no_aug_disable_hflip", False))
        close_hsv = max(0, int(getattr(args, "close_hsv", 0)))
        mosaic_stage2_epochs = max(0, int(getattr(args, "mosaic_stage2_epochs", 0)))
        mosaic_stage2_prob = float(getattr(args, "mosaic_stage2_prob", 0.5))
        keep_ms_after_close = bool(getattr(args, "keep_multiscale_after_close", False))
        lr_min_ratio = float(getattr(args, "lr_min_ratio", 0.01))
        lr_schedule = str(getattr(args, "lr_schedule", "cosine") or "cosine").lower()
        wsd_decay_epochs = max(0.0, float(getattr(args, "wsd_decay_epochs", 0.0)))
        if lr_schedule == "wsd" and wsd_decay_epochs > 0.0:
            stable_end_step = max(warmup_steps, int(round(max(0.0, float(args.epochs) - wsd_decay_epochs) * steps_per_epoch)))
            decay_steps = max(1, total_steps - stable_end_step)
            pre_cooldown_epoch = max(1, args.epochs - int(round(wsd_decay_epochs)))
            if is_main:
                print(
                    f"[lr-sched] WSD: warmup={args.warmup_epochs:g}ep ({warmup_steps} steps) -> "
                    f"stable=E{pre_cooldown_epoch} ({stable_end_step} steps) -> "
                    f"cosine decay {wsd_decay_epochs:g}ep ({decay_steps} steps) -> lr_min_ratio={lr_min_ratio:g}",
                    flush=True,
                )
        else:
            stable_end_step = warmup_steps
            decay_steps = max(1, total_steps - warmup_steps)
            pre_cooldown_epoch = 0
        eval_every_steps = max(0, int(getattr(args, "eval_every_steps", 0)))
        save_step_ckpts = bool(getattr(args, "save_step_ckpts", False))
        stop_after_epoch = int(getattr(args, "stop_after_epoch", 0))
        step_metrics_path = out_dir / "step_metrics.jsonl"
        step_ckpts_dir = out_dir / "step_ckpts"
        if is_main and save_step_ckpts:
            step_ckpts_dir.mkdir(parents=True, exist_ok=True)
        for epoch in range(start_epoch, args.epochs + 1):
            in_no_aug = no_aug_epochs > 0 and epoch > args.epochs - no_aug_epochs
            in_close_mosaic = in_no_aug or (args.close_mosaic > 0 and epoch > args.epochs - args.close_mosaic)
            in_mosaic_stage2 = (
                not in_close_mosaic
                and mosaic_stage2_epochs > 0
                and epoch > args.epochs - args.close_mosaic - mosaic_stage2_epochs
            )
            hsv_active = not (in_no_aug or (close_hsv > 0 and epoch > args.epochs - close_hsv))
            hflip_active = not (in_no_aug and no_aug_disable_hflip)
            mosaic_closed = in_close_mosaic
            ms_active_now = bool(ms_sizes) and (not in_no_aug) and (keep_ms_after_close or not in_close_mosaic)

            ds_changed = False
            stage_notes: List[str] = []
            if in_no_aug:
                for attr, target in (
                    ("mosaic_prob", 0.0),
                    ("mixup_prob", 0.0),
                    ("copy_paste_prob", 0.0),
                    ("clean_scale_jitter", 0.0),
                    ("degrees", 0.0),
                ):
                    if hasattr(train_ds, attr) and getattr(train_ds, attr) != target:
                        setattr(train_ds, attr, target)
                        ds_changed = True
                stage_notes.append(f"no_aug(hsv=False, hflip={hflip_active}, clean_jit=0.0, ms=False)")
            elif in_close_mosaic:
                for attr, target in (
                    ("mosaic_prob", 0.0),
                    ("mixup_prob", 0.0),
                    ("copy_paste_prob", 0.0),
                    ("degrees", 0.0),
                ):
                    if hasattr(train_ds, attr) and getattr(train_ds, attr) != target:
                        setattr(train_ds, attr, target)
                        ds_changed = True
                stage_notes.append(
                    f"close_mosaic(clean_jit={getattr(train_ds, 'clean_scale_jitter', 0.0)}, "
                    f"hsv={hsv_active}, hflip={hflip_active}, ms={ms_active_now})"
                )
            elif in_mosaic_stage2:
                for attr, target in (
                    ("mosaic_prob", mosaic_stage2_prob),
                    ("mixup_prob", 0.0),
                    ("copy_paste_prob", 0.0),
                ):
                    if hasattr(train_ds, attr) and getattr(train_ds, attr) != target:
                        setattr(train_ds, attr, target)
                        ds_changed = True
                stage_notes.append(f"mosaic_stage2(mosaic={mosaic_stage2_prob}, mixup=0, cp=0)")

            if hasattr(train_ds, "hsv_aug") and train_ds.hsv_aug != hsv_active:
                train_ds.hsv_aug = hsv_active
                ds_changed = True
            if hasattr(train_ds, "hflip_aug") and train_ds.hflip_aug != hflip_active:
                train_ds.hflip_aug = hflip_active
                ds_changed = True

            if ds_changed:
                if is_main:
                    print(
                        f"[data] Epoch {epoch}: endgame aug switch -> {', '.join(stage_notes) or 'updated'} "
                        f"(rebuilding DataLoader workers)",
                        flush=True,
                    )
                if is_ddp:
                    train_sampler = DistributedSampler(
                        train_ds, num_replicas=world_size, rank=rank,
                        shuffle=True, drop_last=True, seed=args.seed,
                    )
                dl_gen_close = torch.Generator()
                dl_gen_close.manual_seed(args.seed + epoch * 31 + rank * 1009)
                train_loader = _make_dataloader(
                    train_ds, batch=args.batch, shuffle=True, workers=args.workers,
                    pin=use_cuda, prefetch=args.prefetch, drop_last=len(train_ds) >= args.batch,
                    sampler=train_sampler, generator=dl_gen_close, use_forkserver=is_ddp,
                    collate_fn=dl_collate_fn,
                )

            if train_sampler is not None:
                train_sampler.set_epoch(epoch)

            cls_probe_now = cls_probe_epochs > 0 and epoch <= cls_probe_epochs
            seg_probe_now = seg_probe_epochs > 0 and epoch <= seg_probe_epochs
            pose_probe_now = pose_probe_epochs > 0 and epoch <= pose_probe_epochs
            obb_probe_now = obb_probe_epochs > 0 and epoch <= obb_probe_epochs
            backbone_frozen_now = permanent_freeze_bb or (freeze_bb_epochs > 0 and epoch <= freeze_bb_epochs)
            raw_model.backbone.backbone_frozen = (
                backbone_frozen_now or cls_probe_now or seg_probe_now or pose_probe_now or obb_probe_now
            )
            if is_pose_task:
                if pose_probe_now:
                    pose_ramp = 0.0
                elif pose_probe_epochs > 0:
                    ramp_ep = max(1.0, min(2.0, float(args.epochs - pose_probe_epochs)))
                    pose_ramp = min(1.0, float(epoch - pose_probe_epochs) / ramp_ep)
                else:
                    pose_ramp = min(1.0, float(max(0, epoch - 2)) / 2.0)
                criterion.set_pose_tal_weight(target_pose_tal_w * pose_ramp)
                criterion.set_cls_oks_weight(target_pose_cls_oks_w * pose_ramp)
                if raw_model.pose_dcc:
                    sw_frac = float(getattr(args, "pose_proxy_switch_frac", 0.40))
                    sw_ep = (
                        max(pose_probe_epochs + 2, int(round(sw_frac * float(args.epochs))))
                        if sw_frac > 0.0
                        else (args.epochs + 1)
                    )
                    proxy_cc_now = epoch >= sw_ep
                    criterion.set_proxy_target_cc(proxy_cc_now)
                    if is_main and epoch == sw_ep:
                        print(
                            f"[pose-dcc] Epoch {epoch}: enabling RTMO proxy_target_cc distillation (DCC -> proxy)",
                            flush=True,
                        )
            if is_main and cls_probe_epochs > 0:
                if epoch == start_epoch and cls_probe_now:
                    print(f"[lp-ft] Probing head.cls_preds ONLY through epoch {cls_probe_epochs}/{args.epochs} (backbone/neck/trunk frozen + eval BN)", flush=True)
                elif epoch == cls_probe_epochs + 1:
                    print(f"[lp-ft] Epoch {epoch}: unfreezing full detector with 1-epoch linear ramp", flush=True)
            if is_main and seg_probe_epochs > 0:
                if epoch == start_epoch and seg_probe_now:
                    print(f"[seg-lp-ft] Probing seg branches ONLY through epoch {seg_probe_epochs}/{args.epochs} (pretrained detector frozen + eval BN, seg BN train)", flush=True)
                elif epoch == seg_probe_epochs + 1:
                    print(f"[seg-lp-ft] Epoch {epoch}: unfreezing pretrained detector with 1-epoch linear ramp", flush=True)
            if is_main and pose_probe_epochs > 0:
                if epoch == start_epoch and pose_probe_now:
                    print(f"[pose-lp-ft] Probing pose branches ONLY through epoch {pose_probe_epochs}/{args.epochs} (pretrained detector frozen + eval BN, pose BN train)", flush=True)
                elif epoch == pose_probe_epochs + 1:
                    print(f"[pose-lp-ft] Epoch {epoch}: unfreezing pretrained detector with 1-epoch linear ramp", flush=True)
            if is_main and obb_probe_epochs > 0:
                if epoch == start_epoch and obb_probe_now:
                    print(f"[obb-lp-ft] Probing OBB angle+cls branches ONLY through epoch {obb_probe_epochs}/{args.epochs} (pretrained Det trunk frozen + eval BN, angle BN train)", flush=True)
                elif epoch == obb_probe_epochs + 1:
                    print(f"[obb-lp-ft] Epoch {epoch}: unfreezing pretrained Det trunk with 1-epoch linear ramp", flush=True)
            if is_main and freeze_bb_epochs > 0 and not permanent_freeze_bb:
                if epoch == start_epoch and backbone_frozen_now:
                    print(
                        f"[freeze] Backbone frozen (params + BN) through epoch {freeze_bb_epochs}/{args.epochs}; "
                        f"will unfreeze at epoch {freeze_bb_epochs + 1} with lr_backbone_mult={args.lr_backbone_mult}",
                        flush=True,
                    )
                elif epoch == freeze_bb_epochs + 1:
                    print(
                        f"[freeze] Epoch {epoch}: unfreezing backbone (BN -> train, 1-epoch LR ramp to "
                        f"lr_backbone_mult={args.lr_backbone_mult})",
                        flush=True,
                    )

            train_model.train()
            if cls_probe_now:
                raw_model.backbone.eval()
                raw_model.neck.eval()
                for m_name, m_mod in raw_model.head.named_modules():
                    if isinstance(m_mod, nn.BatchNorm2d):
                        m_mod.eval()
            elif seg_probe_now:
                raw_model.backbone.eval()
                raw_model.neck.eval()
                for m_name, m_mod in raw_model.head.named_modules():
                    if isinstance(m_mod, nn.BatchNorm2d) and not _is_seg_head_param(f"head.{m_name}"):
                        m_mod.eval()
            elif pose_probe_now:
                raw_model.backbone.eval()
                raw_model.neck.eval()
                for m_name, m_mod in raw_model.head.named_modules():
                    if isinstance(m_mod, nn.BatchNorm2d) and not _is_pose_head_param(f"head.{m_name}"):
                        m_mod.eval()
            elif obb_probe_now:
                raw_model.backbone.eval()
                raw_model.neck.eval()
                for m_name, m_mod in raw_model.head.named_modules():
                    if isinstance(m_mod, nn.BatchNorm2d) and not _is_obb_head_param(f"head.{m_name}"):
                        m_mod.eval()
            t_ep = time.perf_counter()
            acc_loss = torch.zeros(10, device=device, dtype=torch.float32)  # [total, box, cls, l1, seg/kpt, kd_cls, kd_box, kobj, uncert, oks_iou]
            n_imgs = 0
            n_loader = len(train_loader)
            rem_tail = n_loader % grad_accum
            opt_step_in_epoch = 0
            step_log_interval = 100 if (is_main and n_loader >= 500) else 0
            prev_log_loss = torch.zeros(4, device=device, dtype=torch.float32)
            prev_log_t = t_ep
            prev_log_imgs = 0
            prev_log_step = 0
            steps_log_path = out_dir / "steps.jsonl"
            optimizer.zero_grad(set_to_none=True)

            for step, batch in enumerate(train_loader, start=1):
                gt_kpts_b = None
                gt_areas_b = None
                gt_masks_b = None
                gt_roi_b = None
                if is_pose_task:
                    imgs, gt_boxes, gt_labels, gt_mask, gt_kpts_b, gt_areas_b, _ = batch
                elif len(batch) == 7:
                    imgs, gt_boxes, gt_labels, gt_mask, gt_masks_b, gt_roi_b, _ = batch
                elif len(batch) == 6:
                    imgs, gt_boxes, gt_labels, gt_mask, gt_masks_b, _ = batch
                else:
                    imgs, gt_boxes, gt_labels, gt_mask, _ = batch
                if args.compile == "reduce-overhead" and hasattr(torch, "compiler") and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                    torch.compiler.cudagraph_mark_step_begin()

                if is_pose_task:
                    assert gt_kpts_b is not None and gt_areas_b is not None
                    imgs, gt_boxes, gt_labels, gt_mask, gt_kpts_b, gt_areas_b = gpu_prepare_pose_batch(
                        imgs, gt_boxes, gt_labels, gt_mask, gt_kpts_b, gt_areas_b, device, args.imgsz,
                        augment=(gpu_aug and args.dataset != "synthetic"), channels_last=use_cl,
                        hsv_aug=hsv_active, hflip_aug=hflip_active,
                    )
                elif is_obb_task:
                    imgs, gt_boxes, gt_labels, gt_mask = gpu_prepare_obb_batch(
                        imgs, gt_boxes, gt_labels, gt_mask, device, channels_last=use_cl,
                    )
                elif gt_roi_b is not None:
                    imgs, gt_boxes, gt_labels, gt_mask, gt_masks_b, gt_roi_b = gpu_prepare_batch(
                        imgs, gt_boxes, gt_labels, gt_mask, device, args.imgsz,
                        augment=(gpu_aug and args.dataset != "synthetic"), channels_last=use_cl,
                        gt_masks=gt_masks_b, gt_roi_masks=gt_roi_b, hsv_aug=hsv_active, hflip_aug=hflip_active,
                    )
                elif gt_masks_b is not None:
                    imgs, gt_boxes, gt_labels, gt_mask, gt_masks_b = gpu_prepare_batch(
                        imgs, gt_boxes, gt_labels, gt_mask, device, args.imgsz,
                        augment=(gpu_aug and args.dataset != "synthetic"), channels_last=use_cl,
                        gt_masks=gt_masks_b, hsv_aug=hsv_active, hflip_aug=hflip_active,
                    )
                else:
                    imgs, gt_boxes, gt_labels, gt_mask = gpu_prepare_batch(
                        imgs, gt_boxes, gt_labels, gt_mask, device, args.imgsz,
                        augment=(gpu_aug and args.dataset != "synthetic"), channels_last=use_cl,
                        hsv_aug=hsv_active, hflip_aug=hflip_active,
                    )

                if ms_active_now:
                    ms_rng = random.Random(args.seed + epoch * 100003 + ((step - 1) // grad_accum))
                    cur_sz = ms_rng.choice(ms_sizes)
                    if cur_sz != args.imgsz:
                        ms_ratio = float(cur_sz) / float(args.imgsz)
                        imgs = F.interpolate(imgs, size=(cur_sz, cur_sz), mode="bilinear", align_corners=False)
                        if use_cl:
                            imgs = imgs.to(memory_format=torch.channels_last)
                        if is_obb_task:
                            gt_boxes = gt_boxes.clone()
                            gt_boxes[..., :4] = gt_boxes[..., :4] * ms_ratio
                        else:
                            gt_boxes = gt_boxes * ms_ratio
                        if is_pose_task and gt_kpts_b is not None and gt_areas_b is not None:
                            gt_kpts_b = gt_kpts_b.clone()
                            gt_kpts_b[..., :2] = gt_kpts_b[..., :2] * ms_ratio
                            gt_areas_b = gt_areas_b * (ms_ratio * ms_ratio)

                is_step_boundary = (step % grad_accum == 0) or (step == n_loader)
                sync_ctx = (
                    ddp_model.no_sync()
                    if (ddp_model is not None and grad_accum > 1 and not is_step_boundary)
                    else contextlib.nullcontext()
                )
                with sync_ctx:
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                        preds = train_model(imgs)
                        l_kobj = l_uncert = l_oks_iou = None
                        if is_seg_task:
                            assert gt_masks_b is not None
                            loss, (l_tot, l_box, l_cls, l_l1, l_seg) = criterion(
                                preds, gt_boxes, gt_labels, gt_mask, gt_masks_b, gt_roi_b
                            )
                        elif is_pose_task:
                            assert gt_kpts_b is not None and gt_areas_b is not None
                            loss, (l_tot, l_box, l_cls, l_l1, l_seg, l_kobj, l_uncert, l_oks_iou) = criterion(
                                preds, gt_boxes, gt_labels, gt_mask, gt_kpts_b, gt_areas_b
                            )
                        elif is_obb_task:
                            loss, (l_tot, l_box, l_cls, l_l1) = criterion(preds, gt_boxes, gt_labels, gt_mask)
                            l_seg = l_tot.new_zeros(())
                        else:
                            loss, (l_tot, l_box, l_cls, l_l1) = criterion(preds, gt_boxes, gt_labels, gt_mask)
                            l_seg = l_tot.new_zeros(())
                        if teacher_fwd is not None and distill_criterion is not None and not seg_probe_now and not pose_probe_now and not obb_probe_now:
                            with torch.no_grad():
                                t_preds = teacher_fwd(imgs)
                            kd_loss = distill_criterion(preds[:2] if (is_seg_task or is_pose_task or is_obb_task) else preds, t_preds)
                            loss = loss + args.distill_weight * kd_loss
                            l_tot = loss.detach()

                    accum_denom = rem_tail if (rem_tail > 0 and step > n_loader - rem_tail) else grad_accum
                    scaled_loss = loss / float(accum_denom) if accum_denom > 1 else loss

                    if scaler is not None and scaler.is_enabled():
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()

                if is_step_boundary:
                    global_step += 1
                    if global_step <= warmup_steps:
                        lr_scale = global_step / float(warmup_steps)
                    elif lr_schedule == "wsd" and wsd_decay_epochs > 0.0:
                        if global_step <= stable_end_step:
                            lr_scale = 1.0
                        else:
                            progress = (global_step - stable_end_step) / float(decay_steps)
                            lr_scale = lr_min_ratio + 0.5 * (1.0 - lr_min_ratio) * (1.0 + math.cos(math.pi * min(1.0, progress)))
                    else:
                        progress = (global_step - warmup_steps) / max(1.0, float(total_steps - warmup_steps))
                        lr_scale = lr_min_ratio + 0.5 * (1.0 - lr_min_ratio) * (1.0 + math.cos(math.pi * min(1.0, progress)))
                    if backbone_frozen_now:
                        bb_scale = 0.0
                    elif freeze_bb_epochs > 0 and not permanent_freeze_bb:
                        freeze_steps = freeze_bb_epochs * steps_per_epoch
                        bb_scale = min(
                            1.0,
                            max(
                                1.0 / float(steps_per_epoch),
                                float(global_step - freeze_steps) / float(steps_per_epoch),
                            ),
                        )
                    else:
                        bb_scale = 1.0
                    if use_neck_schedule:
                        nk_freeze_steps = neck_freeze_ep * float(steps_per_epoch)
                        nk_ramp_steps = neck_warmup_ep * float(steps_per_epoch)
                        if float(global_step) <= nk_freeze_steps:
                            nk_scale = neck_warmup_start
                        elif nk_ramp_steps > 0.0:
                            t_nk = min(1.0, max(0.0, (float(global_step) - nk_freeze_steps) / nk_ramp_steps))
                            nk_scale = neck_warmup_start + (1.0 - neck_warmup_start) * t_nk
                        else:
                            nk_scale = 1.0
                    else:
                        nk_scale = 1.0
                    if cls_probe_now:
                        non_cls_scale = 0.0
                    elif cls_probe_epochs > 0:
                        probe_steps = cls_probe_epochs * steps_per_epoch
                        non_cls_scale = min(
                            1.0,
                            max(1.0 / float(steps_per_epoch), float(global_step - probe_steps) / float(steps_per_epoch)),
                        )
                    else:
                        non_cls_scale = 1.0
                    if seg_probe_now:
                        non_seg_scale = 0.0
                    elif seg_probe_epochs > 0:
                        seg_probe_steps = seg_probe_epochs * steps_per_epoch
                        non_seg_scale = min(
                            1.0,
                            max(1.0 / float(steps_per_epoch), float(global_step - seg_probe_steps) / float(steps_per_epoch)),
                        )
                    else:
                        non_seg_scale = 1.0
                    if pose_probe_now:
                        non_pose_scale = 0.0
                    elif pose_probe_epochs > 0:
                        pose_probe_steps = pose_probe_epochs * steps_per_epoch
                        non_pose_scale = min(
                            1.0,
                            max(1.0 / float(steps_per_epoch), float(global_step - pose_probe_steps) / float(steps_per_epoch)),
                        )
                    else:
                        non_pose_scale = 1.0
                    if obb_probe_now:
                        non_obb_scale = 0.0
                    elif obb_probe_epochs > 0:
                        obb_probe_steps = obb_probe_epochs * steps_per_epoch
                        non_obb_scale = min(
                            1.0,
                            max(1.0 / float(steps_per_epoch), float(global_step - obb_probe_steps) / float(steps_per_epoch)),
                        )
                    else:
                        non_obb_scale = 1.0
                    set_lr_scale(
                        optimizer,
                        base_lrs,
                        lr_scale,
                        is_backbone_group=is_backbone_group,
                        backbone_scale=bb_scale,
                        is_neck_group=is_neck_group,
                        neck_scale=nk_scale,
                        non_cls_scale=non_cls_scale,
                        non_seg_scale=non_seg_scale,
                        non_pose_scale=non_pose_scale,
                        non_obb_scale=non_obb_scale,
                    )

                    if cls_probe_now:
                        for p in non_cls_trainable_params:
                            p.grad = None
                    elif seg_probe_now:
                        for p in non_seg_trainable_params:
                            p.grad = None
                    elif pose_probe_now:
                        for p in non_pose_trainable_params:
                            p.grad = None
                    elif obb_probe_now:
                        for p in non_obb_trainable_params:
                            p.grad = None
                    elif backbone_frozen_now and not permanent_freeze_bb:
                        for p in backbone_trainable_params:
                            p.grad = None

                    if is_ddp and criterion_trainable_params:
                        for p in criterion_trainable_params:
                            if p.grad is not None:
                                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

                    clip_params = (
                        list(raw_model.parameters()) + criterion_trainable_params
                        if criterion_trainable_params
                        else raw_model.parameters()
                    )
                    if scaler is not None and scaler.is_enabled():
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(clip_params, max_norm=10.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(clip_params, max_norm=10.0)
                        optimizer.step()

                    if l2sp_refs and not cls_probe_now and not seg_probe_now and not pose_probe_now and not obb_probe_now:
                        with torch.no_grad():
                            for grp in optimizer.param_groups:
                                g_lr = float(grp.get("lr", 0.0))
                                if g_lr <= 0.0:
                                    continue
                                step_a = g_lr * l2sp_weight
                                for p in grp["params"]:
                                    ref = l2sp_refs.get(id(p))
                                    if ref is not None:
                                        p.add_(ref - p, alpha=step_a)

                    optimizer.zero_grad(set_to_none=True)
                    if lab_anneal_steps > 0:
                        cur_lab_alpha = max(0.0, 1.0 - float(global_step) / float(lab_anneal_steps))
                        raw_model.set_lab_anneal_alpha(cur_lab_alpha)
                    if ema is not None:
                        ema.update(raw_model)
                    opt_step_in_epoch += 1
                    if (
                        eval_every_steps > 0
                        and mosaic_closed
                        and opt_step_in_epoch % eval_every_steps == 0
                        and step < n_loader
                    ):
                        if is_ddp:
                            dist.barrier()
                        if is_main:
                            eval_model_s = ema.ema if (args.eval_ema and ema is not None) else raw_model
                            sm = evaluate_model(
                                eval_model_s, val_loader, device, amp_dtype,
                                coco_ann_json=coco_val_json,
                                iou_thresh=args.eval_iou_thresh,
                                channels_last=use_cl,
                                eval_max_masks=int(getattr(args, "eval_max_masks", 300)),
                                mask_iou_alpha=float(getattr(args, "mask_iou_alpha", 0.35)),
                                pose_oks_alpha=float(getattr(args, "pose_oks_alpha", 0.35)),
                                obb_iou_alpha=float(getattr(args, "obb_iou_alpha", 0.0)),
                                eval_max_det=int(getattr(args, "eval_max_det", 1000)),
                            )
                            frac_ep = (epoch - 1) + (float(opt_step_in_epoch) / float(max(1, steps_per_epoch)))
                            is_step_best = sm['mAP50_95'] >= best_map
                            if is_step_best:
                                best_map = sm['mAP50_95']
                            print(
                                f"[step-eval] Ep {epoch:03d} step {opt_step_in_epoch:04d}/{steps_per_epoch} "
                                f"(frac_ep={frac_ep:.3f}) | lr={optimizer.param_groups[0]['lr']:.2e} | "
                                f"mAP50={sm['mAP50']:.4f} mAP50:95={sm['mAP50_95']:.4f} "
                                f"(APs={sm.get('APs', 0.0):.4f} APm={sm.get('APm', 0.0):.4f} APl={sm.get('APl', 0.0):.4f})"
                                f"{' *BEST*' if is_step_best else ''}",
                                flush=True,
                            )
                            with step_metrics_path.open('a') as sf:
                                sf.write(json.dumps({
                                    'epoch': epoch, 'opt_step': opt_step_in_epoch,
                                    'global_step': global_step, 'frac_epoch': round(frac_ep, 4),
                                    'lr': optimizer.param_groups[0]['lr'], **sm,
                                }) + '\n')
                            if save_step_ckpts or is_step_best:
                                step_payload = {
                                    'epoch': epoch, 'opt_step': opt_step_in_epoch, 'frac_epoch': frac_ep,
                                    'task': raw_model.task, 'num_masks': raw_model.num_masks,
                                    'proto_fusion': raw_model.proto_fusion, 'proto_ch': raw_model.proto_ch,
                                    'proto_block': raw_model.proto_block, 'mask_ch': raw_model.mask_ch,
                                    'mask_tower_type': raw_model.mask_tower_type,
                                    'box_to_mask': raw_model.box_to_mask, 'sem_aux': raw_model.sem_aux,
                                    'mask_iou': raw_model.mask_iou, 'mask_iou_alpha': float(getattr(args, 'mask_iou_alpha', 0.35)),
                                    'num_keypoints': raw_model.num_keypoints, 'kpt_ch': raw_model.kpt_ch,
                                    'kpt_blocks': raw_model.kpt_blocks,
                                    'kpt_tower_type': raw_model.kpt_tower_type, 'box_to_kpt': raw_model.box_to_kpt,
                                    'pose_oks_iou': raw_model.pose_oks_iou, 'pose_oks_alpha': float(getattr(args, 'pose_oks_alpha', 0.35)),
                                    'pose_uncert_loss': raw_model.pose_uncert_loss,
                                    'pose_p45_only': raw_model.pose_p45_only,
                                    'pose_dcc': raw_model.pose_dcc,
                                    'pose_dcc_in_ch': raw_model.pose_dcc_in_ch,
                                    'pose_dcc_feat_ch': raw_model.pose_dcc_feat_ch,
                                    'pose_dcc_bins': list(raw_model.pose_dcc_bins),
                                    'pose_hm_aux': raw_model.pose_hm_aux,
                                    'obb_angle_ch': raw_model.obb_angle_ch,
                                    'obb_angle_tower_type': raw_model.obb_angle_tower_type,
                                    'box_to_angle': raw_model.box_to_angle,
                                    'obb_iou': raw_model.obb_iou,
                                    'obb_iou_alpha': float(getattr(args, 'obb_iou_alpha', 0.0)),
                                    'size': args.size, 'backbone': raw_model.backbone_name,
                                    'fast_stem': raw_model.fast_stem,
                                    'fast_stem_act': raw_model.fast_stem_act,
                                    'fast_stem_mid_ch': raw_model.fast_stem_mid_ch,
                                    'fast_stem_refine': raw_model.fast_stem_refine,
                                    'backbone_trim_s2': raw_model.backbone_trim_s2,
                                    'p2_fusion': raw_model.p2_fusion, 'head_type': args.head_type,
                                    'head_act': raw_model.head_act, 'dense_p45_cls': raw_model.dense_p45_cls,
                                    'head_cls_widths': list(raw_model.head_cls_widths) if raw_model.head_cls_widths is not None else None,
                                    'head_box_widths': list(raw_model.head_box_widths) if raw_model.head_box_widths is not None else None,
                                    'head_p3_dw_k': raw_model.head_p3_dw_k,
                                    'p2_bridge': raw_model.p2_bridge,
                                    'dense_p45': raw_model.dense_p45, 'pan5_hidden': raw_model.pan5_hidden,
                                    'neck_type': raw_model.neck_type, 'neck_act': raw_model.neck_act,
                                    'neck_depth': raw_model.neck_depth,
                                    'neck_stage_depths': list(raw_model.neck_stage_depths) if raw_model.neck_stage_depths is not None else None,
                                    'neck_channels': list(raw_model.neck_channels),
                                    'csp_shortcut': raw_model.csp_shortcut,
                                    'neck_up4_mode': raw_model.neck_up4_mode,
                                    'p5_context': raw_model.p5_context, 'neck_down': raw_model.neck_down,
                                    'sppf_shortcut': raw_model.sppf_shortcut, 'pan_p5_context': raw_model.pan_p5_context,
                                    'p4_context': raw_model.p4_context, 'pan_p4_context': raw_model.pan_p4_context,
                                    'p4_attn_depth': raw_model.p4_attn_depth, 'p5_attn_depth': raw_model.p5_attn_depth,
                                    'neck_hypergraph': raw_model.neck_hypergraph,
                                    'signed_ltrb': raw_model.signed_ltrb,
                                    'strip_lab': raw_model.strip_lab, 'run_name': args.run_name,
                                    'normalize_input': raw_model.normalize_input, 'drop_path_rate': raw_model.drop_path_rate,
                                    'eval_iou_thresh': args.eval_iou_thresh, 'num_classes': num_classes,
                                    'model': raw_model.state_dict(),
                                    'ema_model': ema.ema.state_dict() if ema is not None else raw_model.state_dict(),
                                    'ema_updates': ema.updates if ema is not None else 0,
                                    'best_map': best_map, 'metrics': sm,
                                }
                                if save_step_ckpts:
                                    sp = step_ckpts_dir / f'ep{epoch:03d}_step{opt_step_in_epoch:04d}.pt'
                                    torch.save(step_payload, sp)
                                if is_step_best:
                                    bp_tmp = out_dir / 'best.pt.tmp'
                                    torch.save(step_payload, bp_tmp)
                                    os.replace(bp_tmp, out_dir / 'best.pt')
                            train_model.train()
                        if is_ddp:
                            dist.barrier()

                acc_loss[0] += l_tot
                acc_loss[1] += l_box
                acc_loss[2] += l_cls
                acc_loss[3] += l_l1
                acc_loss[4] += l_seg
                if is_pose_task and l_kobj is not None and l_uncert is not None and l_oks_iou is not None:
                    acc_loss[7] += l_kobj
                    acc_loss[8] += l_uncert
                    acc_loss[9] += l_oks_iou
                if distill_criterion is not None and distill_criterion.last_kd_cls is not None and not seg_probe_now and not pose_probe_now:
                    acc_loss[5] += distill_criterion.last_kd_cls
                    acc_loss[6] += distill_criterion.last_kd_box
                n_imgs += imgs.shape[0]

                if step_log_interval > 0 and (step % step_log_interval == 0 or step == 25):
                    now_t = time.perf_counter()
                    d_steps = max(1, step - prev_log_step)
                    win_vals = ((acc_loss[:4] - prev_log_loss) / float(d_steps)).detach().cpu().tolist()
                    win_ips = ((n_imgs - prev_log_imgs) * world_size) / max(now_t - prev_log_t, 1e-6)
                    cur_lr = float(optimizer.param_groups[0]["lr"])
                    frac_ep = float(epoch - 1) + float(step) / float(max(1, n_loader))
                    rec = {
                        "t": round(now_t, 2),
                        "epoch": epoch,
                        "step": step,
                        "steps_per_epoch": n_loader,
                        "global_step": global_step,
                        "frac_epoch": round(frac_ep, 4),
                        "loss": round(win_vals[0], 4),
                        "box": round(win_vals[1], 4),
                        "cls": round(win_vals[2], 4),
                        "l1": round(win_vals[3], 4),
                        "lr": cur_lr,
                        "img_per_sec": round(win_ips, 1),
                    }
                    with open(steps_log_path, "a", encoding="utf-8") as sf:
                        sf.write(json.dumps(rec) + "\n")
                    print(
                        f"[step] E{epoch:02d}/{args.epochs:02d} {step:5d}/{n_loader} ({100.0*step/n_loader:4.1f}%) | "
                        f"loss={win_vals[0]:.4f} (box={win_vals[1]:.4f} cls={win_vals[2]:.4f} l1={win_vals[3]:.4f}) | "
                        f"lr={cur_lr:.2e} | {win_ips:.0f} img/s",
                        flush=True,
                    )
                    prev_log_loss.copy_(acc_loss[:4])
                    prev_log_t = now_t
                    prev_log_imgs = n_imgs
                    prev_log_step = step

            if use_cuda:
                torch.cuda.synchronize()
            if is_ddp:
                dist.all_reduce(acc_loss, op=dist.ReduceOp.SUM)
                acc_loss /= float(world_size)
            dt = time.perf_counter() - t_ep
            t_post = time.perf_counter()
            n_steps = max(1, len(train_loader))
            vals = (acc_loss / n_steps).cpu().tolist()
            avg = {"loss": vals[0], "box": vals[1], "cls": vals[2], "l1": vals[3]}
            if is_seg_task:
                avg["seg"] = vals[4]
            elif is_pose_task:
                avg["kpt"] = vals[4]
                avg["kobj"] = vals[7]
                avg["unc"] = vals[8]
                avg["oks_iou"] = vals[9]
            if teacher_model is not None and distill_criterion is not None:
                avg["kd_cls"] = vals[5]
                avg["kd_box"] = vals[6]
            if lab_anneal_steps > 0:
                avg["lab_alpha"] = round(cur_lab_alpha, 4)
            if not math.isfinite(avg["loss"]):
                raise RuntimeError(f"Non-finite loss detected in epoch {epoch}: {avg}")

            ips = (n_imgs * world_size) / max(dt, 1e-6)
            vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if use_cuda else 0.0

            if is_ddp:
                dist.barrier()

            if is_main:
                eval_metrics: Dict[str, float] = {}
                in_mosaic_off = args.close_mosaic > 0 and epoch > args.epochs - args.close_mosaic
                if (
                    epoch == 1
                    or epoch % args.eval_interval == 0
                    or epoch == args.epochs
                    or (pre_cooldown_epoch > 0 and epoch == pre_cooldown_epoch)
                    or (args.eval_every_mosaic_off and in_mosaic_off)
                ):
                    eval_model = ema.ema if (args.eval_ema and ema is not None) else raw_model
                    eval_metrics = evaluate_model(
                        eval_model, val_loader, device, amp_dtype,
                        coco_ann_json=coco_val_json,
                        iou_thresh=args.eval_iou_thresh,
                        channels_last=use_cl,
                        eval_max_masks=int(getattr(args, "eval_max_masks", 300)),
                        mask_iou_alpha=float(getattr(args, "mask_iou_alpha", 0.35)),
                        pose_oks_alpha=float(getattr(args, "pose_oks_alpha", 0.35)),
                        obb_iou_alpha=float(getattr(args, "obb_iou_alpha", 0.0)),
                        eval_max_det=int(getattr(args, "eval_max_det", 1000)),
                    )
                    if epoch == args.epochs and args.precise_bn > 0:
                        print(
                            f"[eval] Pre-precise_bn: mAP50={eval_metrics['mAP50']:.4f} "
                            f"mAP50:95={eval_metrics['mAP50_95']:.4f} "
                            f"(APs={eval_metrics.get('APs', 0.0):.4f} "
                            f"APm={eval_metrics.get('APm', 0.0):.4f} "
                            f"APl={eval_metrics.get('APl', 0.0):.4f})",
                            flush=True,
                        )
                        saved_bn = {
                            k: v.detach().clone()
                            for k, v in eval_model.state_dict().items()
                            if "running_mean" in k or "running_var" in k or "num_batches_tracked" in k
                        }
                        if backbone_frozen_now:
                            excluded = ("backbone.",)
                        elif raw_model.backbone.freeze_stem:
                            excluded = ("backbone.net.stem",)
                        else:
                            excluded = ()
                        compute_precise_bn_stats(
                            eval_model, train_loader, args.precise_bn, device,
                            amp_dtype=amp_dtype, channels_last=use_cl, excluded_prefixes=excluded,
                        )
                        post_metrics = evaluate_model(
                            eval_model, val_loader, device, amp_dtype,
                            coco_ann_json=coco_val_json,
                            iou_thresh=args.eval_iou_thresh,
                            channels_last=use_cl,
                            eval_max_masks=int(getattr(args, "eval_max_masks", 300)),
                            mask_iou_alpha=float(getattr(args, "mask_iou_alpha", 0.35)),
                            pose_oks_alpha=float(getattr(args, "pose_oks_alpha", 0.35)),
                            obb_iou_alpha=float(getattr(args, "obb_iou_alpha", 0.0)),
                            eval_max_det=int(getattr(args, "eval_max_det", 1000)),
                        )
                        print(
                            f"[eval] Post-precise_bn: mAP50={post_metrics['mAP50']:.4f} "
                            f"mAP50:95={post_metrics['mAP50_95']:.4f} "
                            f"(APs={post_metrics.get('APs', 0.0):.4f} "
                            f"APm={post_metrics.get('APm', 0.0):.4f} "
                            f"APl={post_metrics.get('APl', 0.0):.4f})",
                            flush=True,
                        )
                        if post_metrics["mAP50_95"] >= eval_metrics["mAP50_95"]:
                            eval_metrics = post_metrics
                        else:
                            print("[eval] Post-precise_bn degraded mAP50:95; restoring pre-precise_bn BN buffers", flush=True)
                            eval_model.load_state_dict(saved_bn, strict=False)

                kd_str = (
                    f" kd_cls={avg['kd_cls']:.3f} kd_box={avg['kd_box']:.3f}"
                    if "kd_cls" in avg
                    else ""
                )
                lab_str = f" | lab_a={cur_lab_alpha:.2f}" if lab_anneal_steps > 0 else ""
                bb_lr_str = ""
                if freeze_bb_epochs > 0:
                    if backbone_frozen_now:
                        bb_lr_str = " bb=FROZEN"
                    else:
                        bb_lrs = [
                            g["lr"]
                            for g, is_bb in zip(optimizer.param_groups, is_backbone_group)
                            if is_bb
                        ]
                        bb_lr_str = f" bb_lr={bb_lrs[0]:.2e}" if bb_lrs else " bb=FROZEN"
                seg_str = f" seg={avg['seg']:.3f}" if "seg" in avg else ""
                pose_str = (
                    f" kpt={avg['kpt']:.3f} kobj={avg['kobj']:.3f} unc={avg['unc']:.3f} oks={avg['oks_iou']:.3f}"
                    if "kpt" in avg
                    else ""
                )
                msg = (
                    f"Epoch {epoch:03d}/{args.epochs:03d} | "
                    f"loss={avg['loss']:.3f} (box={avg['box']:.3f} cls={avg['cls']:.3f} l1={avg['l1']:.3f}{seg_str}{pose_str}{kd_str}) | "
                    f"lr={max(g['lr'] for g in optimizer.param_groups) if (pose_probe_now or obb_probe_now) else optimizer.param_groups[0]['lr']:.2e}{bb_lr_str}{lab_str} | {ips:.1f} img/s | {dt:.1f}s"
                )
                if use_cuda:
                    msg += f" | vram={vram_gb:.2f}GB"
                if eval_metrics:
                    lbl_m = "mask_mAP" if is_seg_task else ("kpt_mAP" if is_pose_task else ("obb_mAP" if is_obb_task else "mAP"))
                    msg += f" | {lbl_m}50={eval_metrics['mAP50']:.4f} {lbl_m}50:95={eval_metrics['mAP50_95']:.4f}"
                    if "box_mAP50_95" in eval_metrics:
                        msg += f" [box={eval_metrics['box_mAP50_95']:.4f}]"
                    if "mAP50_95_top100" in eval_metrics:
                        msg += f" [top100={eval_metrics['mAP50_95_top100']:.4f}]"
                    if "APs" in eval_metrics:
                        msg += (
                            f" (APs={eval_metrics['APs']:.4f} "
                            f"APm={eval_metrics['APm']:.4f} "
                            f"APl={eval_metrics['APl']:.4f})"
                        )
                    elif "APm" in eval_metrics:
                        msg += (
                            f" (APm={eval_metrics['APm']:.4f} "
                            f"APl={eval_metrics['APl']:.4f})"
                        )
                print(msg, flush=True)

                eval_s = time.perf_counter() - t_post
                wall_s = time.perf_counter() - t_ep
                record = {
                    "epoch": epoch,
                    **avg,
                    "img_per_sec": round(ips, 2),
                    "train_s": round(dt, 2),
                    "eval_s": round(eval_s, 2),
                    "wall_s": round(wall_s, 2),
                    "gpu_util_eff": round(dt / max(wall_s, 1e-6), 4),
                    **eval_metrics,
                }
                with metrics_path.open("a") as f:
                    f.write(json.dumps(record) + "\n")

                ckpt_payload = {
                    "epoch": epoch,
                    "task": raw_model.task,
                    "num_masks": raw_model.num_masks,
                    "proto_fusion": raw_model.proto_fusion,
                    "proto_ch": raw_model.proto_ch,
                    "proto_block": raw_model.proto_block,
                    "mask_ch": raw_model.mask_ch,
                    "mask_tower_type": raw_model.mask_tower_type,
                    "box_to_mask": raw_model.box_to_mask,
                    "sem_aux": raw_model.sem_aux,
                    "mask_iou": raw_model.mask_iou,
                    "mask_iou_alpha": float(getattr(args, "mask_iou_alpha", 0.35)),
                    "num_keypoints": raw_model.num_keypoints,
                    "kpt_ch": raw_model.kpt_ch,
                    "kpt_blocks": raw_model.kpt_blocks,
                    "kpt_tower_type": raw_model.kpt_tower_type,
                    "box_to_kpt": raw_model.box_to_kpt,
                    "pose_oks_iou": raw_model.pose_oks_iou,
                    "pose_oks_alpha": float(getattr(args, "pose_oks_alpha", 0.35)),
                    "pose_uncert_loss": raw_model.pose_uncert_loss,
                    "pose_p45_only": raw_model.pose_p45_only,
                    "pose_dcc": raw_model.pose_dcc,
                    "pose_dcc_in_ch": raw_model.pose_dcc_in_ch,
                    "pose_dcc_feat_ch": raw_model.pose_dcc_feat_ch,
                    "pose_dcc_bins": list(raw_model.pose_dcc_bins),
                    "pose_hm_aux": raw_model.pose_hm_aux,
                    "obb_angle_ch": raw_model.obb_angle_ch,
                    "obb_angle_tower_type": raw_model.obb_angle_tower_type,
                    "box_to_angle": raw_model.box_to_angle,
                    "obb_iou": raw_model.obb_iou,
                    "obb_iou_alpha": float(getattr(args, "obb_iou_alpha", 0.0)),
                    "size": args.size,
                    "backbone": raw_model.backbone_name,
                    "fast_stem": raw_model.fast_stem,
                    "fast_stem_act": raw_model.fast_stem_act,
                    "fast_stem_mid_ch": raw_model.fast_stem_mid_ch,
                    "fast_stem_refine": raw_model.fast_stem_refine,
                    "backbone_trim_s2": raw_model.backbone_trim_s2,
                    "p2_fusion": raw_model.p2_fusion,
                    "head_type": args.head_type,
                    "head_act": raw_model.head_act,
                    "dense_p45_cls": raw_model.dense_p45_cls,
                    "head_cls_widths": list(raw_model.head_cls_widths) if raw_model.head_cls_widths is not None else None,
                    "head_box_widths": list(raw_model.head_box_widths) if raw_model.head_box_widths is not None else None,
                    "head_p3_dw_k": raw_model.head_p3_dw_k,
                    "p2_bridge": raw_model.p2_bridge,
                    "dense_p45": raw_model.dense_p45, "pan5_hidden": raw_model.pan5_hidden,
                    "neck_type": raw_model.neck_type,
                    "neck_act": raw_model.neck_act,
                    "neck_depth": raw_model.neck_depth,
                    "neck_stage_depths": list(raw_model.neck_stage_depths) if raw_model.neck_stage_depths is not None else None,
                    "neck_channels": list(raw_model.neck_channels),
                    "csp_shortcut": raw_model.csp_shortcut,
                    "neck_up4_mode": raw_model.neck_up4_mode,
                    "p5_context": raw_model.p5_context,
                    "neck_down": raw_model.neck_down,
                    "sppf_shortcut": raw_model.sppf_shortcut,
                    "pan_p5_context": raw_model.pan_p5_context,
                    "p4_context": raw_model.p4_context,
                    "pan_p4_context": raw_model.pan_p4_context,
                    "p4_attn_depth": raw_model.p4_attn_depth,
                    "p5_attn_depth": raw_model.p5_attn_depth,
                    "neck_hypergraph": raw_model.neck_hypergraph,
                    "signed_ltrb": raw_model.signed_ltrb,
                    "strip_lab": raw_model.strip_lab,
                    "run_name": args.run_name,
                    "freeze_backbone_epochs": freeze_bb_epochs,
                    "lr_backbone_mult": float(args.lr_backbone_mult),
                    "lr_neck_mult": float(args.lr_neck_mult),
                    "batch": int(args.batch),
                    "grad_accum": int(grad_accum),
                    "world_size": int(world_size),
                    "lab_anneal_epochs": raw_model.lab_anneal_epochs,
                    "normalize_input": raw_model.normalize_input,
                    "drop_path_rate": raw_model.drop_path_rate,
                    "eval_iou_thresh": args.eval_iou_thresh,
                    "num_classes": num_classes,
                    "model": raw_model.state_dict(),
                    "ema_model": ema.ema.state_dict() if ema is not None else raw_model.state_dict(),
                    "ema_updates": ema.updates if ema is not None else 0,
                    "optimizer": optimizer.state_dict(),
                    "optimizer_name": args.optimizer,
                    "scaler": scaler.state_dict() if scaler is not None else None,
                    "best_map": best_map,
                    "metrics": eval_metrics,
                }
                if criterion_trainable_params:
                    ckpt_payload["criterion_state"] = criterion.state_dict()
                if args.optimizer == "sgd":
                    ckpt_payload["sgd_recipe"] = sgd_recipe
                last_pt = out_dir / "last.pt"
                best_pt = out_dir / "best.pt"

                is_best = False
                if eval_metrics and eval_metrics["mAP50_95"] >= best_map:
                    best_map = eval_metrics["mAP50_95"]
                    ckpt_payload["best_map"] = best_map
                    is_best = True

                last_tmp = out_dir / "last.pt.tmp"
                torch.save(ckpt_payload, last_tmp)
                os.replace(last_tmp, last_pt)
                if is_best:
                    best_tmp = out_dir / "best.pt.tmp"
                    torch.save(ckpt_payload, best_tmp)
                    os.replace(best_tmp, best_pt)
                pre_cd_pt: Optional[Path] = None
                if pre_cooldown_epoch > 0 and epoch == pre_cooldown_epoch:
                    pre_cd_pt = out_dir / "pre_cooldown.pt"
                    pre_cd_tmp = out_dir / "pre_cooldown.pt.tmp"
                    torch.save(ckpt_payload, pre_cd_tmp)
                    os.replace(pre_cd_tmp, pre_cd_pt)
                    print(f"[wsd] Saved pre-cooldown checkpoint at epoch {epoch} -> {pre_cd_pt}", flush=True)
                if save_step_ckpts and mosaic_closed:
                    lean_ep = {k: v for k, v in ckpt_payload.items() if k not in ('optimizer', 'scaler')}
                    lean_ep['opt_step'] = steps_per_epoch
                    lean_ep['frac_epoch'] = float(epoch)
                    torch.save(lean_ep, step_ckpts_dir / f'ep{epoch:03d}_step{steps_per_epoch:04d}.pt')
                    if eval_metrics:
                        with step_metrics_path.open('a') as sf:
                            sf.write(json.dumps({
                                'epoch': epoch, 'opt_step': steps_per_epoch,
                                'global_step': global_step, 'frac_epoch': float(epoch),
                                'lr': optimizer.param_groups[0]['lr'], **eval_metrics,
                            }) + '\n')

                if hf_syncer is not None and (epoch == 1 or epoch % args.sync_interval == 0 or epoch == args.epochs or is_best or pre_cd_pt is not None):
                    to_sync = [metrics_path]
                    if epoch == 1 or epoch % args.sync_interval == 0 or epoch == args.epochs:
                        to_sync.append(last_pt)
                    if is_best or epoch == args.epochs:
                        to_sync.append(best_pt)
                    if pre_cd_pt is not None:
                        to_sync.append(pre_cd_pt)
                    hf_syncer.enqueue(to_sync)

                if (
                    args.min_map50_epoch5 > 0.0
                    and epoch == 5
                    and eval_metrics
                    and eval_metrics.get("mAP50", 0.0) < args.min_map50_epoch5
                ):
                    raise RuntimeError(
                        f"Early-abort guard triggered at epoch 5: "
                        f"mAP50={eval_metrics.get('mAP50', 0.0):.4f} < {args.min_map50_epoch5:.4f}"
                    )

            if is_ddp:
                dist.barrier()
            if stop_after_epoch > 0 and epoch >= stop_after_epoch:
                if is_main:
                    print(f'[stop] Reached --stop-after-epoch={stop_after_epoch}; stopping cleanly.', flush=True)
                break

        if is_main:
            best_pt_final = out_dir / "best.pt"
            if args.precise_bn > 0 and best_pt_final.exists() and not is_seg_task and not is_pose_task:
                try:
                    best_ckpt = torch.load(best_pt_final, map_location="cpu", weights_only=True)
                    best_ep_saved = int(best_ckpt.get("epoch", -1))
                    if best_ep_saved < args.epochs:
                        eval_model_b = ema.ema if (args.eval_ema and ema is not None) else raw_model
                        b_sd = best_ckpt.get("ema_model") if (args.eval_ema and best_ckpt.get("ema_model")) else best_ckpt.get("model")
                        if b_sd is not None:
                            eval_model_b.load_state_dict(b_sd, strict=True)
                            excluded_b = ("backbone.",) if permanent_freeze_bb else (("backbone.net.stem",) if raw_model.backbone.freeze_stem else ())
                            compute_precise_bn_stats(
                                eval_model_b, train_loader, args.precise_bn, device,
                                amp_dtype=amp_dtype, channels_last=use_cl, excluded_prefixes=excluded_b,
                            )
                            post_b = evaluate_model(
                                eval_model_b, val_loader, device, amp_dtype,
                                coco_ann_json=coco_val_json,
                                iou_thresh=args.eval_iou_thresh,
                                channels_last=use_cl,
                                obb_iou_alpha=float(getattr(args, "obb_iou_alpha", 0.0)),
                                eval_max_det=int(getattr(args, "eval_max_det", 1000)),
                            )
                            print(
                                f"[eval] Best-ckpt (E{best_ep_saved}) Post-precise_bn: "
                                f"mAP50={post_b['mAP50']:.4f} mAP50:95={post_b['mAP50_95']:.4f} "
                                f"(pre={best_map:.4f}, delta={post_b['mAP50_95'] - best_map:+.4f}, "
                                f"AP75={post_b.get('mAP75', 0.0):.4f} APs={post_b.get('APs', 0.0):.4f})",
                                flush=True,
                            )
                            pbn_report = out_dir / "best_pbn.json"
                            pbn_report.write_text(json.dumps({
                                "best_epoch": best_ep_saved,
                                "pre_map": round(best_map, 6),
                                "post": post_b,
                                "improved": post_b["mAP50_95"] > best_map,
                            }, indent=2) + "\n")
                            if post_b["mAP50_95"] > best_map:
                                best_map = post_b["mAP50_95"]
                                best_ckpt["best_map"] = best_map
                                best_ckpt["metrics"] = post_b
                                if args.eval_ema and ema is not None:
                                    best_ckpt["ema_model"] = eval_model_b.state_dict()
                                else:
                                    best_ckpt["model"] = eval_model_b.state_dict()
                                bp_tmp = out_dir / "best.pt.tmp"
                                torch.save(best_ckpt, bp_tmp)
                                os.replace(bp_tmp, best_pt_final)
                                if hf_syncer is not None:
                                    hf_syncer.enqueue([best_pt_final, pbn_report])
                            elif hf_syncer is not None:
                                hf_syncer.enqueue([pbn_report])
                except Exception as exc:
                    print(f"[eval] Best-ckpt post-precise_bn skipped ({exc})", flush=True)
            if hf_syncer is not None:
                print("[hf-async] Flushing pending uploads before exit...", flush=True)
                hf_syncer.flush(timeout=900.0)
            print(f"[done] Training finished. Best mAP50:95 = {best_map:.4f} | Checkpoints in {out_dir}", flush=True)
    finally:
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()


# =============================================================================
# 12. Argument Parser
# =============================================================================

def parse_args() -> argparse.Namespace:
    default_data_dir = "/content/datasets" if Path("/content").exists() else "./datasets"
    p = argparse.ArgumentParser(description="Train, export or time a LibreYOLO26 model")

    # Modes
    p.add_argument("--info", action="store_true", help="Print parameter breakdown across n/s/m/l/xl/2xl and exit")
    p.add_argument("--export-onnx", type=str, default="", help="Export fused ONNX model to this path and exit")
    p.add_argument("--benchmark", action="store_true", help="Run inference speed benchmark and exit")
    p.add_argument("--profile-steps", type=int, default=0, help="Run N-step GPU training phase profiler and exit")

    # Architecture
    p.add_argument("--task", type=str, default="det", choices=["det", "seg", "pose", "obb"], help="Task type: det, seg, pose, or obb (default: det)")
    p.add_argument("--num-masks", type=int, default=32, help="Number of ProtoNet mask prototypes for --task seg (default: 32)")
    p.add_argument("--num-keypoints", type=int, default=17, help="Number of keypoints for --task pose (default: 17 for COCO)")
    p.add_argument("--init-ckpt", type=str, default="", help="Optional LibreYOLO26 checkpoint for partial warm-start (e.g. det -> seg)")
    p.add_argument("--init-use-raw", action="store_true", help="Prefer raw (non-EMA) weights when warm-starting from --init-ckpt")
    p.add_argument("--map-o365-head", action="store_true", help="Remap 365-class Objects365v2 head.cls_preds.* weights/biases onto 80 COCO classes instead of random init")
    p.add_argument("--size", type=str, default="l", choices=list(MODEL_SPECS), help="Model scale: n/s/m/l/xl/2xl")
    p.add_argument("--backbone", type=str, default="", help="Optional timm HGNetv2 backbone override (e.g. hgnetv2_b4.ssld_stage2_ft_in1k)")
    p.add_argument("--p2-fusion", action="store_true", help="Fuse stride-4 P2 into stride-8 P3 via lossless 2x2 stride-2 ConvBNAct")
    p.add_argument("--p2-bridge", type=str, default="none", choices=["none", "box", "n3_fact"], help="Zero-init stride-4 P2 residual bridge: none, box (P2->P3 box tower), or n3_fact (factorized 64ch P2->n3)")
    p.add_argument("--head-type", type=str, default="dw", choices=["dw", "dw_cls", "asymmetric", "dense"], help="Detection head design")
    p.add_argument("--head-act", type=str, default="silu", choices=["silu", "relu"], help="Detection head activation (default: silu; use relu for T4/NPU)")
    p.add_argument("--dense-p45-cls", action="store_true", help="Use dense 3x3 cls towers on P4/P5 while keeping DW cls on P3 (dw_cls only)")
    p.add_argument("--head-cls-widths", type=str, default="", help="Optional per-scale cls tower widths P3,P4,P5 (e.g. 224,256,320)")
    p.add_argument("--head-box-widths", type=str, default="", help="Optional per-scale box tower widths P3,P4,P5 (e.g. 64,128,128)")
    p.add_argument("--head-p3-dw-k", type=int, default=3, choices=[3, 5], help="Kernel size for 2nd depthwise conv in P3 cls stem (default: 3)")
    p.add_argument("--neck-type", type=str, default="csp", choices=["csp"], help="PAFPN neck block design (default: csp)")
    p.add_argument("--neck-act", type=str, default="silu", choices=["silu", "relu"], help="PAFPN neck activation (default: silu; use relu for T4 TensorRT)")
    p.add_argument("--neck-depth", type=int, default=0, help="Override neck block depth (0 = use MODEL_SPECS default)")
    p.add_argument("--neck-stage-depths", type=str, default="", help="Optional per-stage neck depths fpn4,fpn3,pan4,pan5 (e.g. 2,3,3,2)")
    p.add_argument("--neck-channels", type=str, default="", help="Override neck channels P3,P4,P5 (e.g. 192,320,384)")
    p.add_argument("--csp-shortcut", action="store_true", help="Enable residual shortcuts inside CSPStage bottlenecks")
    p.add_argument("--neck-up4-mode", type=str, default="nearest", choices=["nearest", "bilinear"], help="Upsampling mode for FPN P4->P3 (default: nearest)")
    p.add_argument("--p5-context", type=str, default="none", choices=["none", "peg_bn_attn"], help="Optional global context block after SPPF on P5 (default: none)")
    p.add_argument("--dense-p45", action="store_true")
    p.add_argument("--pan5-hidden", type=int, default=0)
    p.add_argument("--neck-down", type=str, default="conv", choices=["conv", "scdown"], help="PAN bottom-up downsampler: conv or scdown (DW3x3s2+PW1x1)")
    p.add_argument("--sppf-shortcut", action="store_true", help="Add residual skip connection around SPPF on P5")
    p.add_argument("--pan-p5-context", type=str, default="none", choices=["none", "peg_bn_attn"], help="Optional 2nd P5 attention block at pan_p5 output before head")
    p.add_argument("--p4-attn-depth", type=int, default=2, help="Reserved attention depth field (unused)")
    p.add_argument("--p5-attn-depth", type=int, default=1, help="Reserved P5 attention depth field (default: 1)")
    p.add_argument("--signed-ltrb", action="store_true", help="Allow signed (negative) l/t/r/b distances so SmallBoxRescue off-center anchors can fit tiny boxes")
    p.add_argument("--strip-lab", action="store_true", help="Fold scale & strip HGNetv2 LearnableAffineBlock (LAB) for fused Conv+ReLU on T4 (-1.6ms on B3)")
    p.add_argument("--lab-anneal-epochs", type=int, default=0, help="Smoothly anneal pretrained HGNetv2 LAB bias from 1.0 -> 0.0 over N epochs when --strip-lab is enabled (0 = immediate drop)")
    p.add_argument("--num-classes", type=int, default=80, help="Number of classes (used for --dataset yolo / info)")
    p.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet-22k->1k backbone weights")
    p.add_argument("--backbone-ckpt", type=str, default="", help="Optional external backbone checkpoint (e.g. hf://Peterande/D-FINE/dfine_l_coco.pth)")
    p.add_argument("--no-input-norm", action="store_true", help="Disable ImageNet mean/std normalization (use [0,1] RGB inputs, e.g. for D-FINE backbones)")
    p.add_argument("--no-freeze-stem", action="store_true", help="Allow HGNetv2 stem to update during training")
    p.add_argument("--fast-stem", action="store_true", help="Replace the first layers of HGNetv2 with two 3x3 convolutions, which is faster and trains them at the full learning rate")
    p.add_argument("--fast-stem-act", type=str, default="relu", choices=["relu", "silu"], help="Activation for FastStem (default: relu; silu for FastStem+)")
    p.add_argument("--fast-stem-mid-ch", type=int, default=32, help="Mid channels for FastStem conv1 (default: 32)")
    p.add_argument("--fast-stem-refine", action="store_true", help="Add residual 3x3 s1 ConvBNAct refinement block at stride-4 inside FastStem (FastStem+)")
    p.add_argument("--backbone-trim-s2", type=int, default=0, help="Trim trailing residual HG blocks from HGNetv2 stages_2 (e.g. 1 for B2-Lite [1,1,2,1] inheriting D-FINE-M weights)")
    p.add_argument("--stem-distill-steps", type=int, default=0, help="Pre-training MSE feature-distillation steps to warm-start FastStem against frozen pretrained StemBlock (0 = off)")
    p.add_argument("--freeze-backbone-epochs", type=int, default=0, help="Freeze entire backbone (params + BN stats) for first N epochs (N >= epochs permanently freezes backbone)")
    p.add_argument("--drop-path", type=float, default=0.0, help="Stochastic depth drop_path_rate in timm HGNetv2 backbone (default: 0.0)")
    p.add_argument("--neck-drop-path", type=float, default=0.0, help="Stochastic depth drop_path prob inside CSPStage residual bottlenecks (requires --csp-shortcut)")
    p.add_argument("--multi-scale", type=str, default="", help="Comma-separated discrete multi-scale sizes during mosaic (e.g. 512,576,640,704,768)")
    p.add_argument("--teacher-ckpt", type=str, default="", help="Optional frozen LibreYOLO26 teacher checkpoint for logit+CIoU distillation")
    p.add_argument("--distill-weight", type=float, default=0.5, help="Knowledge distillation loss weight (default: 0.5)")
    p.add_argument("--distill-temp", type=float, default=2.0, help="Distillation temperature (default: 2.0)")
    p.add_argument("--distill-box-weight", type=float, default=1.0, help="Relative box CIoU weight inside distillation loss (default: 1.0)")
    p.add_argument("--weights", type=str, default="", help="Optional checkpoint path for --export-onnx")
    p.add_argument("--export-no-norm", action="store_true", help="Omit ImageNet (x-mean)/std from exported ONNX graph for pre-normalized TRT FP16-IO")

    # Dataset
    p.add_argument(
        "--dataset", type=str, default="synthetic",
        choices=["synthetic", "coco2017", "obj365", "obj365_minival", "obj365_fullval", "yolo", "dota1"],
        help="Dataset preset (default: synthetic)",
    )
    p.add_argument("--data-dir", type=str, default=default_data_dir, help="Dataset root directory")
    p.add_argument("--imgsz", type=int, default=640, help="Square input resolution (divisible by 32)")
    p.add_argument("--synthetic-train", type=int, default=128, help="Number of synthetic train images")
    p.add_argument("--synthetic-val", type=int, default=32, help="Number of synthetic val images")
    p.add_argument("--mosaic-prob", type=float, default=1.0, help="Mosaic augmentation probability (default: 1.0)")
    p.add_argument("--mixup-prob", type=float, default=0.15, help="MixUp augmentation probability on mosaic samples (default: 0.15)")
    p.add_argument("--copy-paste", type=float, default=0.0, help="Chance that a mosaic tile receives objects copied from another image (default: 0.0)")
    p.add_argument("--small-cp-priority", action="store_true", help="Copy-Paste takes the smallest objects first instead of random ones")
    p.add_argument("--scale-jitter", type=float, default=0.5, help="Random mosaic scale jitter (+/- delta, default: 0.5 -> 0.5x..1.5x)")
    p.add_argument("--scale-min", type=float, default=0.0, help="Optional explicit mosaic min scale (overrides scale_jitter when both scale_min and scale_max > 0)")
    p.add_argument("--scale-max", type=float, default=0.0, help="Optional explicit mosaic max scale (overrides scale_jitter when both scale_min and scale_max > 0)")
    p.add_argument("--clean-scale-jitter", type=float, default=0.0, help="Random single-image scale jitter during mosaic-off clean phase")
    p.add_argument("--box-weight", type=float, default=7.5, help="CIoU box loss gain (default: 7.5)")
    p.add_argument("--cls-weight", type=float, default=0.5, help="Classification loss gain (default: 0.5)")
    p.add_argument("--cls-loss", type=str, default="bce", choices=["bce", "vfl"], help="Classification loss: bce (default) or vfl (Varifocal Loss)")
    p.add_argument("--vfl-alpha", type=float, default=0.75, help="Varifocal Loss negative alpha (default: 0.75)")
    p.add_argument("--vfl-gamma", type=float, default=2.0, help="Varifocal Loss negative gamma (default: 2.0)")
    p.add_argument("--l1-weight", type=float, default=0.75, help="Weight of the L1 loss on the box distances (default: 0.75)")
    p.add_argument("--small-p3-conflict", action="store_true", help="On stride-8 P3 anchor conflicts, prefer smallest overlapping GT box instead of highest IoU")
    p.add_argument("--multi-label", action="store_true", help="Train several labels on one box: annotations with exactly the same box are one object (detection with --cls-loss bce)")
    p.add_argument("--small-box-boost", type=float, default=0.0, help="Inverse-size regression weight exponent clamp((32/short_side)^p, 1.0, 2.2) on box+L1 loss (0 = off)")
    p.add_argument("--nwd-weight", type=float, default=0.0, help="Blend weight for Normalized Wasserstein Distance inside box loss (0 = pure CIoU)")
    p.add_argument("--tal-alpha", type=float, default=0.5, help="TAL cls exponent alpha (default: 0.5)")
    p.add_argument("--tal-beta", type=float, default=6.0, help="TAL IoU exponent beta (default: 6.0; higher rewards tighter boxes)")
    p.add_argument("--seg-weight", type=float, default=7.5, help="ProtoNet mask loss gain for --task seg (default: 7.5)")
    p.add_argument("--seg-dice-weight", type=float, default=0.0, help="Relative cropped Soft Dice loss weight inside SegmentationLoss (default: 0.0)")
    p.add_argument("--seg-roi-weight", type=float, default=0.0, help="Relative 64x64 ROI-local high-res boundary mask loss weight (default: 0.0)")
    p.add_argument("--seg-roi-edge-weight", type=float, default=1.0, help="Boundary-band BCE multiplier inside ROI-local mask loss (default: 1.0)")
    p.add_argument("--roi-mask-sz", type=int, default=0, help="ROI-local high-res GT mask grid size in pixels (0 = off)")
    p.add_argument("--roi-mask-expand", type=float, default=1.125, help="Symmetric bbox expansion factor for ROI-local halo supervision (default: 1.125)")
    p.add_argument("--proto-fusion", type=str, default="v3_edge", choices=["p2p3p4", "v3_edge"], help="ProtoNet feature fusion mode (p2p3p4 or v3_edge)")
    p.add_argument("--proto-ch", type=int, default=0, help="Hidden channel width for ProtoNet trunk (0 = auto)")
    p.add_argument("--proto-block", type=str, default="hybrid", choices=["dw_pw", "hybrid", "g4", "dense"], help="Refinement block for v3_edge FusedEdgeProtoTrunk (default: hybrid)")
    p.add_argument("--mask-ch", type=int, default=0, help="Hidden channel width for mask coefficient towers (0 = default max(64, num_masks))")
    p.add_argument("--mask-tower-type", type=str, default="dense", choices=["dense", "stride_aware"], help="Mask coefficient tower design: dense, or stride_aware (depthwise on P3, dense on P4 and P5)")
    p.add_argument("--box-to-mask", action="store_true", help="Enable detached zero-init box-tower -> mask-tower feature tap (stride_aware only)")
    p.add_argument("--sem-aux", action="store_true", help="Enable training-only stride-8 semantic auxiliary head on v3_edge trunk (stripped in fuse())")
    p.add_argument("--sem-aux-weight", type=float, default=0.0, help="Loss weight for training-only stride-8 semantic auxiliary head (default: 0.0)")
    p.add_argument("--mask-iou", action="store_true", help="Enable tiny 1x1 Mask-IoU Quality Rescoring head on mask towers (predicted mask IoU in [0,1])")
    p.add_argument("--mask-iou-weight", type=float, default=0.0, help="Loss weight for Mask-IoU Quality Rescoring BCE loss (default: 0.0)")
    p.add_argument("--mask-iou-alpha", type=float, default=0.35, help="Inference mask rescoring exponent: cls^(1-alpha) * pred_mask_iou^alpha (default: 0.35)")
    p.add_argument("--mask-prior-weight", type=float, default=0.0, help="Cold-start-free GT mask foreground coverage prior weight inside TAL (default: 0.0)")
    p.add_argument("--kpt-ch", type=int, default=0, help="Hidden channel width for pose keypoint towers (0 = auto stride-scaled 64..96)")
    p.add_argument("--kpt-blocks", type=int, default=2, help="Number of stacked conv blocks per pose keypoint tower (default: 2; 3 for wide P4/P5)")
    p.add_argument("--kpt-tower-type", type=str, default="stride_aware", choices=["stride_aware", "stride_aware_v2", "dw", "dense"], help="Pose keypoint tower design: stride_aware (DW-P3 + dense-P4/P5), stride_aware_v2 (3x DW5x5 P3 + 3x dense P4/P5), dw (DW all), or dense")
    p.add_argument("--box-to-kpt", action="store_true", help="Enable detached zero-init box-tower -> keypoint-tower feature tap")
    p.add_argument("--pose-oks-iou", action="store_true", help="Enable tiny 1x1 OKS-quality rescoring head on keypoint towers (~290 params)")
    p.add_argument("--pose-uncert-loss", type=str, default="none", choices=["none"], help="Reserved pose uncertainty mode (only 'none' is supported)")
    p.add_argument("--pose-p45-only", action="store_true", help="Drop P3 pose prediction head (predict on P4/P5 strides 16,32 only; keeps P3 inside neck)")
    p.add_argument("--pose-dcc", action="store_true", help="Enable Apache-2.0 RTMO Dynamic Coordinate Classifier (FusedSkeletonGAU + dual-1D SimCC + MLECCLoss)")
    p.add_argument("--pose-dcc-in-ch", type=int, default=0, help="Pose embedding vector dimension fed to DCC (0 = auto kpt_ch)")
    p.add_argument("--pose-dcc-feat-ch", type=int, default=128, help="Per-keypoint GAU/DCC feature dimension (default: 128; 96 for lean)")
    p.add_argument("--pose-dcc-bins", type=str, default="192,256", help="Dual-1D dynamic SimCC bin counts 'Bx,By' (default: 192,256; 160,192 for lean)")
    p.add_argument("--pose-hm-aux", action="store_true", help="Enable training-only P3 17-channel Gaussian keypoint heatmap aux head (stripped in fuse() -> 0.0 ms)")
    p.add_argument("--kpt-weight", type=float, default=12.0, help="Exact-area OKS localization loss gain for --task pose (default: 12.0)")
    p.add_argument("--kobj-weight", type=float, default=1.0, help="Keypoint visibility BCE loss gain for --task pose (default: 1.0)")
    p.add_argument("--pose-mle-weight", type=float, default=5.0, help="Apache-2.0 MLECCLoss gain when --pose-dcc is enabled (default: 5.0)")
    p.add_argument("--pose-dcc-oks-weight", type=float, default=6.0, help="Direct COCO OKS loss gain on DCC decoded keypoints (default: 6.0)")
    p.add_argument("--pose-hm-aux-weight", type=float, default=0.0, help="Training-only P3 keypoint Gaussian heatmap focal loss gain (default: 0.0)")
    p.add_argument("--pose-proxy-switch-frac", type=float, default=0.40, help="Epoch fraction to enable RTMO proxy_target_cc distillation in DCC mode (0 = off, default: 0.40)")
    p.add_argument("--pose-oks-iou-weight", type=float, default=1.0, help="OKS-quality rescoring BCE loss gain for --task pose (default: 1.0)")
    p.add_argument("--pose-oks-alpha", type=float, default=0.35, help="Post-NMS OKS rescoring exponent: cls^(1-alpha) * pred_oks^alpha (default: 0.35)")
    p.add_argument("--pose-tal-weight", type=float, default=0.25, help="Warmed-up OKS-modulated TAL reranking weight IoU^(1-w)*OKS^w (default: 0.25)")
    p.add_argument("--pose-cls-oks-weight", type=float, default=0.5, help="OKS-calibrated person cls target exponent IoU^(1-w)*OKS^w (0.5 = sqrt(IoU*OKS))")
    p.add_argument("--pose-bg-ratio", type=float, default=0.05, help="Fraction of 0-person background images kept in COCO pose train split (default: 0.05)")
    p.add_argument("--pose-degrees", type=float, default=0.0, help="Optional random rotation degrees (+/- deg) for pose augmentation (default: 0.0)")
    p.add_argument("--obb-angle-ch", type=int, default=64, help="Hidden channel width for OBB angle towers (default: 64)")
    p.add_argument("--obb-angle-tower-type", type=str, default="stride_aware_strip", choices=["stride_aware_strip", "stride_aware", "dw", "dense"], help="OBB angle tower design (default: stride_aware_strip)")
    p.add_argument("--box-to-angle", action="store_true", help="Enable detached zero-init box-tower -> angle-tower feature tap for --task obb")
    p.add_argument("--obb-iou", action="store_true", help="Enable tiny 1x1 OBB-ExactPolyIoU quality rescoring head for --task obb")
    p.add_argument("--obb-iou-weight", type=float, default=1.0, help="OBB-IoU quality rescoring BCE loss gain (default: 1.0)")
    p.add_argument("--obb-iou-neg-weight", type=float, default=0.0, help="Hard-negative true-background OBB-IoU BCE calibration gain (default: 0.0)")
    p.add_argument("--obb-iou-alpha", type=float, default=0.40, help="OBB inference rescoring exponent: cls^(1-alpha) * pred_obb_iou^alpha (default: 0.40)")
    p.add_argument("--obb-ltrb-l1-weight", type=float, default=0.0, help="4-fold symmetry-aligned rotated-frame L1(pred_ltrb, target_ltrb) loss gain for --task obb (default: 0.0)")
    p.add_argument("--obb-angle-cos4-weight", type=float, default=0.15, help="4-fold symmetric sin^2(2*dtheta) auxiliary angle loss weight for --task obb (default: 0.15)")
    p.add_argument("--obb-copy-paste", type=float, default=0.25, help="Rare-class rotated OBB Copy-Paste probability for --task obb (default: 0.25)")
    p.add_argument("--obb-rawfull-mult", type=int, default=1, help="Oversampling multiplier for __rawfull full-scene images in tiled OBB train splits (default: 1)")
    p.add_argument("--obb-rare-mult", type=int, default=1, help="Oversampling multiplier for non-rawfull tiles containing DOTA rare classes (default: 1; +1 extra for helicopter)")
    p.add_argument("--obb-min-side", type=float, default=1.0, help="Minimum OBB short side in px kept during training (default: 1.0; val never drops GTs)")
    p.add_argument("--obb-min-long-side", type=float, default=2.0, help="Minimum OBB long side in px kept during training (default: 2.0; val never drops GTs)")
    p.add_argument("--eval-max-det", type=int, default=1000, help="Maximum detections per image during OBB evaluation (default: 1000 for dense DOTA aerial scenes)")
    p.add_argument("--obb-probe-epochs", type=int, default=0, help="OBB LP-FT probe epochs: train ONLY OBB angle+cls branches for first N epochs before unfreezing Det trunk")
    p.add_argument("--obb-degrees", type=float, default=180.0, help="Random rotation degrees (+/- deg) for OBB aerial augmentation (default: 180.0)")
    p.add_argument("--obb-vflip-prob", type=float, default=0.50, help="Vertical flip probability for OBB aerial augmentation (default: 0.50)")
    p.add_argument("--obb-rot90-prob", type=float, default=0.50, help="Exact interpolation-free 90-deg discrete rotation probability for OBB (default: 0.50)")
    p.add_argument("--soft-masks", action="store_true", help="Use 4x supersampled sub-pixel aligned [0..255] soft masks + CP occlusion + floor/ceil box crop")
    p.add_argument("--translate-jitter", type=float, default=0.1, help="Random mosaic translation jitter fraction (default: 0.1)")
    p.add_argument("--close-mosaic", type=int, default=10, help="Disable mosaic, mixup & copy-paste for final N epochs")
    p.add_argument("--close-hsv", type=int, default=0, help="Disable HSV color jitter for final N epochs")
    p.add_argument("--no-aug-epochs", type=int, default=0, help="Final N epochs with all augs disabled (DEIM/RT-DETRv2 polish)")
    p.add_argument("--no-aug-disable-hflip", action="store_true", help="Also disable HFlip during --no-aug-epochs")
    p.add_argument("--mosaic-stage2-epochs", type=int, default=0, help="Soft mosaic ramp-down window before --close-mosaic")
    p.add_argument("--mosaic-stage2-prob", type=float, default=0.5, help="Mosaic probability during --mosaic-stage2-epochs")
    p.add_argument("--keep-multiscale-after-close", action="store_true", help="Keep multi-scale active during close_mosaic until no_aug_epochs")
    p.add_argument("--lr-min-ratio", type=float, default=0.01, help="Minimum cosine LR ratio (default 0.01)")
    p.add_argument("--ram-cache", action="store_true", help="Cache compressed COCO JPEGs in RAM (~18GB)")
    p.add_argument("--no-gpu-augment", action="store_true", help="Run HSV/HFlip on CPU instead of GPU")

    # Performance / GPU Acceleration
    p.add_argument("--channels-last", action="store_true", help="Use NHWC channels_last format on CUDA Tensor Cores")
    p.add_argument(
        "--compile", type=str, default="none",
        choices=["none", "default", "reduce-overhead"],
        help="torch.compile mode (reduce-overhead uses Inductor CUDA Graphs)",
    )
    p.add_argument("--no-fused-optim", action="store_true", help="Disable fused CUDA optimizer kernel")
    p.add_argument("--no-ddp-bf16-comm", action="store_true", help="Disable BF16 DDP gradient all-reduce compression hook")
    p.add_argument("--prefetch", type=int, default=4, help="DataLoader prefetch_factor per worker")

    # Training
    p.add_argument("--epochs", type=int, default=100, help="Total training epochs")
    p.add_argument("--batch", type=int, default=16, help="Micro-batch size per forward/backward pass")
    p.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps (eff_batch = batch * grad_accum)")
    p.add_argument("--optimizer", type=str.lower, choices=("adamw", "sgd", "muadamw"), default="adamw")
    p.add_argument("--momentum", type=float, default=0.9, help="SGD momentum")
    p.add_argument("--nesterov", action="store_true", help="Enable Nesterov momentum for SGD")
    p.add_argument("--lr", type=float, default=1e-3, help="Peak learning rate for head (and neck when --lr-neck-mult=1.0)")
    p.add_argument("--lr-schedule", type=str, default="cosine", choices=["cosine", "wsd"], help="LR schedule: cosine (default) or wsd (Warmup-Stable-Decay)")
    p.add_argument("--wsd-decay-epochs", type=float, default=0.0, help="Cooldown decay epochs at end of WSD schedule (e.g. 11 for 36e -> stable through E25)")
    p.add_argument("--lr-backbone-mult", type=float, default=0.1, help="Backbone LR multiplier (default: 0.1x)")
    p.add_argument("--backbone-stage-mults", type=str, default="", help="Optional per-stage backbone LR mults s0,s1,s2,s3 for LLRD (e.g. 0.01,0.02,0.05,0.15)")
    p.add_argument("--lr-neck-mult", type=float, default=1.0, help="Neck LR multiplier relative to --lr (default: 1.0x)")
    p.add_argument("--lr-head-trunk-mult", type=float, default=-1.0, help="LR multiplier for pretrained head trunks (box_towers, cls_stems, p2_to_box, ctx_s16_to_s8) while keeping cls_preds at 1.0x (-1.0 = disabled)")
    p.add_argument("--l2sp-weight", type=float, default=0.0, help="Decoupled L2-SP regularization pulling matched pretrained weights toward init_ckpt instead of 0 (0 = disabled)")
    p.add_argument("--cls-probe-epochs", type=int, default=0, help="LP-FT probe epochs: train ONLY head.cls_preds for first N epochs before unfreezing full detector")
    p.add_argument("--seg-probe-epochs", type=int, default=0, help="Seg LP-FT probe epochs: train ONLY seg branches (with active seg BN) for first N epochs before unfreezing pretrained detector")
    p.add_argument("--pose-probe-epochs", type=int, default=0, help="Pose LP-FT probe epochs: train ONLY pose branches (with active pose BN) for first N epochs before unfreezing pretrained detector")
    p.add_argument("--neck-freeze-epochs", type=float, default=0.0, help="Hold neck LR at --neck-warmup-start for first N epochs (default: 0)")
    p.add_argument("--neck-warmup-epochs", type=float, default=0.0, help="Linearly ramp neck LR from --neck-warmup-start to 1.0x over N epochs after --neck-freeze-epochs")
    p.add_argument("--neck-warmup-start", type=float, default=0.0, help="Starting relative scale for neck during --neck-freeze-epochs/--neck-warmup-epochs (default: 0.0)")
    p.add_argument("--weight-decay", type=float, default=0.05, help="Weight decay (0 on norm/bias parameters)")
    p.add_argument("--warmup-epochs", type=float, default=3.0, help="Linear warmup epochs")
    p.add_argument("--ema-decay", type=float, default=0.9998, help="EMA target decay")
    p.add_argument("--ema-tau", type=float, default=0.0, help="EMA warmup tau in optimizer steps (0 = auto 2000*64/batch)")
    p.add_argument("--eval-ema", action="store_true", help="Evaluate EMA weights instead of live weights")
    p.add_argument("--precise-bn", type=int, default=512, help="Recompute the batch normalization statistics on N training images before the final evaluation (0 = off)")
    p.add_argument("--eval-interval", type=int, default=1, help="Run validation every N epochs")
    p.add_argument("--eval-every-steps", type=int, default=0, help="Sub-epoch eval every N optimizer steps during close_mosaic")
    p.add_argument("--save-step-ckpts", action="store_true", help="Save lean weight-only checkpoints at each sub-epoch eval for dense souping")
    p.add_argument("--stop-after-epoch", type=int, default=0, help="Stop after epoch E while keeping full --epochs LR schedule")
    p.add_argument(
        "--eval-every-mosaic-off", action="store_true",
        help="Evaluate every epoch during the final close_mosaic window",
    )
    p.add_argument("--eval-iou-thresh", type=float, default=0.65, help="NMS IoU threshold during validation (final scores use 0.70)")
    p.add_argument("--eval-max-masks", type=int, default=300, help="Maximum top detections decoded into masks per image during validation (default: 300; logs top-100 paired AP)")
    p.add_argument(
        "--min-map50-epoch5", type=float, default=0.0,
        help="Stop if epoch-5 mAP@50 is below this threshold (0 = disabled)",
    )
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2), help="DataLoader workers")
    p.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, mps, cpu")
    p.add_argument("--seed", type=int, default=42, help="Random seed")

    # Checkpoints & Hub sync
    p.add_argument("--output-dir", type=str, default="./runs/libreyolo26", help="Directory for checkpoints & logs")
    p.add_argument("--resume", type=str, default="", help="Checkpoint path to resume training from")
    p.add_argument("--hf-repo", type=str, default="", help="Optional Hugging Face repo id for checkpoint sync")
    p.add_argument("--run-name", type=str, default="libreyolo26-l", help="Subfolder inside --hf-repo")
    p.add_argument("--sync-interval", type=int, default=5, help="Sync checkpoints to HF Hub every N epochs")

    args = p.parse_args()
    if args.multi_label and (args.task != "det" or args.cls_loss != "bce"):
        p.error("--multi-label supports --task det with --cls-loss bce only")
    return args


def main() -> None:
    args = parse_args()
    if args.info:
        run_info(
            head_type=args.head_type,
            num_classes=args.num_classes,
            backbone_override=args.backbone,
            p2_fusion=args.p2_fusion,
            target_size=args.size if args.backbone else "",
        )
        return
    if args.export_onnx:
        run_export_onnx(args)
        return
    if args.benchmark:
        run_benchmark(args)
        return
    if args.profile_steps > 0:
        run_profile(args)
        return
    run_train(args)


if __name__ == "__main__":
    main()
