#!/usr/bin/env python3
"""The trainable context head: multi-scale embedding grids -> one tumor logit per tile.

Everything upstream of this module is frozen. It reads a grid of UNI2 embeddings — one token per
224x224 tile, at several co-centric fields of view — and predicts the tumor probability of every
tile at once.

  * a tissue-fraction input channel, so the net learns the tissue/background boundary itself instead
    of relying on a fixed filter;
  * a residual dilated-convolution body, whose dilations cycle so the receptive field spans the
    grid at the multi-millimeter scale;
  * a per-tile weight in the loss, so background negatives can be down-weighted rather than dropped.

"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TileProj(nn.Module):
    """Per-scale stem: normalize, project 1536 -> d, activate, drop."""
    def __init__(self, in_dim=1536, d=256, p=0.1):
        super().__init__()
        self.norm = nn.GroupNorm(1, in_dim)
        self.proj = nn.Conv2d(in_dim, d, 1)
        self.act = nn.GELU()
        self.drop = nn.Dropout2d(p)

    def forward(self, x):
        return self.drop(self.act(self.proj(self.norm(x))))


class ResDilBlock(nn.Module):
    """Two dilated 3x3 convolutions with a residual connection."""
    def __init__(self, d, dilation=1, p=0.1):
        super().__init__()
        self.c1 = nn.Conv2d(d, d, 3, padding=dilation, dilation=dilation)
        self.n1 = nn.GroupNorm(8, d)
        self.c2 = nn.Conv2d(d, d, 3, padding=dilation, dilation=dilation)
        self.n2 = nn.GroupNorm(8, d)
        self.act = nn.GELU()
        self.drop = nn.Dropout2d(p)

    def forward(self, x):
        h = self.act(self.n1(self.c1(x)))
        h = self.drop(self.n2(self.c2(h)))
        return self.act(x + h)


class MultiScaleGridContext(nn.Module):
    """Multi-scale embedding grids (+ tissue fraction) -> one tumor logit per tile.

    Each scale gets its own stem; the projected grids and the tissue-fraction channel are
    concatenated and fused by a 1x1 convolution, then refined by `n_blocks` residual dilated
    blocks whose dilations cycle through `dilations`."""
    def __init__(self, in_dim=1536, d=256, n_scales=3, n_blocks=8, p=0.1,
                 dilations=(1, 2, 4, 8), use_tissue=True):
        super().__init__()
        self.n_scales = n_scales
        self.use_tissue = use_tissue
        self.stems = nn.ModuleList([TileProj(in_dim, d, p) for _ in range(n_scales)])
        self.tissue_stem = nn.Sequential(nn.Conv2d(1, d, 1), nn.GELU()) if use_tissue else None
        n_in = n_scales + int(use_tissue)
        self.fuse = nn.Sequential(nn.Conv2d(d * n_in, d, 1), nn.GroupNorm(8, d), nn.GELU())
        self.body = nn.ModuleList([ResDilBlock(d, dilations[i % len(dilations)], p)
                                   for i in range(n_blocks)])
        self.head = nn.Conv2d(d, 1, 1)

    def features(self, base, extra=None, tissue=None):
        """The per-tile context feature map [B,d,H,W], before the output layer."""
        H, W = base.shape[-2:]
        feats = [self.stems[0](base)]
        extra = extra or []
        for k, e in enumerate(extra[: self.n_scales - 1]):
            e = F.interpolate(e, size=(H, W), mode="nearest")
            feats.append(self.stems[k + 1](e))
        if self.use_tissue:
            if tissue is None:
                tissue = torch.zeros(base.shape[0], 1, H, W, device=base.device)
            feats.append(self.tissue_stem(tissue))
        x = self.fuse(torch.cat(feats, dim=1))
        for blk in self.body:
            x = blk(x)
        return x

    def forward(self, base, extra=None, tissue=None):
        x = self.features(base, extra, tissue)
        return self.head(x)


def masked_bce_dice_w(logits, target, valid, weight=None, focal_gamma=2.0, dice_w=1.0, pos_weight=None,
                      bce_w=1.0):
    """Focal-BCE (optionally per-tile weighted) + soft Dice, restricted to `valid` tiles."""
    valid = valid.float()
    pv, tv = torch.sigmoid(logits) * valid, target * valid
    inter = (pv * tv).sum()
    dice = 1 - (2 * inter + 1.0) / (pv.sum() + tv.sum() + 1.0)
    if bce_w == 0:
        return dice_w * dice
    w = valid if weight is None else (valid * weight)
    p = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none", pos_weight=pos_weight)
    pt = target * p + (1 - target) * (1 - p)
    focal = ((1 - pt) ** focal_gamma) * bce
    loss_focal = (focal * w).sum() / w.sum().clamp(min=1)
    return bce_w * loss_focal + dice_w * dice
