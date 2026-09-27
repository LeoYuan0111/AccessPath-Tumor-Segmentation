#!/usr/bin/env python3
"""How a training example is drawn: a random, tumor-biased window from a random slide.

The model predicts a grid, not a single tile, so a training example is a square block of tiles — 16 x 16
by default, about 3.9 mm of tissue — and the loss is taken over every valid tile in it at once. Three
choices matter here:

  * **Continuous origins.** The window's top-left corner is a free pixel coordinate, not a multiple
    of the tile size. The same tissue is therefore seen at many different sub-tile offsets across
    epochs, which is a cheap data augmentation.

  * **Tumor bias.** With probability `tumor_bias` the window is centered (with jitter) on a random
    tumor tile. Without the bias, most steps would carry almost no positive signal.

  * **Source balancing.** Slides are weighted inversely to the number of slides from their `source`,
    so a large auxiliary cohort cannot drown out a small target-domain one.

Ground truth for the window is computed on the fly by area-pooling the cached masks at that exact offset.
"""
import os
import sys

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import data as D


class WindowSampler:
    """Draws training windows across a set of slides. One instance per training run."""

    def __init__(self, slides, window=16, tumor_bias=0.6, seed=0, balance=True, max_fov=8):
        self.window = window
        self.tumor_bias = tumor_bias
        self.margin = (max_fov - 1) * (C.TILE_PX // 2)   # pixels of context the widest field of view needs
        self.rng = np.random.default_rng(seed)
        self.items = []
        for s in D.labeled(slides):
            meta = D.load_meta(s)                       # raises if the cache is missing or stale
            pre = os.path.join(D.label_dir(), D._safe(s["id"]))
            self.items.append(dict(slide=s, meta=meta,
                                   coords=np.load(pre + "__tumcoords.npy")))
        if not self.items:
            raise ValueError("no labeled slides with a built cache — nothing to sample from")
        if balance:
            from collections import Counter
            n = Counter(it["slide"]["source"] for it in self.items)
            w = np.array([1.0 / n[it["slide"]["source"]] for it in self.items], np.float64)
            self.w = w / w.sum()
        else:
            self.w = None
        self._rgb_mm, self._mask_mm = {}, {}

    # ----------------------------------------------------------------- memory-mapped slide access
    def _rgb(self, slide):
        k = slide["id"]
        if k not in self._rgb_mm:
            self._rgb_mm[k] = np.load(D.image_path(slide), mmap_mode="r")
        return self._rgb_mm[k]

    def _masks(self, slide):
        k = slide["id"]
        if k not in self._mask_mm:
            self._mask_mm[k] = D.open_masks(slide)
        return self._mask_mm[k]

    def _read_padded(self, slide, py, px, side):
        """The window plus `self.margin` pixels of context on every side, so each tile in it has a
        full co-centric crop at every scale. Reflect-pads at the slide edge."""
        mm = self._rgb(slide)
        h, w = mm.shape[:2]
        m = self.margin
        need = side + 2 * m
        ya, xa = py - m, px - m
        ya_c, xa_c = max(0, ya), max(0, xa)
        yb_c, xb_c = min(h, ya + need), min(w, xa + need)
        if yb_c - ya_c < 2 or xb_c - xa_c < 2:
            return None
        win = np.ascontiguousarray(mm[ya_c:yb_c, xa_c:xb_c])
        top, left = ya_c - ya, xa_c - xa
        bottom, right = need - (yb_c - ya), need - (xb_c - xa)
        if top or bottom or left or right:
            border = cv2.BORDER_REFLECT_101
            if min(top, bottom) >= win.shape[0] or min(left, right) >= win.shape[1]:
                border = cv2.BORDER_CONSTANT      # the window is mostly outside the slide
            win = cv2.copyMakeBorder(win, max(0, top), max(0, bottom),
                                     max(0, left), max(0, right), border)
        win = win[:need, :need]
        return win if win.shape[:2] == (need, need) else None

    # ----------------------------------------------------------------- the draw
    def sample(self):
        """-> one window dict, or None if a dozen attempts all landed somewhere unusable."""
        for _ in range(12):
            i = (int(self.rng.choice(len(self.items), p=self.w)) if self.w is not None
                 else int(self.rng.integers(len(self.items))))
            it = self.items[i]
            slide, meta = it["slide"], it["meta"]
            h, w = meta["H"], meta["W"]
            tiles = min(self.window, h // C.TILE_PX, w // C.TILE_PX)
            if tiles < 2:
                continue                                  # slide smaller than two tiles
            side = tiles * C.TILE_PX

            if len(it["coords"]) and self.rng.random() < self.tumor_bias:
                cy, cx = it["coords"][self.rng.integers(len(it["coords"]))]
                cy, cx = int(cy) * C.Q, int(cx) * C.Q      # Q-space -> pixels
                jit = side // 4
                py = int(np.clip(cy - side // 2 + self.rng.integers(-jit, jit + 1), 0, max(0, h - side)))
                px = int(np.clip(cx - side // 2 + self.rng.integers(-jit, jit + 1), 0, max(0, w - side)))
            else:
                py = int(self.rng.integers(0, max(1, h - side + 1)))
                px = int(self.rng.integers(0, max(1, w - side + 1)))

            rgb = self._read_padded(slide, py, px, side)
            if rgb is None:
                continue
            M = self._masks(slide)
            qy, qx, qs = py // C.Q, px // C.Q, side // C.Q
            crop = lambda a: np.asarray(a[qy:qy + qs, qx:qx + qs]).astype(bool)
            mb = dict(tumor=crop(M["tumor"]), normal=crop(M["normal"]), ignore=crop(M["ignore"]),
                      tissue=crop(M["tissue"]), gh=tiles, gw=tiles,
                      fully_annotated=meta["fully_annotated"])
            gt, ignore, tissue, is_bg = D.tile_grids(mb)
            return dict(rgb=rgb, margin=self.margin, tiles=tiles,
                        gt=gt, ignore=ignore, tissue=tissue, is_bg=is_bg,
                        id=slide["id"], source=slide["source"], y=py, x=px)
        return None
