#!/usr/bin/env python3
"""Augmentation: one augmentation state per window, applied identically to every scale.

Pipeline per training window (base-resolution RGB uint8 [S,S,3] + per-tile label grids [Wp,Wp]):
  1. D4 geometric (rot90 x{0..3} + optional flip)  -> applied to RGB and label grids.
  2. Stain aug (HED-jitter and/or RandStainNA)      -> applied to RGB once; color identical across scales
     because every scale crop is derived from this single augmented window.
  3. Mild photometric (brightness / contrast / gamma).
Then `to_scale_tiles` derives the multi-scale 224-tile tensors by downsampling the same augmented
window -> guarantees geometry + color are consistent across {base, 2x, 4x, ...} context grids.

Embeddings are never cached: the trainer runs UNI2 on these tiles every step.
"""
import json
import os
import sys

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
TILE_PX = C.TILE_PX
# Per-channel CIELAB statistics for RandStainNA, fitted once over the training set. 
# A set is shipped in assets/; fit your own for a new dataset with `python src/augment.py --manifest ...`. 
# If the file is missing, load_stain_stats() returns None and stain augmentation silently degrades to HED jitter only.
STAIN_STATS = C.STAIN_STATS

# Ruifrok-Johnston H&E&DAB stain matrix (rows = stain RGB vectors), for fast vectorized HED jitter.
_RGB_FROM_HED = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]], np.float32)
_HED_FROM_RGB = np.linalg.inv(_RGB_FROM_HED).astype(np.float32)


# ----------------------------------------------------------------------------- geometric
def d4(rng):
    return int(rng.integers(4)), bool(rng.integers(2))


def apply_d4_img(img, k, flip):
    img = np.rot90(img, k)
    if flip:
        img = np.fliplr(img)
    return np.ascontiguousarray(img)


def apply_d4_grid(g, k, flip):
    g = np.rot90(g, k)
    if flip:
        g = np.fliplr(g)
    return np.ascontiguousarray(g)


# ----------------------------------------------------------------------------- stain: HED-jitter
def hed_jitter(rgb_u8, rng, sigma=0.05, bias=0.05):
    """Tellez-style HED jitter, vectorized: OD->HED, perturb each stain channel by
    a~U(1-s,1+s) (mult) and b~U(-bias,bias) (add), HED->OD->RGB."""
    h, w, _ = rgb_u8.shape
    I = rgb_u8.reshape(-1, 3).astype(np.float32)
    OD = -np.log((I + 1.0) / 256.0)
    stains = OD @ _HED_FROM_RGB
    a = (1.0 + rng.uniform(-sigma, sigma, 3)).astype(np.float32)
    b = rng.uniform(-bias, bias, 3).astype(np.float32)
    stains = stains * a + b
    OD2 = stains @ _RGB_FROM_HED
    I2 = np.exp(-OD2) * 256.0 - 1.0
    return np.clip(I2, 0, 255).astype(np.uint8).reshape(h, w, 3)


# ----------------------------------------------------------------------------- stain: RandStainNA (LAB)
def randstainna(rgb_u8, rng, stats, std_scale=1.0):
    """Normalize the window's LAB stats toward a target sampled from a fitted distribution (whole-set
    pool -> maximizes stain diversity / domain invariance)."""
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    out = np.empty_like(lab)
    for c in range(3):
        m_img, s_img = lab[..., c].mean(), lab[..., c].std() + 1e-6
        mm, ms = stats["mean"][c]      # (mu, sigma) of per-image channel means
        sm, ss = stats["std"][c]       # (mu, sigma) of per-image channel stds
        m_t = rng.normal(mm, ms * std_scale)
        s_t = max(1.0, rng.normal(sm, ss * std_scale))
        out[..., c] = (lab[..., c] - m_img) / s_img * s_t + m_t
    out = np.clip(out, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_LAB2RGB)


def load_stain_stats():
    if os.path.exists(STAIN_STATS):
        return json.load(open(STAIN_STATS))
    return None


# ----------------------------------------------------------------------------- photometric
def photometric(rgb_u8, rng, b=0.10, c=0.10, g=0.10):
    x = rgb_u8.astype(np.float32) / 255.0
    x = x * (1.0 + rng.uniform(-b, b))                       # brightness
    mean = x.mean()
    x = (x - mean) * (1.0 + rng.uniform(-c, c)) + mean       # contrast
    x = np.clip(x, 0, 1) ** (1.0 + rng.uniform(-g, g))       # gamma
    return np.clip(x * 255.0, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- full window aug
def _std_targets(stats, rng):
    """Sample RandStainNA target (mean,std) per channel and convert cv2-LAB stats -> standard CIELAB."""
    m, s = [], []
    for c in range(3):
        mc = rng.normal(stats["mean"][c][0], stats["mean"][c][1])
        sc = max(1.0, rng.normal(stats["std"][c][0], stats["std"][c][1]))
        if c == 0:                                    # L: cv2 0..255 -> 0..100
            m.append(mc * 100.0 / 255.0); s.append(sc * 100.0 / 255.0)
        else:                                         # a,b: cv2 +128 offset -> centered
            m.append(mc - 128.0); s.append(sc)
    return np.array(m, np.float32), np.array(s, np.float32)


def sample_aug_params(rng, stats, p_hed=0.9, p_rsna=0.8, p_photo=0.8, hed_sigma=0.06, hed_bias=0.06):
    """Sample ONE color-aug parameter set per window (applied identically to all scales on the GPU)."""
    ap = {}
    if rng.random() < p_hed:
        ap["hed_a"] = (1.0 + rng.uniform(-hed_sigma, hed_sigma, 3)).astype(np.float32)
        ap["hed_b"] = rng.uniform(-hed_bias, hed_bias, 3).astype(np.float32)
    if stats is not None and rng.random() < p_rsna:
        m, s = _std_targets(stats, rng); ap["rsna_m"] = m; ap["rsna_s"] = s
    if rng.random() < p_photo:
        ap["photo"] = np.array([1 + rng.uniform(-0.10, 0.10), 1 + rng.uniform(-0.10, 0.10),
                                1 + rng.uniform(-0.10, 0.10)], np.float32)
    return ap


def augment_window(rgb, grids, rng, stats=None, train=True):
    """Geometric D4 on the padded window + all label grids (cheap, CPU) and sample the per-window
    color-aug params. Color aug itself is applied on the GPU in the UNI2 service (fast).
    Returns (rgb_d4, grids_d4, aug_params)."""
    if not train:
        return rgb, grids, {}
    k, fl = d4(rng)
    rgb = apply_d4_img(rgb, k, fl)
    grids = {key: apply_d4_grid(v, k, fl) for key, v in grids.items()}
    return rgb, grids, sample_aug_params(rng, stats)


# ----------------------------------------------------------------------------- multi-scale tiling
def _tile_norm(img):
    """[s,s,3] u8 (s multiple of 224) -> tensor-ready [n,3,224,224] float32, plus (gh,gw)."""
    H, W = img.shape[:2]
    gh, gw = (H - TILE_PX) // TILE_PX + 1, (W - TILE_PX) // TILE_PX + 1
    arr = np.empty((gh * gw, TILE_PX, TILE_PX, 3), np.float32)
    t = 0
    for i in range(gh):
        for j in range(gw):
            p = img[i * TILE_PX:i * TILE_PX + TILE_PX, j * TILE_PX:j * TILE_PX + TILE_PX].astype(np.float32) / 255.0
            arr[t] = (p - IMAGENET_MEAN) / IMAGENET_STD
            t += 1
    return np.transpose(arr, (0, 3, 1, 2)), gh, gw


def margin_for(scales):
    """Padding (base px) each side so every base tile has a full co-centric crop at the largest FOV."""
    return (max(scales) - 1) * (TILE_PX // 2)


def to_scale_tiles_cocentric(rgb_pad, w_eff, margin, scales=(1, 2, 4)):
    """CO-CENTRIC nested FOVs: rgb_pad is the augmented window padded by
    `margin` on every side; the base grid is the centered w_eff x w_eff region. For each base tile
    (i,j) and each scale s, take a co-centric (s*224) px region CENTERED on that tile and downsample to
    224. -> list (one per scale, base first) of (tiles[w_eff*w_eff,3,224,224] f32, w_eff, w_eff)."""
    H = TILE_PX // 2
    out = []
    for s in scales:
        img = rgb_pad if s == 1 else cv2.resize(
            rgb_pad, (rgb_pad.shape[1] // s, rgb_pad.shape[0] // s), interpolation=cv2.INTER_AREA)
        Himg, Wimg = img.shape[:2]
        n = w_eff * w_eff
        crops = np.zeros((n, TILE_PX, TILE_PX, 3), np.uint8)            # uint8 HWC; normalize on GPU in the service
        t = 0
        for i in range(w_eff):
            cy = int(round((margin + i * TILE_PX + H) / s))
            y0 = min(max(0, cy - H), max(0, Himg - TILE_PX))
            for j in range(w_eff):
                cx = int(round((margin + j * TILE_PX + H) / s))
                x0 = min(max(0, cx - H), max(0, Wimg - TILE_PX))
                c = img[y0:y0 + TILE_PX, x0:x0 + TILE_PX]
                crops[t, :c.shape[0], :c.shape[1]] = c
                t += 1
        out.append((crops, w_eff, w_eff))
    return out


# ----------------------------------------------------------------------------- presets
# Color-augmentation strength, selected by the trainer's --aug flag. `std` is the finalized recipe
# and reproduces augment_window() above exactly; the others exist to probe stain robustness.
PRESETS = {
    "std":    dict(p_hed=0.90, p_rsna=0.80, p_photo=0.80, hed_sigma=0.06, hed_bias=0.06, photo=0.10),
    "heavy":  dict(p_hed=0.95, p_rsna=0.90, p_photo=0.90, hed_sigma=0.10, hed_bias=0.08, photo=0.16),
    "xheavy": dict(p_hed=1.00, p_rsna=0.95, p_photo=0.95, hed_sigma=0.14, hed_bias=0.10, photo=0.22),
    "none":   dict(p_hed=0.0, p_rsna=0.0, p_photo=0.0, hed_sigma=0.0, hed_bias=0.0, photo=0.0),
}


def augment_window_preset(rgb, grids, rng, stats=None, train=True, p_hed=0.9, p_rsna=0.8,
                          p_photo=0.8, hed_sigma=0.06, hed_bias=0.06, photo=0.10):
    """augment_window() with the magnitudes exposed. Same contract, same geometry, same
    scale-consistency guarantee: D4 on the CPU here, color parameters sampled here and applied on
    the GPU in backbone.Uni2Service._aug_gpu."""
    if not train:
        return rgb, grids, {}
    k, fl = d4(rng)
    rgb = apply_d4_img(rgb, k, fl)
    grids = {key: apply_d4_grid(v, k, fl) for key, v in grids.items()}
    ap = sample_aug_params(rng, stats, p_hed=p_hed, p_rsna=p_rsna, p_photo=p_photo,
                           hed_sigma=hed_sigma, hed_bias=hed_bias)
    # sample_aug_params fixes the photometric range at +/-0.10; widen it if the preset asks.
    if "photo" in ap and abs(photo - 0.10) > 1e-6:
        ap["photo"] = (1.0 + rng.uniform(-photo, photo, 3)).astype(np.float32)
    return rgb, grids, ap


# ----------------------------------------------------------------------------- stain-stat fitting
def fit_stain_stats(sampler, n=400, seed=0, out=STAIN_STATS):
    """Sample n windows, accumulate per-window LAB channel mean/std, store (mu,sigma) of each.
    Whole-set pool (domain-agnostic) for maximum stain diversity."""
    means = [[], [], []]
    stds = [[], [], []]
    got = 0
    while got < n:
        s = sampler.sample()
        if s is None:
            continue
        # use only tissue area for stats if available
        lab = cv2.cvtColor(s["rgb"], cv2.COLOR_RGB2LAB).astype(np.float32)
        for c in range(3):
            means[c].append(float(lab[..., c].mean()))
            stds[c].append(float(lab[..., c].std()))
        got += 1
    stats = {"mean": [[float(np.mean(means[c])), float(np.std(means[c]) + 1e-3)] for c in range(3)],
             "std": [[float(np.mean(stds[c])), float(np.std(stds[c]) + 1e-3)] for c in range(3)],
             "n": got}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(stats, open(out, "w"), indent=2)
    return stats


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Fit RandStainNA statistics for your own dataset.")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--n", type=int, default=400, help="windows to sample")
    ap.add_argument("--out", default=STAIN_STATS)
    a = ap.parse_args()
    import data as D
    from sampling import WindowSampler
    st = fit_stain_stats(WindowSampler(D.load_manifest(a.manifest), window=16, tumor_bias=0.0),
                         n=a.n, out=a.out)
    print(f"fitted on {st['n']} windows -> {a.out}")
    for i, ch in enumerate("Lab"):
        print(f"  {ch}: mean {st['mean'][i][0]:7.2f} +/- {st['mean'][i][1]:5.2f}   "
              f"std {st['std'][i][0]:6.2f} +/- {st['std'][i][1]:5.2f}")
