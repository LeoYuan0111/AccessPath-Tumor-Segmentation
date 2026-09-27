#!/usr/bin/env python3
"""Apply one model to whole slides and output a tumor probability per 224 x 224 tile.

    python src/predict.py --ckpt runs/demo_*/best.pth --manifest data/manifest.json --out preds/
    python src/predict.py --ckpt best.pth --manifest m.json --slides case_001 case_002 --out preds/

Per slide, into <out>/<id>/:
    prob.npy       float16 [gh, gw] tumor probability, one value per tile
    prob.png       that map as an image, one pixel per tile
    overlay.png    slide thumbnail with the probability over tissue
    summary.json   grid size, tissue extent, predicted tumor area in mm^2

"""
import argparse
import json
import os
import sys

import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import data as D
from backbone import Uni2Service
from model import MultiScaleGridContext


def load_model(ckpt, device):
    """A trained head from a checkpoint."""
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    a, scales = ck["args"], ck.get("scales", [1, 2, 4, 8])
    m = MultiScaleGridContext(d=a.get("d", 256), n_scales=len(scales), n_blocks=a.get("n_blocks", 8),
                              use_tissue=bool(a.get("use_tissue", 1))).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, scales, bool(a.get("use_tissue", 1))


@torch.no_grad()
def embed_slide(slide, scales, svc, chunk=1024, progress=None):
    """Every tile of the slide, embedded at each co-centric field of view."""
    P = C.TILE_PX
    rgb = np.asarray(np.load(D.image_path(slide), mmap_mode="r"))
    h, w = rgb.shape[:2]
    gh, gw = max(1, (h - P) // P + 1), max(1, (w - P) // P + 1)
    margin = (max(scales) - 1) * (P // 2)
    padded = cv2.copyMakeBorder(rgb, margin, margin, margin, margin, cv2.BORDER_REFLECT_101)
    coords = [(i, j) for i in range(gh) for j in range(gw)]
    half, grids = P // 2, []
    for s in scales:
        img = padded if s == 1 else cv2.resize(padded, (padded.shape[1] // s, padded.shape[0] // s),
                                               interpolation=cv2.INTER_AREA)
        ih, iw = img.shape[:2]
        grid = np.zeros((gh, gw, 1536), np.float16)
        for b in range(0, len(coords), chunk):
            ck = coords[b:b + chunk]
            crops = np.zeros((len(ck), P, P, 3), np.uint8)
            for t, (i, j) in enumerate(ck):
                cy = min(max(0, int(round((margin + i * P + half) / s)) - half), max(0, ih - P))
                cx = min(max(0, int(round((margin + j * P + half) / s)) - half), max(0, iw - P))
                c = img[cy:cy + P, cx:cx + P]
                crops[t, :c.shape[0], :c.shape[1]] = c
            emb = svc.embed(crops, tokens=False)
            for t, (i, j) in enumerate(ck):
                grid[i, j] = emb[t]
            if progress:
                progress(s, min(b + chunk, len(coords)), len(coords))
        grids.append(grid)
    return grids


@torch.no_grad()
def predict_slide(slide, model, scales, use_tissue, svc, device, progress=None):
    """-> (prob [gh, gw] float, tissue [gh, gw] bool)."""
    grids = embed_slide(slide, scales, svc, progress=progress)
    _, _, tissue, _ = D.full_grids(slide)
    to_cw = lambda a: torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).unsqueeze(0).float().to(device)
    base = to_cw(grids[0])
    extras = [to_cw(g) for g in grids[1:]]
    h = min(base.shape[-2], tissue.shape[0])
    w = min(base.shape[-1], tissue.shape[1])
    base = base[:, :, :h, :w]
    tis = (torch.from_numpy(tissue[:h, :w].astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
           if use_tissue else None)
    logit = model(base, extras, tis)[0, 0].float().cpu().numpy()
    return 1.0 / (1.0 + np.exp(-logit)), tissue[:h, :w]


def write_outputs(slide, prob, tissue, out_dir, thr=0.5):
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "prob.npy"), prob.astype(np.float16))
    heat = (np.clip(prob, 0, 1) * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(out_dir, "prob.png"), heat)

    thumb = np.asarray(np.load(D.image_path(slide), mmap_mode="r")[::16, ::16])
    color = cv2.applyColorMap(cv2.resize(heat, (thumb.shape[1], thumb.shape[0]),
                                          interpolation=cv2.INTER_NEAREST), cv2.COLORMAP_JET)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    mask = cv2.resize(tissue.astype(np.uint8), (thumb.shape[1], thumb.shape[0]),
                      interpolation=cv2.INTER_NEAREST)[:, :, None].astype(bool)
    overlay = np.where(mask, (0.55 * thumb + 0.45 * color).astype(np.uint8), thumb)
    cv2.imwrite(os.path.join(out_dir, "overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    n_tissue = int(tissue.sum())
    n_pos = int(((prob >= thr) & tissue).sum())
    summary = dict(id=slide["id"], grid=list(prob.shape), threshold=thr,
                   tissue_tiles=n_tissue, tissue_mm2=round(n_tissue * C.TILE_MM2, 2),
                   predicted_tumor_tiles=n_pos, predicted_tumor_mm2=round(n_pos * C.TILE_MM2, 2),
                   predicted_tumor_fraction=round(n_pos / max(1, n_tissue), 4),
                   mean_probability_on_tissue=round(float(prob[tissue].mean()) if n_tissue else 0.0, 4))
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=2)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--slides", nargs="*", help="slide ids; default every slide in the manifest")
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--gpus", default="0")
    a = ap.parse_args(argv)

    slides = D.load_manifest(a.manifest)
    if a.slides:
        want = set(a.slides)
        slides = [s for s in slides if s["id"] in want]
        missing = want - {s["id"] for s in slides}
        if missing:
            raise SystemExit(f"not in the manifest: {sorted(missing)}")

    gpus = [int(x) for x in a.gpus.split(",")]
    device = torch.device(f"cuda:{gpus[0]}" if torch.cuda.is_available() else "cpu")
    model, scales, use_tissue = load_model(a.ckpt, device)
    svc = Uni2Service(devices=gpus)
    for s in slides:
        prob, tissue = predict_slide(s, model, scales, use_tissue, svc, device)
        summary = write_outputs(s, prob, tissue, os.path.join(a.out, D._safe(s["id"])), a.thr)
        print(f"  {s['id']:24s} grid={summary['grid']} tissue={summary['tissue_mm2']} mm2  "
              f"predicted tumor={summary['predicted_tumor_mm2']} mm2", flush=True)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
