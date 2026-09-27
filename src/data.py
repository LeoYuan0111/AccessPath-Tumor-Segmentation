#!/usr/bin/env python3
"""The data interface: a manifest of slides in, cached per-tile ground truth out.

THE MANIFEST is a JSON list. One entry per whole-slide image:

    [
      {
        "id":     "case_001",                  # unique; names every output for this slide
        "image":  "slides/case_001.npy",       # uint8 RGB. .npy, or anything tifffile/OpenCV reads
        "mpp":    0.5,                          # microns per pixel of `image`
        "tumor":  "masks/case_001_tumor.png",   # binary, same pixel grid as `image`
        "ignore": "masks/case_001_ignore.png",  # optional: regions excluded from loss and metrics
        "normal": "masks/case_001_normal.png",  # optional: see `fully_annotated`
        "group":  "patient_01",                 # optional: unit for leave-one-group-out
        "domain": "he",                         # "he" or "virtual_he"; picks the tissue-mask rule
        "source": "cohort_a",                   # optional: sampling is balanced across sources
        "fully_annotated": true                 # optional, default true
      }
    ]

BUILDING THE CACHE resamples every slide to 1.1 um/px once and rasterizes its masks:

    python src/data.py --manifest data/manifest.json --build

"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

QP = C.TILE_PX // C.Q                  # one tile, measured in Q-space pixels (=56)


# --------------------------------------------------------------------------- manifest
DEFAULTS = {"mpp": C.TARGET_MPP, "domain": "he", "fully_annotated": True, "tumor": None,
            "ignore": None, "normal": None, "group": None, "source": None}


def load_manifest(path):
    entries = json.load(open(path))
    if not isinstance(entries, list):
        raise ValueError(f"{path}: a manifest is a JSON list of slide objects")
    out, seen = [], set()
    for i, e in enumerate(entries):
        if "id" not in e or "image" not in e:
            raise ValueError(f"{path}[{i}]: every entry needs at least 'id' and 'image'")
        unknown = set(e) - set(DEFAULTS) - {"id", "image"}
        if unknown:
            raise ValueError(f"{path}[{i}] ({e['id']}): unknown field(s) {sorted(unknown)}")
        if e["id"] in seen:
            raise ValueError(f"{path}: duplicate id {e['id']!r}")
        seen.add(e["id"])
        s = dict(DEFAULTS, **e)
        if s["domain"] not in ("he", "virtual_he"):
            raise ValueError(f"{e['id']}: domain must be 'he' or 'virtual_he', not {s['domain']!r}")
        if float(s["mpp"]) <= 0:
            raise ValueError(f"{e['id']}: mpp must be positive")
        s["group"] = s["group"] or s["id"]        # ungrouped slides are their own group
        s["source"] = s["source"] or s["domain"]  # sampling is balanced across sources
        out.append(s)
    return out


def labeled(slides):
    return [s for s in slides if s["tumor"]]


def groups(slides):
    """Ordered unique group names."""
    seen, out = set(), []
    for s in slides:
        if s["group"] not in seen:
            seen.add(s["group"]); out.append(s["group"])
    return out


# --------------------------------------------------------------------------- reading
def _imread(path):
    """Any RGB image -> uint8 [H, W, 3]. .npy is memory-mapped; everything else goes through
    tifffile (pyramidal TIFF, OME-TIFF) or OpenCV."""
    path = C.resolve(path)
    if path.endswith(".npy"):
        return np.load(path, mmap_mode="r")
    if path.endswith((".tif", ".tiff")):
        import tifffile
        a = tifffile.imread(path)
    else:
        a = cv2.imread(path, cv2.IMREAD_COLOR)
        if a is None:
            raise FileNotFoundError(f"cannot read {path}")
        a = cv2.cvtColor(a, cv2.COLOR_BGR2RGB)
    if a.ndim == 2:
        a = np.repeat(a[:, :, None], 3, 2)
    return np.ascontiguousarray(a[:, :, :3].astype(np.uint8))


def _maskread(path, hq, wq):
    """A binary mask at the image's own resolution -> bool [hq, wq] in Q-space.

    Downsampling is by AREA and then thresholded at half coverage, so a structure thinner than a
    Q-pixel survives if it covers most of one and vanishes if it does not."""
    if not path:
        return np.zeros((hq, wq), bool)
    path = C.resolve(path)
    m = np.load(path, mmap_mode="r") if path.endswith(".npy") else cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(f"cannot read mask {path}")
    m = (np.asarray(m) > 0).astype(np.float32)
    if m.shape[:2] != (hq, wq):
        m = cv2.resize(m, (wq, hq), interpolation=cv2.INTER_AREA)
    return m >= 0.5


def _fingerprint(slide):
    """md5 over everything that determines this slide's labels, so re-annotating one invalidates it."""
    h = hashlib.md5()
    h.update(json.dumps({k: slide[k] for k in ("mpp", "domain", "fully_annotated")},
                        sort_keys=True).encode())
    for key in ("image", "tumor", "ignore", "normal"):
        p = slide[key]
        h.update((key + "|" + str(p)).encode())
        if p and os.path.exists(C.resolve(p)):
            st = os.stat(C.resolve(p))
            h.update(f"{st.st_size}|{int(st.st_mtime)}".encode())
    return h.hexdigest()


# --------------------------------------------------------------------------- tissue
AP_MEAN_SAT = 0.10       # virtual H&E: a tile is background if its MEAN saturation is below this
HE_SAT = 0.08            # real H&E: a pixel is tissue if its saturation is at least this


def tissue_mask(rgb_q, domain="he", close_frac=0.15):
    """Tissue/background from the pixels, in Q-space."""
    hsv = cv2.cvtColor(rgb_q, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    if domain == "virtual_he":
        hq, wq = sat.shape
        gh, gw = max(1, hq // QP), max(1, wq // QP)
        tile_mean = cv2.resize(sat, (gw, gh), interpolation=cv2.INTER_AREA)
        tile_tis = (tile_mean >= AP_MEAN_SAT).astype(np.uint8)
        return cv2.resize(tile_tis, (wq, hq), interpolation=cv2.INTER_NEAREST) > 0
    m = (sat >= HE_SAT).astype(np.uint8)
    k = max(3, int(round(QP * close_frac)) | 1)   
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    ff = (m * 255).astype(np.uint8)                       # fill holes not connected to the border
    cv2.floodFill(ff, np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8), (0, 0), 255)
    return ((m * 255) | cv2.bitwise_not(ff)) > 0


# --------------------------------------------------------------------------- per-tile ground truth
def _pool(mask_q, gh, gw):
    """Fraction of each tile covered by a Q-space mask -> (gh, gw) floats."""
    return cv2.resize(mask_q.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)


def tile_grids(mb, tau_tissue=C.TAU_TISSUE, tau_tum=C.TAU_TUM, tau_ignore=C.TAU_IGNORE):
    """Q-space masks -> per-tile (gt uint8, ignore bool, tissue bool, is_bg bool).
      * tumor is measured over the tile's TISSUE, not over the whole tile, so contour ink bleeding
        onto empty slide cannot create a tumor label on background;
      * background tiles become NEGATIVES rather than being dropped — a dropped tile can never be
        recovered as a detection at inference;
      * on a partially annotated slide, tissue with no annotation on it becomes `ignore`, never a
        negative.
    Training uses valid = ~ignore."""
    gh, gw = mb["gh"], mb["gw"]
    sf = _pool(mb["tissue"], gh, gw)
    tt = _pool(mb["tumor"] & mb["tissue"], gh, gw)
    igf = _pool(mb["ignore"], gh, gw)
    nf = _pool(mb["normal"], gh, gw)
    tum_on_tissue = tt / np.maximum(sf, 1e-6)
    tissue = sf >= tau_tissue
    ignore = igf > tau_ignore
    tumor = tissue & (~ignore) & (tum_on_tissue >= tau_tum)
    is_bg = (~tissue) & (~ignore) & (~tumor)
    normal_ok = tissue & (~tumor) & (~ignore) & (mb["fully_annotated"] | (nf > 0))
    unlabeled = tissue & (~tumor) & (~ignore) & (~normal_ok)
    ignore = ignore | unlabeled
    return tumor.astype(np.uint8), ignore, tissue, is_bg


# --------------------------------------------------------------------------- cache
def slide_dir():
    return os.path.join(C.CACHE_ROOT, "slides")


def label_dir():
    return os.path.join(C.CACHE_ROOT, "labels")


def _safe(sid):
    import re
    return re.sub(r"[^A-Za-z0-9._-]+", "_", sid).strip("_")


def image_path(slide):
    """The cached 1.1 um/px copy of this slide."""
    return os.path.join(slide_dir(), _safe(slide["id"]) + ".npy")


def _stage_image(slide):
    """Write the slide as a memory-mappable uint8 [H, W, 3] .npy at exactly 1.1 um/px."""
    dst = image_path(slide)
    os.makedirs(slide_dir(), exist_ok=True)
    src = C.resolve(slide["image"])
    f = float(slide["mpp"]) / C.TARGET_MPP
    if src.endswith(".npy") and abs(f - 1.0) <= 1e-3:
        if os.path.exists(dst):
            os.remove(dst)
        try:
            os.link(src, dst)
        except OSError:
            import shutil
            shutil.copy2(src, dst)
        return dst
    rgb = np.asarray(_imread(src))
    if abs(f - 1.0) > 1e-3:
        h, w = rgb.shape[:2]
        rgb = cv2.resize(rgb, (max(1, round(w * f)), max(1, round(h * f))),
                         interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
    np.save(dst, np.ascontiguousarray(rgb))
    return dst


def build_masks(slide, rgb=None):
    """Q-space masks + grid dimensions for one slide."""
    if rgb is None:
        rgb = np.load(image_path(slide), mmap_mode="r")
    h, w = rgb.shape[:2]
    hq, wq = max(1, h // C.Q), max(1, w // C.Q)
    rgb_q = cv2.resize(np.asarray(rgb), (wq, hq), interpolation=cv2.INTER_AREA)
    return dict(tumor=_maskread(slide["tumor"], hq, wq),
                normal=_maskread(slide["normal"], hq, wq),
                ignore=_maskread(slide["ignore"], hq, wq),
                tissue=tissue_mask(rgb_q, slide["domain"]),
                H=h, W=w, Hq=hq, Wq=wq,
                gh=max(1, (h - C.TILE_PX) // C.TILE_PX + 1),
                gw=max(1, (w - C.TILE_PX) // C.TILE_PX + 1),
                fully_annotated=bool(slide["fully_annotated"]))


def build_cache(slide, force=False):
    """Stage the image and rasterize the masks."""
    os.makedirs(label_dir(), exist_ok=True)
    pre = os.path.join(label_dir(), _safe(slide["id"]))
    fp = _fingerprint(slide)
    was = None
    if not force and os.path.exists(pre + "__meta.json"):
        try:
            m = json.load(open(pre + "__meta.json"))
        except Exception:
            m = {}
        if m.get("schema") == C.LABEL_SCHEMA and m.get("fingerprint") == fp:
            return "skip"
        was = f"schema={m.get('schema')}" if m.get("schema") != C.LABEL_SCHEMA else "inputs changed"
    _stage_image(slide)
    mb = build_masks(slide)
    for nm in ("tumor", "normal", "ignore", "tissue"):
        np.save(pre + f"__{nm}.npy", mb[nm].astype(np.uint8))
    coords = np.argwhere(mb["tumor"] & mb["tissue"]).astype(np.int32)
    if len(coords) > 4000:        # enough to seed tumor-biased sampling; caps memory on dense slides
        coords = coords[np.random.default_rng(0).choice(len(coords), 4000, replace=False)]
    np.save(pre + "__tumcoords.npy", coords)
    json.dump(dict(id=slide["id"], group=slide["group"], domain=slide["domain"],
                   source=slide["source"],
                   H=mb["H"], W=mb["W"], Hq=mb["Hq"], Wq=mb["Wq"], gh=mb["gh"], gw=mb["gw"],
                   fully_annotated=mb["fully_annotated"], labeled=bool(slide["tumor"]),
                   n_tumor_seeds=int(len(coords)), schema=C.LABEL_SCHEMA, fingerprint=fp),
              open(pre + "__meta.json", "w"), indent=1)
    gt, ign, tis, bg = tile_grids(mb)
    lead = f"rebuilt ({was}) " if was else "built "
    return (f"{lead}grid={gt.shape} tissue={int(tis.sum())} tumor={int((gt == 1).sum())} "
            f"ignore={int(ign.sum())}")


def load_meta(slide):
    """The cached metadata, refusing anything stale."""
    p = os.path.join(label_dir(), _safe(slide["id"]) + "__meta.json")
    if not os.path.exists(p):
        raise RuntimeError(f"{slide['id']}: no label cache. Run  python src/data.py --manifest ... --build")
    m = json.load(open(p))
    if m.get("schema") != C.LABEL_SCHEMA:
        raise RuntimeError(f"{slide['id']}: label cache is schema {m.get('schema')}, this code is "
                           f"{C.LABEL_SCHEMA}. Rebuild it.")
    if m.get("fingerprint") != _fingerprint(slide):
        raise RuntimeError(f"{slide['id']}: the image or a mask has changed since the cache was "
                           f"built. Rebuild it — do not trust these labels.")
    return m


def open_masks(slide):
    pre = os.path.join(label_dir(), _safe(slide["id"]))
    return {nm: np.load(pre + f"__{nm}.npy", mmap_mode="r")
            for nm in ("tumor", "normal", "ignore", "tissue")}


def full_grids(slide):
    """Per-tile gt / ignore / tissue / is_bg for a WHOLE slide — what evaluation scores against."""
    meta = load_meta(slide)
    gh, gw = meta["gh"], meta["gw"]
    pre = os.path.join(label_dir(), _safe(slide["id"]))
    # Crop to the exact tiled extent BEFORE pooling, so every tile spans exactly TILE_PX pixels and no
    # edge tile is computed from a partial footprint.
    qh, qw = gh * QP, gw * QP
    M = {nm: np.asarray(np.load(pre + f"__{nm}.npy"))[:qh, :qw].astype(bool)
         for nm in ("tumor", "normal", "ignore", "tissue")}
    return tile_grids(dict(M, gh=gh, gw=gw, fully_annotated=meta["fully_annotated"]))



def main():
    ap = argparse.ArgumentParser(description="Build or inspect the label cache for a manifest.")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--build", action="store_true", help="stage images and rasterize masks")
    ap.add_argument("--force", action="store_true", help="rebuild even if nothing changed")
    ap.add_argument("--only", nargs="*", help="restrict to these slide ids")
    a = ap.parse_args()

    slides = load_manifest(a.manifest)
    if a.only:
        slides = [s for s in slides if s["id"] in set(a.only)]
    print(f"{len(slides)} slide(s), {len(groups(slides))} group(s), "
          f"{len(labeled(slides))} labeled\n")
    for s in slides:
        if a.build:
            try:
                print(f"  {s['id']:28s} {build_cache(s, a.force)}")
            except Exception as e:
                print(f"  {s['id']:28s} ERROR {type(e).__name__}: {e}")
        else:
            try:
                m = load_meta(s)
                print(f"  {s['id']:28s} cached  grid={m['gh']}x{m['gw']}  group={m['group']}")
            except Exception as e:
                print(f"  {s['id']:28s} {type(e).__name__}: {str(e).splitlines()[0]}")


if __name__ == "__main__":
    main()
