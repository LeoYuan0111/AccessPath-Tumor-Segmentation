#!/usr/bin/env python3
"""Everything that is a constant, a threshold or a location, in one file.

Run it to see what resolves where:

    python src/config.py

The two large things live outside the repository and are set by environment variable:

    UNI2_CKPT    the frozen UNI2-h backbone (2.7 GB)   default <repo>/weights/uni2h.pth
    DATA_ROOT    where relative manifest paths resolve  default <repo>/data

"""
import os

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(SRC_DIR)


def _env(name, default):
    return (os.environ.get(name, "") or "").strip() or default


# --------------------------------------------------------------------------- geometry
TARGET_MPP = 1.1                  # microns per pixel of input images
TILE_PX = 224                     # tile width in pixels
Q = 4                             # label masks are rasterized at 1/Q resolution, for speed and memory
TILE_UM = TILE_PX * TARGET_MPP    # 246.4 um
TILE_MM2 = (TILE_UM / 1000.0) ** 2

# --------------------------------------------------------------------------- per-tile label rules
# A tile's label is decided by what fraction of it each mask covers.
TAU_TISSUE = 0.10                 # >= this fraction of tissue  -> the tile counts as tissue
TAU_TUM = 0.25                    # >= this fraction of the tile's TISSUE is tumor -> tumor
TAU_IGNORE = 0.50                 # >  this fraction ignored    -> the tile is excluded entirely

# Bump when the meaning of a cached mask changes, so a stale cache can never be silently reused.
LABEL_SCHEMA = 1

# --------------------------------------------------------------------------- locations
DATA_ROOT = _env("DATA_ROOT", os.path.join(REPO_DIR, "data"))
UNI2_CKPT = _env("UNI2_CKPT", os.path.join(REPO_DIR, "weights", "uni2h.pth"))
STAIN_STATS = _env("STAIN_STATS", os.path.join(REPO_DIR, "assets", "stain_stats.json"))
CACHE_ROOT = _env("CACHE_ROOT", os.path.join(REPO_DIR, "cache"))
RUNS_DIR = _env("RUNS_DIR", os.path.join(REPO_DIR, "runs"))


def resolve(path):
    """A manifest path -> an absolute path. Relative entries resolve against $DATA_ROOT, so a
    manifest is portable between machines and only one variable moves."""
    return path if os.path.isabs(path) else os.path.join(DATA_ROOT, path)


if __name__ == "__main__":
    print(f"repo        {REPO_DIR}")
    print(f"geometry    {TARGET_MPP} um/px, {TILE_PX} px tiles -> {TILE_UM:.1f} um, {TILE_MM2:.4f} mm2/tile")
    print(f"thresholds  tissue>={TAU_TISSUE}  tumor>={TAU_TUM}  ignore>{TAU_IGNORE}\n")
    for name in ("DATA_ROOT", "UNI2_CKPT", "STAIN_STATS", "CACHE_ROOT", "RUNS_DIR"):
        p = globals()[name]
        print(f"  [{'ok ' if os.path.exists(p) else '   '}] {name:12s} {p}")
