#!/usr/bin/env python3
"""Train one model.

    python src/train.py --manifest data/manifest.json --tag demo
    python src/train.py --manifest data/manifest.json --tag fold_p01 --holdout patient_01

What trains is the small context head in model.py. The backbone stays frozen, so every step is:
draw a tumor-biased window -> embed its tiles at four co-centric fields of view -> predict the whole
window's grid at once -> one masked loss over every valid tile in it.

`--holdout GROUP` removes every slide of that group from training AND from validation. That is the
unit of the leave-one-group-out protocol (crossval.py); with a manifest that groups slides by patient
it means no slide of the held-out patient is seen in any form, which is what makes the held-out
number honest.

`--val_frac 0` trains on everything and keeps the last epoch for deployment purposes.

Outputs land in runs/<tag>_<timestamp>/: best.pth, metrics.csv, args.json, summary.json.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import data as D
import augment as AUG
from sampling import WindowSampler
from backbone import Uni2Service
from model import MultiScaleGridContext, masked_bce_dice_w


def split_slides(slides, val_frac=0.15, seed=0):
    """Stratified train/validation split: `val_frac` of each source, from one shared RNG."""
    rng = np.random.default_rng(seed)
    by = {}
    for s in slides:
        by.setdefault(s["source"], []).append(s)
    tr, va = [], []
    for _, lst in by.items():
        idx = np.arange(len(lst))
        rng.shuffle(idx)
        n_val = 0 if val_frac <= 0 else max(1, round(len(lst) * val_frac))
        for j, i in enumerate(idx):
            (va if j < n_val else tr).append(lst[i])
    return tr, va


def window_to_tensors(s, svc, scales, train, rng, aug_kw, stats=None):
    """One sampled window -> (base grid, extra-scale grids, label grids) ready for the model."""
    grids = {"gt": s["gt"], "ignore": s["ignore"], "tissue": s["tissue"], "is_bg": s["is_bg"]}
    if train:
        rgb, grids, aug = AUG.augment_window_preset(s["rgb"], grids, rng, stats=stats, train=True, **aug_kw)
    else:
        rgb, grids, aug = AUG.augment_window(s["rgb"], grids, rng, stats=None, train=False)
    scale_tiles = AUG.to_scale_tiles_cocentric(rgb, s["tiles"], s["margin"], scales=scales)
    emb = svc.embed_grid(scale_tiles, tokens=False, aug=aug)

    def cw(a):
        return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).unsqueeze(0).float()

    base, extras = cw(emb[0]), [cw(e) for e in emb[1:]]
    h, w = base.shape[-2:]
    g = {k: torch.from_numpy(np.ascontiguousarray(grids[k][:h, :w])).unsqueeze(0).unsqueeze(0)
         for k in ("gt", "ignore", "tissue", "is_bg")}
    return base, extras, g


@torch.no_grad()
def build_val(val_slides, svc, scales, n, window, seed=12345):
    """A fixed set of embedded validation windows, so every epoch is scored on the same thing."""
    samp = WindowSampler(val_slides, window=window, tumor_bias=0.5, seed=seed,
                         balance=True, max_fov=max(scales))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        s = samp.sample()
        if s is not None:
            out.append(window_to_tensors(s, svc, scales, False, rng, {}))
    return out


@torch.no_grad()
def validate(model, val, device, use_tissue):
    """Pooled metrics over TISSUE tiles only."""
    model.eval()
    ys, ps = [], []
    for base, extras, g in val:
        logit = model(base.to(device), [e.to(device) for e in extras],
                      g["tissue"].float().to(device) if use_tissue else None)[0, 0].float().cpu().numpy()
        gt = g["gt"][0, 0].numpy()
        valid = (g["tissue"][0, 0].numpy().astype(bool) & ~g["ignore"][0, 0].numpy().astype(bool)
                 & ~g["is_bg"][0, 0].numpy().astype(bool) & np.isin(gt, [0, 1]))
        if valid.sum() < 5:
            continue
        ys.append(gt[valid].astype(int))
        ps.append(1.0 / (1.0 + np.exp(-logit[valid])))
    if not ys:
        return dict(auc=float("nan"), dice=float("nan"), sens=float("nan"), spec=float("nan"))
    Y, P = np.concatenate(ys), np.concatenate(ps)
    pred = (P > 0.5).astype(int)
    tp = int(((pred == 1) & (Y == 1)).sum()); tn = int(((pred == 0) & (Y == 0)).sum())
    fp = int(((pred == 1) & (Y == 0)).sum()); fn = int(((pred == 0) & (Y == 1)).sum())
    return dict(auc=float(roc_auc_score(Y, P)) if len(np.unique(Y)) == 2 else float("nan"),
                dice=2 * tp / max(1, 2 * tp + fp + fn),
                sens=tp / max(1, tp + fn), spec=tn / max(1, tn + fp))


def auto_pos_weight(train_slides):
    """Negative-to-positive tile ratio over the training pool."""
    n_tum = n_norm = 0
    for s in train_slides:
        try:
            gt, ignore, _, is_bg = D.full_grids(s)
        except Exception:
            continue
        valid = (~ignore) & (~is_bg)
        n_tum += int(((gt == 1) & valid).sum())
        n_norm += int(((gt == 0) & valid).sum())
    return max(0.25, min(8.0, n_norm / max(1, n_tum))), n_tum, n_norm


def get_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--tag", required=True, help="names the output directory under runs/")
    ap.add_argument("--holdout", default="", help="group to exclude entirely (leave-one-group-out)")
    # what the model sees
    ap.add_argument("--scales", default="1,2,4,8", help="co-centric fields of view, in tiles")
    ap.add_argument("--window", type=int, default=16, help="tiles per side of a training window")
    ap.add_argument("--tumor_bias", type=float, default=0.6)
    ap.add_argument("--aug", choices=list(AUG.PRESETS), default="std")
    # the head
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--n_blocks", type=int, default=8)
    ap.add_argument("--p", type=float, default=0.1)
    ap.add_argument("--use_tissue", type=int, default=1)
    # optimization
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--steps", type=int, default=300, help="windows per epoch")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--bg_weight", type=float, default=0.3, help="loss weight of background tiles")
    ap.add_argument("--focal_gamma", type=float, default=2.0)
    ap.add_argument("--pos_weight", type=float, default=-1.0, help=">0 overrides the automatic ratio")
    ap.add_argument("--bce_w", type=float, default=1.0)
    ap.add_argument("--dice_w", type=float, default=0.0, help="soft Dice; the finalized recipe is BCE only")
    # validation and bookkeeping
    ap.add_argument("--val_frac", type=float, default=0.15, help="0 -> train on everything, keep last epoch")
    ap.add_argument("--val_n", type=int, default=160)
    ap.add_argument("--val_every", type=int, default=2)
    ap.add_argument("--select", choices=["auc", "dice", "bal", "combo"], default="combo")
    ap.add_argument("--gpus", default="0", help="GPUs for the frozen backbone; the head trains on the first")
    ap.add_argument("--micro", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def main(argv=None):
    args = get_args(argv)
    scales = [int(x) for x in args.scales.split(",")]
    gpus = [int(x) for x in args.gpus.split(",")]
    device = torch.device(f"cuda:{gpus[0]}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    slides = D.labeled(D.load_manifest(args.manifest))
    if args.holdout:
        n0 = len(slides)
        slides = [s for s in slides if s["group"] != args.holdout]
        if len(slides) == n0:
            raise SystemExit(f"--holdout {args.holdout!r} matched no group; "
                             f"known groups: {', '.join(D.groups(slides))}")
        print(f"  holdout {args.holdout}: {n0} -> {len(slides)} slides")
    train, val = split_slides(slides, val_frac=args.val_frac, seed=args.seed)

    out = os.path.join(C.RUNS_DIR, f"{args.tag}_{time.strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(out, exist_ok=True)
    print(f"[{args.tag}] scales={scales} aug={args.aug} blocks={args.n_blocks} "
          f"bce_w={args.bce_w} dice_w={args.dice_w} train={len(train)} val={len(val)} -> {out}",
          flush=True)

    svc = Uni2Service(devices=gpus, micro=args.micro)
    stats = AUG.load_stain_stats()
    if stats is None:
        print("  WARNING: no stain statistics — color augmentation is HED jitter only. "
              f"Expected at {C.STAIN_STATS}; fit your own with `python src/augment.py --manifest ...`.", flush=True)
    if args.pos_weight > 0:
        pos_w_val, n_tum, n_norm = args.pos_weight, -1, -1
    else:
        pos_w_val, n_tum, n_norm = auto_pos_weight(train)
    pos_w = torch.tensor([pos_w_val], device=device)
    print(f"  pos_weight={pos_w_val:.2f} (tumor={n_tum} normal={n_norm})", flush=True)

    val_set = build_val(val, svc, scales, args.val_n, args.window) if val else []
    if not val_set:
        print("  NO VALIDATION SET: training on every slide, keeping the last epoch", flush=True)

    model = MultiScaleGridContext(d=args.d, n_scales=len(scales), n_blocks=args.n_blocks,
                                  p=args.p, use_tissue=bool(args.use_tissue)).to(device)
    print(f"  head: {sum(p.numel() for p in model.parameters()):,} trainable parameters", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    samp = WindowSampler(train, window=args.window, tumor_bias=args.tumor_bias,
                         seed=args.seed, balance=True, max_fov=max(scales))
    rng = np.random.default_rng(args.seed)

    json.dump(vars(args), open(os.path.join(out, "args.json"), "w"), indent=2)
    cf = open(os.path.join(out, "metrics.csv"), "w", newline="")
    cw = csv.writer(cf)
    cw.writerow(["epoch", "train_loss", "val_auc", "val_dice", "val_sens", "val_spec", "sel", "sec"])

    best, m = -1, dict(auc=float("nan"), dice=float("nan"), sens=float("nan"), spec=float("nan"))
    for ep in range(args.epochs):
        model.train()
        t0, run, used = time.time(), 0.0, 0
        opt.zero_grad()
        for step in range(args.steps):
            s = samp.sample()
            if s is None:
                continue
            base, extras, g = window_to_tensors(s, svc, scales, True, rng, AUG.PRESETS[args.aug], stats)
            gt = g["gt"].float().to(device)
            valid = (~g["ignore"].bool()).float().to(device)
            tis = g["tissue"].float().to(device)
            weight = torch.where(g["is_bg"].bool().to(device),
                                 torch.tensor(args.bg_weight, device=device),
                                 torch.tensor(1.0, device=device))
            logit = model(base.to(device), [e.to(device) for e in extras],
                          tis if args.use_tissue else None)
            loss = masked_bce_dice_w(logit, gt, valid, weight=weight, focal_gamma=args.focal_gamma,
                                     dice_w=args.dice_w, pos_weight=pos_w, bce_w=args.bce_w)
            (loss / args.accum).backward()
            run += float(loss.detach())
            used += 1
            if used % args.accum == 0 or step == args.steps - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
        sched.step()

        if val_set and ((ep + 1) % args.val_every == 0 or ep == args.epochs - 1):
            m = validate(model, val_set, device, bool(args.use_tissue))
        sel = {"auc": m["auc"], "dice": m["dice"],
               "bal": 0.5 * (m["sens"] + m["spec"]), "combo": m["auc"] + m["dice"]}[args.select]
        dt = time.time() - t0
        cw.writerow([ep + 1, f"{run / max(1, used):.4f}", f"{m['auc']:.4f}", f"{m['dice']:.4f}",
                     f"{m['sens']:.4f}", f"{m['spec']:.4f}", f"{sel:.4f}", f"{dt:.1f}"])
        cf.flush()
        print(f"  ep{ep + 1}/{args.epochs} loss={run / max(1, used):.4f} auc={m['auc']:.4f} "
              f"dice={m['dice']:.4f} sn={m['sens']:.4f} sp={m['spec']:.4f} ({dt:.0f}s)", flush=True)
        if sel == sel and sel > best:
            best = sel
            torch.save({"model": model.state_dict(), "args": vars(args), "scales": scales,
                        "epoch": ep + 1, "val": m, "sel": sel}, os.path.join(out, "best.pth"))

    if not val_set:
        torch.save({"model": model.state_dict(), "args": vars(args), "scales": scales,
                    "epoch": args.epochs, "val": m, "sel": float("nan")},
                   os.path.join(out, "best.pth"))
    json.dump({"tag": args.tag, "holdout": args.holdout, "best_sel": best,
               "n_train": len(train), "n_val": len(val),
               "val_slides": [s["id"] for s in val],
               "selection": ("last epoch (no validation set)" if not val_set
                             else f"best val {args.select} over {args.epochs} epochs"),
               "args": vars(args)}, open(os.path.join(out, "summary.json"), "w"), indent=2)
    cf.close()
    print(f"[{args.tag}] done -> {out}", flush=True)
    return out


if __name__ == "__main__":
    main()
