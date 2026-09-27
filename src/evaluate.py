#!/usr/bin/env python3
"""Score predictions against ground truth.

    python src/predict.py  --ckpt best.pth --manifest m.json --out preds/
    python src/evaluate.py --manifest m.json --pred preds/ --out results/

Scoring is separate from inference on purpose: inference needs GPUs and takes minutes per slide,
scoring is CPU-only and takes seconds, so a metric definition can be revised without re-running the
model. `preds/` is whatever predict.py wrote.

How things are scored:

  * The evaluation region is the whole tissue region. 
  * The optimal threshold is Youden's J.
  * Denominators differ by metric. AUC, sensitivity and every @opt metric are averaged over
    tumor-bearing units only, because they are undefined without a positive; specificity and
    accuracy are averaged over ALL units. Report the denominator with the number.
  * A unit is a group, and also a slide. Both tables are written.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D

METRICS = ["AUC", "Acc", "Sens", "Spec", "Dice", "IoU"]


def metrics_at(y, s, thr):
    pred = s >= thr
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    tn = int((~pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
    n, pos = int(len(y)), int((y == 1).sum())
    sens, spec = tp / max(1, tp + fn), tn / max(1, tn + fp)
    both = pos > 0 and pos < n
    return dict(thr=float(thr), TP=tp, FP=fp, TN=tn, FN=fn, n=n, pos=pos,
                AUC=float(roc_auc_score(y, s)) if both else float("nan"),
                Acc=(tp + tn) / max(1, n), Sens=sens, Spec=spec,
                Dice=2 * tp / max(1, 2 * tp + fp + fn), IoU=tp / max(1, tp + fp + fn))


def youden_opt(y, s):
    """The threshold maximizing sensitivity + specificity."""
    fpr, tpr, thr = roc_curve(y, s)
    t = thr[int(np.argmax(tpr - fpr))]
    if not np.isfinite(t):
        t = float(np.clip(s.max(), 0.0, 1.0))
    return float(t), fpr, tpr


def score_unit(y, s, out_dir=None):
    """Metrics at 0.5 and, if the unit has both classes, at its optimal threshold."""
    res = {"at_0.5": metrics_at(y, s, 0.5), "at_opt": None}
    if 0 < int((y == 1).sum()) < len(y):
        t, fpr, tpr = youden_opt(y, s)
        res["at_opt"] = metrics_at(y, s, t)
        if out_dir:
            np.savez_compressed(os.path.join(out_dir, "roc_data.npz"),
                                y_true=y.astype(np.uint8), y_score=s.astype(np.float32),
                                fpr=fpr, tpr=tpr)
    return res


def save_masks(prob, gt, region, thr, path):
    """A color image of TP / FP / TN / FN over the evaluation region, one pixel per tile."""
    import cv2
    rgb = np.zeros(prob.shape + (3,), np.uint8)
    pred = (prob >= thr) & region
    pos = (gt == 1) & region
    rgb[region & pred & pos] = (217, 26, 166)          # TP
    rgb[region & pred & ~pos] = (51, 140, 217)         # FP
    rgb[region & ~pred & pos] = (255, 166, 0)          # FN
    rgb[region & ~pred & ~pos] = (224, 224, 224)       # TN
    cv2.imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def collect(slides, pred_dir, out_dir):
    """Per-slide scoring. -> [record], each with the flattened y/score for pooling."""
    records = []
    for s in D.labeled(slides):
        p = os.path.join(pred_dir, D._safe(s["id"]), "prob.npy")
        if not os.path.exists(p):
            print(f"  {s['id']:24s} no prediction at {p} — skipped")
            continue
        prob = np.load(p).astype(np.float32)
        gt, ignore, tissue, _ = D.full_grids(s)
        h, w = min(prob.shape[0], gt.shape[0]), min(prob.shape[1], gt.shape[1])
        prob, gt, tissue = prob[:h, :w], gt[:h, :w], tissue[:h, :w]
        region = tissue                                  # indeterminate stays in, as a negative
        y, sc = gt[region].astype(int), prob[region]
        if len(y) < 5:
            print(f"  {s['id']:24s} too little tissue — skipped")
            continue
        d = os.path.join(out_dir, D._safe(s["id"]))
        os.makedirs(d, exist_ok=True)
        res = score_unit(y, sc, d)
        save_masks(prob, gt, region, 0.5, os.path.join(d, "masks_thr0.5.png"))
        if res["at_opt"]:
            save_masks(prob, gt, region, res["at_opt"]["thr"], os.path.join(d, "masks_thropt.png"))
        json.dump(res, open(os.path.join(d, "metrics.json"), "w"), indent=2)
        records.append(dict(id=s["id"], group=s["group"], domain=s["domain"], y=y, s=sc, res=res))
        m = res["at_0.5"]
        print(f"  {s['id']:24s} n={m['n']:7d} pos={m['pos']:6d} AUC={m['AUC']:.3f} "
              f"Sens@.5={m['Sens']:.3f} Spec@.5={m['Spec']:.3f}")
    return records


def average(units):
    """Cohort means, with the denominator rule: AUC / Sens / every @opt over tumor-bearing units,
    Spec and Acc over all. -> (means dict, n_all, n_tumor_bearing)."""
    out, bearing = {}, [u for u in units if u["res"]["at_0.5"]["pos"] > 0]
    for m in METRICS:
        vals05 = [u["res"]["at_0.5"][m] for u in (units if m in ("Acc", "Spec") else bearing)]
        vals05 = [v for v in vals05 if v == v]
        out[f"{m}@0.5"] = float(np.mean(vals05)) if vals05 else float("nan")
        if m != "AUC":
            opt = [u["res"]["at_opt"][m] for u in bearing if u["res"]["at_opt"]]
            out[f"{m}@opt"] = float(np.mean(opt)) if opt else float("nan")
    return out, len(units), len(bearing)


def pool_by_group(records):
    """All of a group's slides concatenated into one ROC."""
    by = {}
    for r in records:
        by.setdefault(r["group"], []).append(r)
    units = []
    for g, rs in by.items():
        y = np.concatenate([r["y"] for r in rs])
        s = np.concatenate([r["s"] for r in rs])
        units.append(dict(id=g, group=g, res=score_unit(y, s), n_slides=len(rs)))
    return units


def write_table(path, units):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["unit", "n", "pos"] + [f"{m}@0.5" for m in METRICS]
                   + ["opt_thr"] + [f"{m}@opt" for m in METRICS if m != "AUC"])
        for u in sorted(units, key=lambda u: u["id"]):
            a, b = u["res"]["at_0.5"], u["res"]["at_opt"]
            w.writerow([u["id"], a["n"], a["pos"]] + [f"{a[m]:.4f}" for m in METRICS]
                       + ([f"{b['thr']:.4f}"] + [f"{b[m]:.4f}" for m in METRICS if m != "AUC"]
                          if b else [""] * len(METRICS)))


def summary_md(per_group, per_slide, out):
    g, ng, ngb = average(per_group)
    s, ns, nsb = average(per_slide)
    L = ["# Results", "",
         "Evaluation region = tissue; indeterminate tiles are kept and counted as normal negatives.",
         "Optimal threshold = Youden's J, per unit. AUC, sensitivity and every @opt metric are",
         "averaged over tumor-bearing units only; specificity and accuracy over all units.", "",
         f"## Per group (n={ng}, tumor-bearing={ngb})", "",
         "| metric | @0.5 | @opt |", "|---|---|---|"]
    for m in METRICS:
        L.append(f"| {m} | {g[f'{m}@0.5']:.3f} | " + (f"{g[f'{m}@opt']:.3f} |" if m != "AUC" else " |"))
    L += ["", f"## Per slide (n={ns}, tumor-bearing={nsb})", "",
          "| metric | @0.5 | @opt |", "|---|---|---|"]
    for m in METRICS:
        L.append(f"| {m} | {s[f'{m}@0.5']:.3f} | " + (f"{s[f'{m}@opt']:.3f} |" if m != "AUC" else " |"))
    L += ["", "Per-unit numbers: `metrics_per_group.csv`, `metrics_per_slide.csv`.",
          "Raw y_true / y_score per slide: `<slide>/roc_data.npz` — re-plot or re-threshold freely.", ""]
    open(os.path.join(out, "SUMMARY.md"), "w").write("\n".join(L))
    return g, s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pred", required=True, help="directory written by predict.py")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    slides = D.load_manifest(a.manifest)
    records = collect(slides, a.pred, a.out)
    if not records:
        raise SystemExit("nothing scored — did predict.py write to --pred?")
    per_group = pool_by_group(records)
    write_table(os.path.join(a.out, "metrics_per_group.csv"), per_group)
    write_table(os.path.join(a.out, "metrics_per_slide.csv"), records)
    g, _ = summary_md(per_group, records, a.out)
    print(f"\n{len(records)} slide(s) in {len(per_group)} group(s)")
    print(f"  per group: AUC {g['AUC@0.5']:.3f} | Sens@opt {g['Sens@opt']:.3f} "
          f"| Spec@opt {g['Spec@opt']:.3f} | Dice@opt {g['Dice@opt']:.3f}")
    print(f"-> {os.path.join(a.out, 'SUMMARY.md')}")


if __name__ == "__main__":
    main()
