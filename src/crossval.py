#!/usr/bin/env python3
"""Leave-one-group-out cross-validation:

    python src/crossval.py --manifest data/manifest.json --tag loo

For each group in the manifest, a model is trained on every slide except that group's, and then
evaluates that group's slides — which it has never seen. With a manifest that groups slides
by patient, that is leave-one-patient-out, which was reported in the paper.

The models this produces are for evaluation purposes. 
Once you finalize the settings, train a final model on all the data
(`train.py --val_frac 0`, no `--holdout`).
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import data as D

PY = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__))


def fold_dir(tag, group):
    return os.path.join(C.RUNS_DIR, tag, D._safe(group))


def finished(tag, group):
    return bool(glob.glob(os.path.join(fold_dir(tag, group), "*", "summary.json")))


def find_ckpt(tag, group):
    hits = sorted(glob.glob(os.path.join(fold_dir(tag, group), "*", "best.pth")))
    return hits[-1] if hits else None


def run(cmd, env=None):
    print("  $ " + " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], env={**os.environ, **(env or {})})
    if r.returncode != 0:
        raise SystemExit(f"command failed with code {r.returncode}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--tag", default="loo")
    ap.add_argument("--groups", nargs="*", help="only these groups; default all of them")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--skip-train", action="store_true", help="only predict and score existing folds")
    ap.add_argument("train_args", nargs="*",
                    help="everything after -- is passed to train.py, e.g. -- --epochs 4")
    a, extra = ap.parse_known_args(argv)
    passthrough = [x for x in (a.train_args + extra) if x != "--"]

    slides = D.labeled(D.load_manifest(a.manifest))
    all_groups = D.groups(slides)
    todo = a.groups or all_groups
    unknown = set(todo) - set(all_groups)
    if unknown:
        raise SystemExit(f"unknown group(s): {sorted(unknown)}\nknown: {', '.join(all_groups)}")

    print(f"{len(todo)} fold(s) of {len(all_groups)} group(s), {len(slides)} labeled slides")
    pred_root = os.path.join(C.RUNS_DIR, a.tag, "predictions")
    t0 = time.time()

    for k, g in enumerate(todo, 1):
        held = [s["id"] for s in slides if s["group"] == g]
        print(f"\n===== fold {k}/{len(todo)}  group={g}  holds out {len(held)} slide(s) "
              f"({time.time() - t0:.0f}s elapsed)", flush=True)
        if not a.skip_train and finished(a.tag, g):
            print("  already trained — skipping", flush=True)
        elif not a.skip_train:
            os.makedirs(fold_dir(a.tag, g), exist_ok=True)
            run([PY, os.path.join(HERE, "train.py"), "--manifest", a.manifest,
                 "--tag", D._safe(g), "--holdout", g, "--gpus", a.gpus] + passthrough,
                env={"RUNS_DIR": fold_dir(a.tag, g)})
        ckpt = find_ckpt(a.tag, g)
        if not ckpt:
            print(f"  no checkpoint for {g} — skipping its predictions", flush=True)
            continue
        run([PY, os.path.join(HERE, "predict.py"), "--ckpt", ckpt, "--manifest", a.manifest,
             "--slides", *held, "--out", pred_root, "--gpus", a.gpus])

    out = os.path.join(C.RUNS_DIR, a.tag, "results")
    print(f"\n===== scoring every fold's held-out slides together -> {out}", flush=True)
    run([PY, os.path.join(HERE, "evaluate.py"), "--manifest", a.manifest,
         "--pred", pred_root, "--out", out])
    json.dump({"tag": a.tag, "groups": todo, "manifest": os.path.abspath(a.manifest),
               "train_args": passthrough, "seconds": round(time.time() - t0)},
              open(os.path.join(C.RUNS_DIR, a.tag, "crossval.json"), "w"), indent=2)
    print(f"\ndone in {(time.time() - t0) / 3600:.1f} h -> {os.path.join(out, 'SUMMARY.md')}")


if __name__ == "__main__":
    main()
