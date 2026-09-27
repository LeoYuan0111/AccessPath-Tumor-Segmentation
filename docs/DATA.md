# The data interface

One JSON file describes your dataset.

## The manifest

```json
[
  {
    "id":     "case_001",
    "image":  "slides/case_001.svs",
    "mpp":    0.5,
    "tumor":  "masks/case_001_tumor.png",
    "ignore": "masks/case_001_ignore.png",
    "normal": "masks/case_001_normal.png",
    "group":  "patient_01",
    "source": "cohort_a",
    "domain": "he",
    "fully_annotated": true
  }
]
```


| field             | required | default  | what it is                                                                                                 |
| ----------------- | -------- | -------- | ---------------------------------------------------------------------------------------------------------- |
| `id`              | yes      | —        | unique; names every output for this slide                                                                  |
| `image`           | yes      | —        | RGB whole-slide image: `.npy`, `.tif`/`.ome.tif`, or anything OpenCV reads                                 |
| `mpp`             | no       | `1.1`    | microns per pixel of `image`. Get it wrong and the model sees the wrong scale                              |
| `tumor`           | no       | —        | binary mask on `image`'s pixel grid. Without it the slide can be predicted on but not trained on or scored |
| `ignore`          | no       | —        | regions excluded from loss and from metrics                                                                |
| `normal`          | no       | —        | explicitly-negative regions; only consulted when `fully_annotated` is false                                |
| `group`           | no       | `id`     | the unit held out in cross-validation                                                                      |
| `source`          | no       | `domain` | cohort label; sampling is balanced across sources                                                          |
| `domain`          | no       | `"he"`   | `"he"` or `"virtual_he"` — picks the tissue-mask rule                                                      |
| `fully_annotated` | no       | `true`   | did the annotator cover the whole slide?                                                                   |


Relative paths resolve against `$DATA_ROOT`, so a manifest moves between machines with one variable.

## Building the cache

```bash
python src/data.py --manifest data/manifest.json --build
```

This resamples every slide to 1.1 µm/px once and rasterizes its masks.

A stale cache is a hard error, never a silently wrong label: every entry is stamped with
`LABEL_SCHEMA` and a fingerprint of its inputs, and a mismatch refuses to load. If you change
how labels are *derived*, bump `LABEL_SCHEMA` — that is what forces every entry to rebuild.

## A worked example

[`examples/manifest.example.json`](../examples/manifest.example.json) covers the cases worth knowing about: a slide at its native `.svs` resolution, a virtual-H&E `.ome.tif` with an `ignore` mask, a partially annotated slide with an explicit `normal` mask, and an unlabeled slide that can be predicted on but not scored — two of them sharing a patient group.