# AccessPath-Tumor-Segmentation

This is an open-source repository of the tumor segmentation model for AccessPath ([more information will be added upon publication]).

"Deep-learning-enabled array-microscope with extended depth of field for high-throughput slide-free pathology"

Jimin Wu<sup>&</sup>, Huayu Hou<sup>&</sup>, Zeqing Yuan, Bakai Sheyitov, Angelina Yang, Junzhe Wang, Jinyun Liu, Mark Harfouche, Xiangjiang Bao, Sahar Sadeghi, Thomas Williams, Jennifer Carns, Richard A. Schwarz, Tomasz S. Tkaczyk, Ann M. Gillenwater, Ana Paula Refinetti, Lei Huo,  Michelle D. Williams, Aswin C. Sankaranarayanan, Srinivasa G. Narasimhan, Roarke Horstmeyer, Ashok Veeraraghavan* and Rebecca R. Richards-Kortum*

<sub><sup>&</sup> denotes equal contribution. | <sup>*</sup> corresponding authors<sub>

<sub>*In case of any queries regarding the code, please reach out to [Zeqing (Leo) Yuan](mailto:leo.zq.yuan@gmail.com).* </sub><br>
<sub>*Other raw and analysed data are available for research purpose from corresponding authors upon reasonable request.*
</sub>

---

![The pipeline](docs/ML_pipeline.png)


We formulated tumor delineation as tile-level binary classification across WSIs. 

Our model takes as input a whole-slide image from either AccessPath or conventional H&E at 1.1 µm/pixel, and outputs a tumor probability map and a thresholded prediction mask, both at a resolution of one value per 224 × 224-pixel tile (~0.25 × 0.25 mm FOV). 

The model combines a pathology foundation-model encoder with a multiscale context head. The backbone is UNI2-h, a ViT-giant/14 used as a frozen tile encoder. What trains is a **context head** that reads a *grid* of frozen tile embeddings and predicts a logit for every tile in it at once.

Orange denotes the training path, and blue the inference. For training, both image domains — AccessPath virtual H&E and conventional H&E — are sampled across multiple scales with heavy data augmentations. 

Where each stage lives:

```
   AccessPath slide (1.1 µm/pixel)              GT masks (tumor)
          │                                       │
          └───────────────┬───────────────────────┘
                          ▼
              per-tile ground truth, cached                  data.py
                          │
                          ▼
     tumor-biased window ── D4 + stain/photometric aug      sampling.py, augment.py
                          │
                          ▼
     frozen UNI2-h, four co-centric fields of view           backbone.py
                          │
                          ▼
     conv context head ── one tumor logit per tile          model.py
                          │
                          ▼
     whole-slide probability map ── metrics, ROC             predict.py, evaluate.py
```

---



## Quick start

```bash
conda env create -f environment.yml && conda activate tumorseg
```

The one thing you must supply is the frozen backbone — [UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h) from MahmoodLab, under their license:

```bash
export UNI2_CKPT=/path/to/uni2h.pth      # or leave unset to pull it from the Hugging Face hub
```

```bash
python src/config.py                      # what resolves where, and what is missing
```

Then describe your data in a manifest and build the cache:

```bash
python src/data.py --manifest data/manifest.json --build
```

```bash
python src/train.py --manifest data/manifest.json --tag demo --epochs 10
```

---



## Repository map

```
src/
  config.py      constants, thresholds and every location — start here
  data.py        the data interface: manifest -> per-tile ground truth, cached
  sampling.py    how a training example is drawn: tumor-biased windows
  augment.py     D4 geometry, stain and photometric augmentation, and presets
  backbone.py    the frozen feature extractor across N GPUs, with color aug on the GPU
  model.py       the trainable context head
  train.py       train one model
  crossval.py    leave-one-group-out validation over every group
  predict.py     whole-slide probability map
  evaluate.py    metrics, ROC, per-slide masks

examples/manifest.example.json   a manifest example
docs/                            the method and the data format
```

---



## The data interface

One JSON file is the entire data interface:

```json
[
  {"id": "case_001", "image": "slides/case_001.svs", "mpp": 0.5,
   "tumor": "masks/case_001_tumor.png", "group": "patient_01"},
  {"id": "case_002", "image": "slides/case_002.npy", "mpp": 1.1,
   "tumor": "masks/case_002_tumor.png", "ignore": "masks/case_002_ignore.png",
   "group": "patient_01", "domain": "virtual_he"}
]
```

Everything else is derived. Slides are resampled to 1.1 µm/px once, masks are rasterized once, and nothing downstream carries a resolution or a file format. `group` is the unit held out in cross-validation — group by patient, and no other slide of that patient can leak into training. The full field list, including partially annotated slides and how the tissue mask is derived, is in [`docs/DATA.md`](docs/DATA.md).

```bash
python src/data.py     --manifest data/manifest.json --build
python src/crossval.py --manifest data/manifest.json --tag loo --gpus 0
```

`crossval.py` trains one model per group, predicts that group's slides with it, and scores everything
together into `runs/loo/results/SUMMARY.md`. For a single model instead:

```bash
python src/train.py    --manifest data/manifest.json --tag final --val_frac 0
python src/predict.py  --ckpt runs/final_*/best.pth --manifest data/manifest.json --out preds/
python src/evaluate.py --manifest data/manifest.json --pred preds/ --out results/
```

---



## The evaluation

`src/evaluate.py` is the code evaluating metrics of tile-wise binary classification: one prediction and one label per 224 × 224 tile, pooled over a unit, giving **AUC**, **accuracy**, **sensitivity**, **specificity**, **Dice score** and **IoU** at both 0.5 and the unit's optimal threshold.

Every slide's raw `y_true` / `y_score` is written to `roc_data.npz`, so the curves can be re-plotted and the thresholds re-derived without touching the pipeline.

---



## The foundation-model backbone

The frozen encoder is **UNI2-h**, a ViT-g/14 pathology foundation model from MahmoodLab.

> Chen, R. J. et al. Towards a general-purpose foundation model for computational pathology. *Nature Medicine* (2024).

[UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h) is distributed by MahmoodLab under a **non-commercial** license with registered access. It is not contained or redistributed here, but anything built with this code inherits that constraint.