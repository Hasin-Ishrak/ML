# Reproduction log: *Rethinking model prototyping through the MedMNIST+ dataset collection*

**Paper:** Doerrich S, Di Salvo F, Brockmann J, Ledig C. *Scientific Reports* 15:7669, 2025.
[doi.org/10.1038/s41598-025-92156-9](https://doi.org/10.1038/s41598-025-92156-9)
**Original code:** [sdoerrich97/rethinking-model-prototyping-MedMNISTPlus](https://github.com/sdoerrich97/rethinking-model-prototyping-MedMNISTPlus) (Apache-2.0)

This repository reproduces part of the paper's benchmark on a free Kaggle GPU. The original authors' code is kept
as it is. Every change is marked with a `[Reproduction]` comment and listed below.

## Summary

- **What:** 56 runs on BreastMNIST, covering all 3 training schemes (kNN, linear probing, end-to-end)
  at all 4 image sizes (28, 64, 128, 224), compared with the paper's table value by value.
- **kNN:** 36 of 40 results are identical to the paper. The other 4 are off by one test image.
- **Linear probing and end-to-end:** 15 of 16 results are within 3.3 points of the paper. The exception
  (DINO end-to-end at 64px) is 5.6 points lower.
- **Both claims I checked hold on BreastMNIST:** bigger images do not help steadily, and a foundation
  model with cheap training (DINO + linear probing, 90.38%) beat full training of both models.
- **Cost:** about 80 minutes on a free Kaggle Tesla T4.
- Conclusions, limitations and figures: [Day 3](#day-3-analysis-and-conclusions).
  Guide to the evidence files: [`results/README.md`](results/README.md).

## Goal and scope

The full benchmark has 12 datasets × 10 models × 4 resolutions × 3 training schemes × 3 seeds
(about 4,300 runs), which is too much for a free GPU. This reproduction covers one dataset in depth:

| | Paper | This reproduction |
|---|---|---|
| Datasets | 12 | breastmnist |
| kNN | 10 models × 4 sizes | 10 models × 4 sizes (the whole kNN part of the table) |
| Linear probing | 10 models × 4 sizes | resnet18, vit_base_patch16_224.dino × 4 sizes |
| End-to-end | 10 models × 4 sizes | resnet18, vit_base_patch16_224.dino × 4 sizes |
| Seeds | 3 | 1 (9930641) |

BreastMNIST was picked because it is the smallest dataset (546 training images), so the whole sweep
runs in about 1.5 hours. Every image is zero-padded to 224×224 whatever its resolution, so a 28px
run costs about as much compute as a 224px run: the cost depends on dataset size and model.
ResNet-18 (a CNN) and DINO ViT-B/16 (a foundation model) were picked to compare the two model types.

The paper's BreastMNIST numbers are in `results/paper_reference/breastmnist.csv`. They were
transcribed by hand from `assets/benchmark_results_breastmnist.png`.

## Claims to check

Paraphrased from the paper's abstract. Check the exact wording in the paper.

- [x] Higher image resolutions do not keep improving performance beyond a certain point, so low
      resolutions are useful for prototyping. **Supported on BreastMNIST** (see Day 3).
- [x] Cheaper training schemes (linear probing, kNN) combined with foundation models can close
      much of the gap to end-to-end training. **Supported on BreastMNIST at 128 and 224px** (see Day 3).

## Setup

- Hardware: Kaggle notebook, 1 GPU (type is recorded in `device_name` in `results/raw/results.csv`)
- Software: Kaggle's preinstalled PyTorch/timm plus `pip install medmnist`; exact versions in
  `results/kaggle_pip_freeze.txt`
- Hyperparameters: unchanged from the original `config.yaml` (100 epochs max, early stopping with
  patience 5, AdamW, lr 1e-4, cosine schedule, batch size 64)

## Changes to the original code

| File | Change | Why |
|---|---|---|
| `utils.py`, `evaluate.py` | `append_result_row()` writes every finished run to `results/raw/results.csv` | The original only printed ACC/AUC to the console |
| `train.py` | Saves `best_epoch`, `epochs_trained`, `train_time_s` into `config` so they get logged | To document early stopping and runtime |
| `train.py` | `from timm.optim import AdamW` falls back to `AdamWLegacy` | Newer timm versions renamed it; same optimizer |
| `configs/kaggle.yaml` | Kaggle paths plus `results_file` | The original `config.yaml` has empty paths |
| `scripts/download_data.py` | Downloads MedMNIST+ `.npz` files at given sizes | The original scripts use `download=False` |
| `scripts/run_sweep.py` | Runs a grid of experiments with `main.py`, skips finished runs, logs failures | To run many experiments in one Kaggle session and resume after a stop |
| Notebook | Sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` | Required by `torch.use_deterministic_algorithms(True)` on a GPU |

## Observations about the original code

- In kNN, `n_neighbors=11` is hard-coded in `evaluate.py`, so the `k` config option and `--k` flag are ignored.
- kNN reports AUC as 0.0 because it gives hard labels, not scores. The paper reports no kNN AUC either.

---

## Day 1: setup and pilot run

- Copied the original code into this repo and added result logging, a data download script, a Kaggle
  config and a pilot notebook (`notebooks/kaggle_day1_pilot.ipynb`).
- Pilot: two single cells of the BreastMNIST table, to check the pipeline before any larger sweep.

| Run | Paper ACC | Our ACC | Paper AUC | Our AUC | Epochs (best) | Time |
|---|---|---|---|---|---|---|
| breastmnist · 28 · endToEnd · resnet18 | 83.97 ± 1.81 | 87.18 | 87.61 ± 1.16 | 89.31 | 23 (best: 17) | 61 s on Tesla T4 |
| breastmnist · 28 · kNN · resnet18 | 78.21 | 78.21 | – | – | – | 3 s on Tesla T4 |

**Notes:** Both pilots ran without errors on a Kaggle Tesla T4 (torch 2.11, timm 1.0.30, medmnist 3.0.2).
kNN matches the paper exactly (78.21%), which makes sense because kNN has no training step and no randomness.
End-to-end got 87.18%, 3.2 points above the paper's mean of 83.97 ± 1.81. This is a single seed on a
156-image test set, where one image is about 0.64%, so the gap is about 5 images. Early stopping ended
training at epoch 23 (best epoch 17). The pipeline works, so the bigger runs can start.

## Day 2: BreastMNIST sweep

- Added `scripts/run_sweep.py` and `notebooks/kaggle_day2_sweep.ipynb`.
- Main sweep: ResNet-18 and DINO ViT-B/16 × kNN, linear probing, end-to-end × 28, 64, 128, 224 (24 runs).
- Optional sweep: kNN for the other 8 models at all 4 sizes (32 runs).
- Ran on Kaggle with "Save & Run All" in the background. All 56 runs finished without errors on a
  Tesla T4 in about 78 minutes of GPU time (torch 2.11.0, timm 1.0.30, medmnist 3.0.2; see
  `results/kaggle_pip_freeze_day2.txt`).
- Every number, including AUC, epochs and runtimes, is in `results/day2_comparison.csv`.

Test accuracy (%). Ours is one seed; the paper's value (mean ± std over 3 seeds) is in brackets.

**End-to-end**

| Model | 28 | 64 | 128 | 224 |
|---|---|---|---|---|
| ResNet-18 | 87.18 (83.97 ± 1.81) | 85.90 (83.33 ± 0.52) | 83.97 (85.47 ± 1.51) | 85.90 (87.18 ± 0.52) |
| DINO ViT-B/16 | 83.33 (84.83 ± 3.79) | 75.64 (81.20 ± 0.80) | 82.05 (79.70 ± 2.36) | 87.18 (84.40 ± 1.68) |

**Linear probing**

| Model | 28 | 64 | 128 | 224 |
|---|---|---|---|---|
| ResNet-18 | 73.08 (73.08 ± 0.00) | 73.08 (73.08 ± 0.00) | 73.08 (73.08 ± 0.00) | 73.08 (73.08 ± 0.00) |
| DINO ViT-B/16 | 85.26 (83.33 ± 0.52) | 84.62 (85.68 ± 0.60) | 89.74 (88.89 ± 0.80) | **90.38** (88.68 ± 1.09) |

**kNN (k = 11), all 10 models.** Brackets only where the paper differs.

| Model | 28 | 64 | 128 | 224 |
|---|---|---|---|---|
| VGG16 | 75.00 (74.36) | 80.77 | 80.77 | 79.49 |
| AlexNet | 81.41 | 82.05 (81.41) | 82.69 | 82.69 |
| ResNet-18 | 78.21 | 81.41 | 85.90 | 80.77 |
| DenseNet-121 | 78.85 | 75.64 | 83.33 | 84.62 |
| EfficientNet-B4 | 83.33 | 80.77 (81.41) | 83.33 (83.97) | 86.54 |
| ViT-B/16 | 75.64 | 79.49 | 83.97 | 81.41 |
| CLIP ViT-B/16 | 78.21 | 78.21 | 80.13 | 80.13 |
| EVA-02 ViT-B/16 | 75.64 | 82.69 | 82.69 | 81.41 |
| DINO ViT-B/16 | 78.21 | 86.54 | 85.26 | 87.18 |
| SAM ViT-B/16 | 74.36 | 82.69 | 77.56 | 78.85 |

**Notes**

- **kNN is reproduced almost exactly.** 36 of 40 values are identical to the paper, and the other 4
  differ by 0.64 points, which is one test image (the test set has 156 images). kNN has no training,
  so this mainly confirms that data loading, preprocessing and the pretrained weights behave the same,
  even with newer library versions than the authors used.
- **ResNet-18 linear probing gives 73.08% at every size, exactly like the paper.** 73.08% is 114 of 156,
  the share of the larger class in the test set, so the linear head ends up predicting one class for
  every image.
- **DINO linear probing is within 2 points of the paper at every size.** At 224px it gave 90.38%, the best
  result in this sweep, higher than end-to-end training of either model. It used all 100 epochs every
  time because the validation loss kept improving slowly, so at about 12 minutes per run it was the
  slowest scheme here.
- **End-to-end is within about 3 points of the paper,** with one exception: DINO at 64px got 75.64% vs
  81.20 ± 0.80, a gap of 5.6 points (about 9 test images). DINO end-to-end stopped early after 9–17
  epochs (best epoch 3–11), so a single seed can easily land on a weaker model. The paper's own standard
  deviations for DINO end-to-end go up to 3.79.
- **Bigger images did not help steadily.** ResNet-18 end-to-end was best at 28px. DINO linear probing
  improved mostly from 64 to 128px and stayed flat from 128 to 224px. This is checked against the
  paper's claims on Day 3.

## Day 3: analysis and conclusions

- Added `scripts/make_plots.py`. It builds the three figures directly from `results/raw/results.csv`
  and `results/paper_reference/breastmnist.csv`, on any computer, with no GPU
  (`pip install -r requirements-plots.txt`, then `python scripts/make_plots.py`).

### Figure 1: accuracy vs. image size

![Accuracy vs image size](results/figures/fig1_accuracy_vs_image_size.png)

Solid lines are our results and dashed lines are the paper's, with the shaded band showing ± one
standard deviation. Our lines stay inside or close to the paper's bands. The gains from bigger
images are small and uneven: some lines go up, some go down, and some stay flat.

### Figure 2: the three training schemes

![Training schemes](results/figures/fig2_training_schemes.png)

Dots are our results and gray bars are the paper's range. At 224px, DINO with linear probing (90.4%)
is ahead of both models trained end-to-end (87.2% and 85.9%). At 28px it is not: ResNet-18 end-to-end
(87.2%) beats DINO linear probing (85.3%).

### Figure 3: kNN, ours vs. the paper

![kNN match](results/figures/fig3_knn_match.png)

Each dot is one kNN result. Dots on the diagonal are identical to the paper: 36 of 40. The 4 open
circles are off by one test image (0.64 points).

### Claim 1: bigger images do not keep helping. **Supported on BreastMNIST.**

- ResNet-18 end-to-end was best at the *smallest* size: 87.18% at 28px vs. 85.90% at 224px.
- DINO linear probing improved from 64 to 128px (84.62% → 89.74%) and then stayed flat
  (90.38% at 224px, +0.6 points).
- kNN has no clear trend: ResNet-18 peaks at 128px and drops at 224px; DINO is about the same from
  64px on.
- The paper shows the same pattern for DINO linear probing (flat from 128 to 224px) and for kNN
  (identical numbers). For ResNet-18 end-to-end it differs: the paper's mean rises from 83.97% at 28px
  to 87.18% at 224px, while our single seed does not. Both are within a few points, so the gain from
  bigger images is small and uneven either way.
- So 28 or 64px is a reasonable choice for quick prototyping on this dataset, with 128px when the last
  few points matter.

### Claim 2: cheap training on a foundation model can close the gap. **Supported on BreastMNIST at 128 and 224px.**

- DINO linear probing trains only the last layer, yet gave the best result of the sweep:
  90.38% at 224px, compared with 87.18% (DINO) and 85.90% (ResNet-18) for full end-to-end training.
- At 128px it also beat both end-to-end models (89.74% vs. 83.97% and 82.05%).
- At 28px and 64px, full training of ResNet-18 was still better (87.18% and 85.90% vs. 85.26% and 84.62%).
- The choice of model matters a lot: ResNet-18 with linear probing gave 73.08% at every size,
  because it predicts the same class for every image. Cheap training only works well with
  strong pretrained features such as DINO's.

### How close is the reproduction?

| Scheme | Runs | Agreement with the paper |
|---|---|---|
| kNN | 40 | 36 identical, 4 off by one test image (0.64 points) |
| Linear probing | 8 | All within 2 points; ResNet-18 identical at all 4 sizes |
| End-to-end | 8 | 7 within 3.3 points; DINO at 64px is 5.6 points lower |

kNN involves no training, so near-identical numbers show that the data, preprocessing and pretrained
weights behave the same as in the paper. The trained schemes vary more because training has
randomness and we ran one seed instead of three.

### Limitations

- **One dataset.** BreastMNIST has only 156 test images, so one image moves accuracy by 0.64 points.
  The conclusions may not hold for larger datasets.
- **One seed.** The paper averages 3 seeds, so differences of a few points in single runs are expected,
  and our results have no standard deviations.
- **Two models for the trained schemes.** Linear probing and end-to-end were run for ResNet-18 and DINO
  only, not all 10 models.
- **Newer libraries.** We used torch 2.11.0, timm 1.0.30 and medmnist 3.0.2, which are newer than the
  authors'. One small compatibility fix was needed (the `AdamW` import).
- **Hand-copied paper numbers.** The paper's values were typed in from the table image.

### What I would do next

1. Run the other 2 seeds (115149041, 252139603) to get a mean ± std like the paper's.
2. Add a second dataset, for example PneumoniaMNIST (4,708 training images).
3. Run linear probing and end-to-end for more models, especially CLIP and EVA-02.
4. Look into why DINO end-to-end stops so early (best epoch 3–11), for example by trying a smaller
   learning rate.

---

## Work timeline

| Day | Date | What was done |
|---|---|---|
| 1 | 2026-12-23 | Set up the repo, added result logging and data download, ran a 2-run pilot on Kaggle, and checked it against the paper |
| 2 | 2026-12-24 | Wrote the sweep script, ran all 56 BreastMNIST runs on Kaggle, and wrote up the results |
| 3 | 2026-12-25 | Made the figures, checked the paper's claims, and wrote the conclusions and limitations |

Every step is a separate commit in the git history, and the console output of every run is in
`results/logs/`.
