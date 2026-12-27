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
- Conclusions and limitations: [Step 5](#step-5-check-the-papers-claims).
  Open research questions: [Future work](#future-work-research-gaps-in-the-paper).
  Guide to the evidence files: [`results/README.md`](results/README.md).

## The steps at a glance

| Step | What was done | Output |
|---|---|---|
| [1. Prepare the code](#step-1-prepare-the-code) | Copied the authors' code, added result logging, a data download script and a Kaggle config | `utils.py`, `evaluate.py`, `scripts/`, `configs/kaggle.yaml` |
| [2. Pilot run](#step-2-pilot-run) | Ran 2 experiments to check that the pipeline works on Kaggle | `notebooks/kaggle_pilot.ipynb`, `results/pilot_comparison.csv` |
| [3. Full BreastMNIST sweep](#step-3-full-breastmnist-sweep) | Ran all 56 experiments in one Kaggle session | `notebooks/kaggle_sweep.ipynb`, `results/raw/results.csv`, `results/logs/` |
| [4. Compare with the paper](#step-4-compare-with-the-paper) | Put every result next to the paper's value and made the figures | `results/sweep_comparison.csv`, `results/figures/` |
| [5. Check the paper's claims](#step-5-check-the-papers-claims) | Tested two claims from the paper, and wrote down the limitations | This file |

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

**The three training schemes, in short:**

- **End-to-end:** the whole network is trained on BreastMNIST. Most expensive.
- **Linear probing:** the pretrained network is frozen and only the last layer is trained. Cheap.
- **kNN:** nothing is trained. Each test image gets the most common label among its 11 nearest
  training images in the pretrained network's feature space. Cheapest.

## Claims to check

Paraphrased from the paper's abstract. Check the exact wording in the paper.

- [x] Higher image resolutions do not keep improving performance beyond a certain point, so low
      resolutions are useful for prototyping. **Supported on BreastMNIST** (see [Step 5](#claim-1-bigger-images-do-not-keep-helping-supported-on-breastmnist)).
- [x] Cheaper training schemes (linear probing, kNN) combined with foundation models can close
      much of the gap to end-to-end training. **Supported on BreastMNIST at 128 and 224px** (see [Step 5](#claim-2-cheap-training-on-a-foundation-model-can-close-the-gap-supported-on-breastmnist-at-128-and-224px)).

## Setup

- Hardware: Kaggle notebook, 1 GPU (Tesla T4; recorded in `device_name` in `results/raw/results.csv`)
- Software: Kaggle's preinstalled PyTorch/timm plus `pip install medmnist`; exact versions in
  `results/kaggle_pip_freeze.txt` and `results/kaggle_pip_freeze_sweep.txt`
- Hyperparameters: unchanged from the original `config.yaml` (100 epochs max, early stopping with
  patience 5, AdamW, lr 1e-4, cosine schedule, batch size 64)

---

## Step 1: Prepare the code

The authors' code only prints its results to the screen and expects the data to be downloaded already.
To run it on Kaggle and keep every result, I made these changes:

| File | Change | Why |
|---|---|---|
| `utils.py`, `evaluate.py` | `append_result_row()` writes every finished run to `results/raw/results.csv` | The original only printed ACC/AUC to the console |
| `train.py` | Saves `best_epoch`, `epochs_trained`, `train_time_s` into `config` so they get logged | To document early stopping and runtime |
| `train.py` | `from timm.optim import AdamW` falls back to `AdamWLegacy` | Newer timm versions renamed it; same optimizer |
| `configs/kaggle.yaml` | Kaggle paths plus `results_file` | The original `config.yaml` has empty paths |
| `scripts/download_data.py` | Downloads MedMNIST+ `.npz` files at given sizes | The original scripts use `download=False` |
| `scripts/run_sweep.py` | Runs a grid of experiments with `main.py`, skips finished runs, logs failures | To run many experiments in one Kaggle session and resume after a stop |
| Notebooks | Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` | Required by `torch.use_deterministic_algorithms(True)` on a GPU |

Things I noticed in the original code (not changed):

- In kNN, `n_neighbors=11` is hard-coded in `evaluate.py`, so the `k` config option and `--k` flag are ignored.
- kNN reports AUC as 0.0 because it gives hard labels, not scores. The paper reports no kNN AUC either.

## Step 2: Pilot run

Before running everything, I ran two single experiments with `notebooks/kaggle_pilot.ipynb` to make
sure the code, the data download and the result logging all work on Kaggle.

| Run | Paper ACC | Our ACC | Paper AUC | Our AUC | Epochs (best) | Time |
|---|---|---|---|---|---|---|
| breastmnist · 28 · endToEnd · resnet18 | 83.97 ± 1.81 | 87.18 | 87.61 ± 1.16 | 89.31 | 23 (best: 17) | 61 s on Tesla T4 |
| breastmnist · 28 · kNN · resnet18 | 78.21 | 78.21 | – | – | – | 3 s on Tesla T4 |

**What this showed:**

- Both runs finished without errors (torch 2.11, timm 1.0.30, medmnist 3.0.2).
- kNN matched the paper exactly (78.21%). That makes sense: kNN has no training and no randomness.
- End-to-end got 87.18%, 3.2 points above the paper's mean. This is one seed on a 156-image test set,
  where one image is about 0.64%, so the gap is about 5 images.

The pipeline worked, so the full sweep could start.

## Step 3: Full BreastMNIST sweep

I wrote `scripts/run_sweep.py` and `notebooks/kaggle_sweep.ipynb` to run all experiments in one go:

- **Main sweep:** ResNet-18 and DINO ViT-B/16 × kNN, linear probing, end-to-end × 28, 64, 128, 224 (24 runs).
- **Extra kNN sweep:** kNN for the other 8 models at all 4 sizes (32 runs). kNN takes seconds, so this
  covers the whole kNN part of the paper's table.
- Run on Kaggle with "Save & Run All", which keeps running in the background.

All 56 runs finished without errors on a Tesla T4 in about 78 minutes of GPU time. Every run has its own
log file in `results/logs/` and one row in `results/raw/results.csv`.

## Step 4: Compare with the paper

The notebook put each of our results next to the paper's value: `results/sweep_comparison.csv` has
all 56 runs, with AUC, epochs and runtimes. `scripts/make_plots.py` then makes the figures straight
from the result files, on any computer and with no GPU (`pip install -r requirements-plots.txt`,
then `python scripts/make_plots.py`). The figures use the same layout, colours and fonts as the
paper's own figures.

### Table: all results

![Results table](results/figures/fig3_results_table.png)

Test accuracy (%). Ours is one seed; the paper's value (mean ± std over 3 seeds) is in brackets.
Bold is our best result for each training scheme and image size.

### Figure 1: accuracy per model and image size

![Accuracy by resolution](results/figures/fig1_accuracy_by_resolution.png)

Laid out like the paper's Figure 4. Each bar is one of our runs, coloured by image size. The black
marks show the paper's mean ± std. In the kNN panel, almost every black mark sits exactly on top of
its bar, which means the numbers are the same.

### Figure 2: what changes when the image gets bigger

![Resolution improvement](results/figures/fig2_resolution_improvement.png)

Based on the paper's Figure 3. Each bar shows how much our accuracy changed when the image size went up
one step (28→64, 64→128, 128→224). Bars above zero mean the bigger image helped; bars below zero
mean it made things worse. The black marks show the same change for the paper's numbers.
The paper's Figure 3 counts improvements over 12 datasets; this figure shows the size of the change
on one dataset.

### What the comparison shows

| Scheme | Runs | Agreement with the paper |
|---|---|---|
| kNN | 40 | 36 identical, 4 off by one test image (0.64 points) |
| Linear probing | 8 | All within 2 points; ResNet-18 identical at all 4 sizes |
| End-to-end | 8 | 7 within 3.3 points; DINO at 64px is 5.6 points lower |

- **kNN is reproduced almost exactly.** kNN has no training, so this mainly confirms that data loading,
  preprocessing and the pretrained weights behave the same, even with newer library versions than
  the authors used.
- **ResNet-18 linear probing gives 73.08% at every size, exactly like the paper.** 73.08% is 114 of 156,
  the share of the larger class in the test set, so the linear head ends up predicting one class for
  every image.
- **DINO linear probing is within 2 points of the paper at every size.** At 224px it gave 90.38%, the best
  result in this sweep. It used all 100 epochs every time because the validation loss kept improving
  slowly, so at about 12 minutes per run it was the slowest scheme here.
- **End-to-end is within about 3 points of the paper,** with one exception: DINO at 64px got 75.64% vs
  81.20 ± 0.80, a gap of 5.6 points (about 9 test images). DINO end-to-end stopped early after 9–17
  epochs (best epoch 3–11), so a single seed can easily land on a weaker model. The paper's own standard
  deviations for DINO end-to-end go up to 3.79.

## Step 5: Check the paper's claims

### Claim 1: bigger images do not keep helping. **Supported on BreastMNIST.**

- Going one image size up improved our accuracy in only **22 of 42 cases**; it got worse in 12 and
  stayed the same in 8. The paper's numbers give almost the same count (21 better, 12 worse, 9 the same).
- ResNet-18 end-to-end was best at the *smallest* size: 87.18% at 28px vs. 85.90% at 224px.
- DINO linear probing improved from 64 to 128px (84.62% → 89.74%) and then stayed flat
  (90.38% at 224px, +0.6 points).
- For ResNet-18 end-to-end the paper's mean rises from 83.97% at 28px to 87.18% at 224px, while our
  single seed does not. Both are within a few points, so the gain from bigger images is small and
  uneven either way.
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

The console output of every run is in `results/logs/`, and [`results/README.md`](results/README.md)
shows how to trace any number from its log file to the tables above.

---

## Future work: research gaps in the paper

The list above is about finishing this reproduction. The gaps below are about the paper's benchmark
itself: questions it leaves open that could be studied as new work, starting from this repository.

| # | Gap | Why it matters | What could be done |
|---|---|---|---|
| 1 | **Small images do not save compute in this code.** Every image is zero-padded to 224×224, so a 28px run costs the same as a 224px run (DINO linear probing took about 7 seconds per epoch at every size). | The paper recommends low resolutions for prototyping, but the saving only appears if the model actually gets a smaller input. | Run the same models at their native input size (or a resized input) and report training time, GPU memory and accuracy together. |
| 2 | **One set of hyperparameters for everything.** All models and schemes use lr 1e-4, batch size 64 and the same early stopping. | Linear probing usually likes a higher learning rate and full fine-tuning of a ViT a lower one. Our DINO end-to-end runs stopped after 3–11 good epochs, which hints at this. | Tune the learning rate per scheme and model (a small grid search) and check whether the ranking of models and schemes changes. |
| 3 | **Only three training schemes.** There is nothing between "train only the last layer" and "train everything". | Parameter-efficient fine-tuning (LoRA, adapters, or training only the last few blocks) could give most of the accuracy of end-to-end training at a fraction of the cost. | Add one parameter-efficient scheme to `train.py` and compare it with linear probing and end-to-end. |
| 4 | **Accuracy hides class imbalance.** ResNet-18 linear probing scores 73.08% by predicting the same class for every image. | In medical imaging, missing the minority class (for example malignant tumours) is the costly mistake. | Also report balanced accuracy, F1, sensitivity and specificity, and calibration. |
| 5 | **kNN is fixed.** k is hard-coded to 11, there is no distance weighting, and kNN gives no AUC. | kNN was one of the strongest cheap options, so a better kNN could change the conclusions. | Tune k, try cosine distance, and use the neighbours' vote shares as scores so AUC can be computed. |
| 6 | **No test on data from elsewhere.** Each model is tested on the test split of the dataset it was trained on. | A model that works on one hospital's images may fail on another hospital's scanner. | Train on one dataset and test on a similar public dataset from a different source (for example another breast ultrasound dataset). |
| 7 | **No medical foundation models.** All pretrained models were trained on natural images or general web data. | Models pretrained on medical images might do even better with cheap training. | Add a newer general model (for example DINOv2) and a model pretrained on medical images, and run kNN and linear probing. |
| 8 | **Only the 2D datasets.** The benchmark uses the 12 2D datasets of MedMNIST+. | MedMNIST also has 3D datasets (for example CT scans), where image size affects compute much more. | Check whether the two claims still hold for 3D data. |
| 9 | **Few seeds on small test sets.** The paper uses 3 seeds, and some test sets are small (156 images here). | With so few test images, differences of 1–2 points may not be real. | Use more seeds and report confidence intervals (for example by bootstrapping the test set) or significance tests per dataset. |

Gaps 1, 2, 4 and 5 can be studied on a free Kaggle GPU with the code in this repository and small
changes to `train.py`, `evaluate.py` and `configs/kaggle.yaml`.
