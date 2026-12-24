# Reproduction log: *Rethinking model prototyping through the MedMNIST+ dataset collection*

**Paper:** Doerrich S, Di Salvo F, Brockmann J, Ledig C. *Scientific Reports* 15:7669, 2025.
[doi.org/10.1038/s41598-025-92156-9](https://doi.org/10.1038/s41598-025-92156-9)
**Original code:** [sdoerrich97/rethinking-model-prototyping-MedMNISTPlus](https://github.com/sdoerrich97/rethinking-model-prototyping-MedMNISTPlus) (Apache-2.0)

This repository reproduces part of the paper's benchmark on a free Kaggle GPU. The original authors' code is kept
as it is. Every change is marked with a `[Reproduction]` comment and listed below.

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

- [ ] Higher image resolutions do not keep improving performance beyond a certain point, so low
      resolutions are useful for prototyping.
- [ ] Cheaper training schemes (linear probing, kNN) combined with foundation models can close
      much of the gap to end-to-end training.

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
- Ran on Kaggle with "Save & Run All" in the background.

_TODO: results tables and notes after the Kaggle run._

## Day 3: analysis and conclusions
_TODO_
