# Results: what each file is and how to check it

Everything in this folder was produced by the code in this repository on a free Kaggle GPU (Tesla T4).
Nothing was edited by hand except `paper_reference/breastmnist.csv`, which holds the paper's numbers.

## Folder map

| Path | What it contains | Written by |
|---|---|---|
| `raw/results.csv` | **The main result file.** One row per run (56 runs): dataset, image size, training scheme, model, seed, test accuracy (ACC), test AUC, best epoch, epochs trained, training/evaluation time, GPU | `evaluate.py` (one row added at the end of each run) |
| `logs/*.log` | The full console output of every run: model loading, the loss and validation accuracy of every epoch, early stopping, final test ACC/AUC | `scripts/run_sweep.py` |
| `paper_reference/breastmnist.csv` | The paper's BreastMNIST numbers (mean ± std over 3 seeds) for all 10 models × 3 schemes × 4 sizes | Typed in by hand from `assets/benchmark_results_breastmnist.png` |
| `sweep_comparison.csv` | Our result and the paper's value side by side, with the difference, for all 56 runs | `notebooks/kaggle_sweep.ipynb` |
| `pilot_comparison.csv` | The same comparison for the 2 pilot runs | `notebooks/kaggle_pilot.ipynb` |
| `figures/*.png` | The results table and the 2 figures used in the write-up, in the paper's style | `scripts/make_plots.py` |
| `kaggle_pip_freeze.txt`, `kaggle_pip_freeze_sweep.txt` | Exact Python package versions on Kaggle for the pilot run and the sweep | Kaggle notebooks |

Log files are named `<dataset>_<image size>_<scheme>_<model>_s<seed>.log`, for example
`breastmnist_224_linearProbing_vit_base_patch16_224.dino_s9930641.log`.

Units: `ACC` and `AUC` in `raw/results.csv` are fractions (0.9038 = 90.38%). The comparison files and
the write-up use percentages. kNN gives no AUC, so it is stored as 0.0 there, and the paper reports
no kNN AUC either.

## How to check a result yourself

Take the best result, DINO with linear probing at 224px (90.38%):

1. **The log:** open `logs/breastmnist_224_linearProbing_vit_base_patch16_224.dino_s9930641.log`.
   It shows every training epoch and ends with the test accuracy `ACC: 0.9038...`.
2. **The result file:** the matching row in `raw/results.csv` has `ACC = 0.903846`, along with the
   number of epochs and the training time.
3. **The paper:** the matching row in `paper_reference/breastmnist.csv` has `paper_ACC = 88.68` ± 1.09.
   This can be checked against the paper's table image in `assets/benchmark_results_breastmnist.png`
   (Linear probing → DINO ViT-B/16 → 224 × 224).
4. **The comparison:** `sweep_comparison.csv` shows both numbers and the difference (+1.70).

## How to re-make the figures

No GPU is needed:

```
pip install -r requirements-plots.txt
python scripts/make_plots.py
```

## How to re-run the experiments

Import `notebooks/kaggle_sweep.ipynb` into Kaggle, turn on GPU and Internet, and click
"Save & Run All". It writes a new `raw/results.csv` and `logs/` in about 1.5 hours.
