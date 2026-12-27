"""
Make the figures for the reproduction write-up, in the style of the paper's own figures.

Inputs:
    results/raw/results.csv                  (our runs, one row per run)
    results/paper_reference/breastmnist.csv  (the paper's BreastMNIST table)
Outputs (results/figures/):
    fig1_accuracy_by_resolution.png    accuracy per model and input resolution (like the paper's Figure 4)
    fig2_resolution_improvement.png    accuracy change per resolution increase (like the paper's Figure 3)
    fig3_results_table.png             results table, ours vs. paper (like the paper's benchmark tables)

Usage:
    pip install -r requirements-plots.txt
    python scripts/make_plots.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results" / "raw" / "results.csv"
PAPER = REPO_ROOT / "results" / "paper_reference" / "breastmnist.csv"
OUT_DIR = REPO_ROOT / "results" / "figures"

SIZES = [28, 64, 128, 224]
KEYS = ["dataset", "img_size", "training_procedure", "architecture"]
SCHEMES = ["endToEnd", "linearProbing", "kNN"]
SCHEME_TITLE = {"endToEnd": "End-to-End", "linearProbing": "Linear Probing", "kNN": r"$k$-NN"}
MODELS = ["vgg16", "alexnet", "resnet18", "densenet121", "efficientnet_b4", "vit_base_patch16_224",
          "vit_base_patch16_clip_224", "eva02_base_patch16_clip_224", "vit_base_patch16_224.dino",
          "samvit_base_patch16"]
MODEL_NAME = {
    "vgg16": "VGG16", "alexnet": "AlexNet", "resnet18": "ResNet-18", "densenet121": "DenseNet-121",
    "efficientnet_b4": "EfficientNet-B4", "vit_base_patch16_224": "ViT-B/16",
    "vit_base_patch16_clip_224": "CLIP ViT-B/16", "eva02_base_patch16_clip_224": "EVA-02 ViT-B/16",
    "vit_base_patch16_224.dino": "DINO ViT-B/16", "samvit_base_patch16": "SAM ViT-B/16",
}
# Same palettes as the paper's figures: Set2 for input resolutions, Accent for resolution increases
RES_COLORS = ["#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3"]
STEP_COLORS = ["#7fc97f", "#fdc086", "#beaed4"]
RES_LABEL = [rf"${s} \times {s}$" for s in SIZES]
STEP_LABEL = [r"$28 \longrightarrow 64$", r"$64 \longrightarrow 128$", r"$128 \longrightarrow 224$"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["cmss10", "DejaVu Sans"],
    "mathtext.fontset": "cm",
    "axes.unicode_minus": False,
    "axes.formatter.use_mathtext": False,
    "font.size": 15,
    "axes.titlesize": 19,
    "axes.labelsize": 17,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "axes.edgecolor": "#cccccc",
    "axes.linewidth": 1.0,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": "#dddddd",
    "grid.linewidth": 1.0,
    "axes.axisbelow": True,
    "xtick.bottom": False,
    "ytick.left": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def load_comparison() -> pd.DataFrame:
    """Merge our results with the paper's numbers (accuracies in %)."""
    ours = pd.read_csv(RESULTS)
    ours = ours[ours["dataset"] == "breastmnist"].drop_duplicates(subset=KEYS + ["seed"], keep="last")
    ours["our_ACC"] = ours["ACC"] * 100
    paper = pd.read_csv(PAPER)
    return ours.merge(paper, on=KEYS, how="left")


def models_in(df, scheme):
    present = set(df.loc[df.training_procedure == scheme, "architecture"])
    return [m for m in MODELS if m in present]


def value(df, scheme, model, size, column):
    row = df[(df.training_procedure == scheme) & (df.architecture == model) & (df.img_size == size)]
    return float(row[column].iloc[0]) if len(row) and pd.notna(row[column].iloc[0]) else np.nan


def three_panels(figsize, height_ratios=(1, 1.05)):
    """Two panels on top (End-to-End, Linear Probing) and one wide panel below (k-NN), as in the paper."""
    fig = plt.figure(figsize=figsize)
    grid = fig.add_gridspec(2, 2, height_ratios=height_ratios, hspace=0.62, wspace=0.12)
    axes = {"endToEnd": fig.add_subplot(grid[0, 0]), "linearProbing": fig.add_subplot(grid[0, 1])}
    axes["kNN"] = fig.add_subplot(grid[1, :])
    for ax in axes.values():
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(True)
    return fig, axes


def fig1_accuracy_by_resolution(df):
    """Grouped bars: accuracy per model, colour-coded by input resolution, with the paper's mean ± std."""
    fig, axes = three_panels((17, 11.5))
    width = 0.19

    for scheme, ax in axes.items():
        models = models_in(df, scheme)
        x = np.arange(len(models))
        for j, size in enumerate(SIZES):
            pos = x + (j - 1.5) * width
            ours = [value(df, scheme, m, size, "our_ACC") for m in models]
            paper = [value(df, scheme, m, size, "paper_ACC") for m in models]
            std = [np.nan_to_num(value(df, scheme, m, size, "paper_ACC_std")) for m in models]
            ax.bar(pos, ours, width, color=RES_COLORS[j], edgecolor="white", linewidth=0.8, zorder=2)
            ax.errorbar(pos, paper, yerr=std, fmt="_", color="black", markersize=11, markeredgewidth=1.6,
                        elinewidth=1.0, capsize=3, zorder=3)
        ax.set_title(SCHEME_TITLE[scheme], pad=8)
        ax.set_xticks(x, [MODEL_NAME[m] for m in models],
                      rotation=0 if scheme != "kNN" else 15, ha="center")
        ax.set_xlim(-0.6, len(models) - 0.4)
        ax.set_ylim(50, 100)
        ax.set_ylabel("Accuracy")
    axes["linearProbing"].set_ylabel("")
    axes["kNN"].set_xlabel("Model")

    handles = [Patch(facecolor=c, edgecolor="white", label=l) for c, l in zip(RES_COLORS, RES_LABEL)]
    handles.append(Line2D([], [], color="black", marker="_", markersize=11, markeredgewidth=1.6,
                          linestyle="none", label="Paper (mean $\\pm$ std)"))
    fig.legend(handles=handles, title="Input Resolution", loc="center", ncol=5, frameon=True,
               bbox_to_anchor=(0.5, 0.505), edgecolor="#cccccc", title_fontsize=16)
    fig.savefig(OUT_DIR / "fig1_accuracy_by_resolution.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig2_resolution_improvement(df):
    """Grouped bars: change in accuracy for each resolution increase, with the paper's change as markers."""
    fig, axes = three_panels((17, 11.5))
    width = 0.26

    for scheme, ax in axes.items():
        models = models_in(df, scheme)
        x = np.arange(len(models))
        for j in range(3):
            lo, hi = SIZES[j], SIZES[j + 1]
            pos = x + (j - 1) * width
            ours = [value(df, scheme, m, hi, "our_ACC") - value(df, scheme, m, lo, "our_ACC") for m in models]
            paper = [value(df, scheme, m, hi, "paper_ACC") - value(df, scheme, m, lo, "paper_ACC") for m in models]
            ax.bar(pos, ours, width, color=STEP_COLORS[j], edgecolor="white", linewidth=0.8, zorder=2)
            ax.plot(pos, paper, linestyle="none", marker="_", color="black", markersize=12,
                    markeredgewidth=1.8, zorder=3)
        ax.axhline(0, color="#555555", linewidth=1.0, zorder=1)
        ax.set_title(SCHEME_TITLE[scheme], pad=8)
        ax.set_xticks(x, [MODEL_NAME[m] for m in models],
                      rotation=0 if scheme != "kNN" else 15, ha="center")
        ax.set_xlim(-0.6, len(models) - 0.4)
        ax.set_ylim(-10, 10)
        ax.set_yticks(range(-10, 11, 5))
        ax.set_ylabel("Accuracy change (points)")
    axes["linearProbing"].set_ylabel("")
    axes["kNN"].set_xlabel("Model")

    handles = [Patch(facecolor=c, edgecolor="white", label=l) for c, l in zip(STEP_COLORS, STEP_LABEL)]
    handles.append(Line2D([], [], color="black", marker="_", markersize=12, markeredgewidth=1.8,
                          linestyle="none", label="Paper (change of the mean)"))
    fig.legend(handles=handles, title="Input Resolution Increase", loc="center", ncol=4, frameon=True,
               bbox_to_anchor=(0.5, 0.505), edgecolor="#cccccc", title_fontsize=16)
    fig.savefig(OUT_DIR / "fig2_resolution_improvement.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig3_results_table(df):
    """A results table in the style of the paper's benchmark tables: ours, with the paper's value in brackets."""
    serif = {"family": "serif", "math_fontfamily": "cm"}
    plt.rcParams["font.serif"] = ["cmr10", "DejaVu Serif"]

    sections = [(s, models_in(df, s)) for s in SCHEMES]
    n_rows = sum(len(m) + 1 for _, m in sections)
    row_h = 0.42
    fig_h = 2.6 + n_rows * row_h
    fig = plt.figure(figsize=(15, fig_h))

    def y_of(i):  # row index -> figure fraction (top to bottom)
        return 1 - (1.9 + i * row_h) / fig_h

    col_x = [0.03, 0.26, 0.45, 0.64, 0.83]
    rule = lambda y, lw: fig.add_artist(Line2D([0.02, 0.98], [y, y], color="black", linewidth=lw,
                                               transform=fig.transFigure))

    fig.text(0.5, 1 - 0.35 / fig_h, "BreastMNIST: test accuracy (%)", ha="center", va="top",
             fontsize=19, fontweight="bold", **serif)
    fig.text(0.5, 1 - 0.85 / fig_h, "Ours (1 seed), with the paper's mean $\\pm$ std over 3 seeds in brackets. "
             "Bold: our best result per training scheme and resolution.", ha="center", va="top",
             fontsize=13, color="#444444", **serif)
    rule(1 - 1.25 / fig_h, 1.6)
    fig.text(col_x[0], 1 - 1.55 / fig_h, "Methods", va="center", fontsize=16, **serif)
    for k, size in enumerate(SIZES):
        fig.text(col_x[k + 1] + 0.075, 1 - 1.55 / fig_h, f"${size} \\times {size}$", ha="center",
                 va="center", fontsize=16, **serif)
    rule(1 - 1.85 / fig_h, 0.8)

    i = 0
    for s_idx, (scheme, models) in enumerate(sections):
        label = {"endToEnd": "End-to-End", "linearProbing": "Linear Probing", "kNN": "$k$-NN ($k = 11$)"}[scheme]
        fig.text(col_x[0], y_of(i + 0.55), label.upper() if scheme != "kNN" else label,
                 va="center", fontsize=14.5, **serif)
        i += 1
        best = {size: max(value(df, scheme, m, size, "our_ACC") for m in models) for size in SIZES}
        for m in models:
            y = y_of(i + 0.55)
            fig.text(col_x[0] + 0.015, y, MODEL_NAME[m], va="center", fontsize=14.5, **serif)
            for k, size in enumerate(SIZES):
                ours = value(df, scheme, m, size, "our_ACC")
                paper = value(df, scheme, m, size, "paper_ACC")
                std = value(df, scheme, m, size, "paper_ACC_std")
                ours_txt = f"$\\mathbf{{{ours:.2f}}}$" if abs(ours - best[size]) < 1e-9 else f"{ours:.2f}"
                paper_txt = f"({paper:.2f})" if np.isnan(std) else f"({paper:.2f} $\\pm$ {std:.2f})"
                fig.text(col_x[k + 1], y, ours_txt, va="center", fontsize=14.5, **serif)
                fig.text(col_x[k + 1] + 0.052, y, paper_txt, va="center", fontsize=11.5, color="#555555", **serif)
            i += 1
        if s_idx < len(sections) - 1:
            rule(y_of(i + 0.05), 0.8)
    rule(y_of(i + 0.05), 1.6)

    fig.savefig(OUT_DIR / "fig3_results_table.png", dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_comparison()
    missing = df["paper_ACC"].isna().sum()
    if missing:
        print(f"Warning: {missing} runs have no paper value.")
    fig1_accuracy_by_resolution(df)
    fig2_resolution_improvement(df)
    fig3_results_table(df)
    print(f"{len(df)} runs loaded. Figures saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
