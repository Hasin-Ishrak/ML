"""
Make the figures for the reproduction write-up from the raw results and the paper's numbers.

Inputs:
    results/raw/results.csv                  (our runs, one row per run)
    results/paper_reference/breastmnist.csv  (the paper's BreastMNIST table)
Outputs (results/figures/):
    fig1_accuracy_vs_image_size.png
    fig2_training_schemes.png
    fig3_knn_match.png

Usage:
    pip install -r requirements-plots.txt
    python scripts/make_plots.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results" / "raw" / "results.csv"
PAPER = REPO_ROOT / "results" / "paper_reference" / "breastmnist.csv"
OUT_DIR = REPO_ROOT / "results" / "figures"

SIZES = [28, 64, 128, 224]
KEYS = ["dataset", "img_size", "training_procedure", "architecture"]

# Colors (validated categorical slots 1 and 2) and neutral chart inks
MODEL_COLOR = {"resnet18": "#257de0", "vit_base_patch16_224.dino": "#f47230"}
MODEL_NAME = {"resnet18": "ResNet-18", "vit_base_patch16_224.dino": "DINO ViT-B/16"}
SCHEME_NAME = {"endToEnd": "End-to-end", "linearProbing": "Linear probing", "kNN": "kNN (k = 11)"}
KNN_NAME = {
    "vgg16": "VGG16", "alexnet": "AlexNet", "resnet18": "ResNet-18", "densenet121": "DenseNet-121",
    "efficientnet_b4": "EfficientNet-B4", "vit_base_patch16_224": "ViT-B/16",
    "vit_base_patch16_clip_224": "CLIP ViT-B/16", "eva02_base_patch16_clip_224": "EVA-02 ViT-B/16",
    "vit_base_patch16_224.dino": "DINO ViT-B/16", "samvit_base_patch16": "SAM ViT-B/16",
}
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
PAPER_GRAY = "#9a9a9a"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
    "font.size": 11,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def load_comparison() -> pd.DataFrame:
    """Merge our results with the paper's numbers (accuracies in %)."""
    ours = pd.read_csv(RESULTS)
    ours = ours[ours["dataset"] == "breastmnist"].drop_duplicates(subset=KEYS + ["seed"], keep="last")
    ours["our_ACC"] = ours["ACC"] * 100
    paper = pd.read_csv(PAPER)
    df = ours.merge(paper, on=KEYS, how="left")
    df["diff_ACC"] = df["our_ACC"] - df["paper_ACC"]
    return df


def header(fig, title, subtitle, handles=None, ncol=4):
    """Title, subtitle and legend in rows at the top-left of the figure."""
    fig.text(0.01, 0.975, title, color=INK, fontsize=15, fontweight="bold", ha="left", va="top")
    fig.text(0.01, 0.915, subtitle, color=INK_2, fontsize=11, ha="left", va="top")
    if handles:
        fig.legend(handles=handles, loc="upper left", ncol=ncol, frameon=False, bbox_to_anchor=(0.003, 0.885),
                   labelcolor=INK_2, fontsize=10)


def fig1_accuracy_vs_size(df: pd.DataFrame):
    """Three panels: accuracy vs image size for each training scheme, ours vs paper."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.2), sharey=True)
    x = range(len(SIZES))

    for ax, scheme in zip(axes, ["endToEnd", "linearProbing", "kNN"]):
        for model, color in MODEL_COLOR.items():
            part = df[(df.training_procedure == scheme) & (df.architecture == model)].set_index("img_size").reindex(SIZES)
            mean, std = part["paper_ACC"], part["paper_ACC_std"].fillna(0)
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.12, linewidth=0)
            ax.plot(x, mean, color=color, linestyle=(0, (4, 3)), linewidth=1.6)
            ax.plot(x, part["our_ACC"], color=color, linewidth=2.2, marker="o", markersize=8,
                    markeredgecolor="white", markeredgewidth=1.5)
        ax.set_title(SCHEME_NAME[scheme], loc="left")
        ax.set_xticks(list(x), [f"{s}×{s}" for s in SIZES])
        ax.set_xlabel("Image size (pixels)")
        ax.set_ylim(70, 95)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Test accuracy (%)")

    # Point out the best result and the flat ResNet-18 linear probe
    lp = df[(df.training_procedure == "linearProbing") & (df.architecture == "vit_base_patch16_224.dino") & (df.img_size == 224)]
    axes[1].annotate(f"{lp.our_ACC.iloc[0]:.2f}%: best result", xy=(3, lp.our_ACC.iloc[0]), xytext=(1.25, 93.3),
                     color=INK, fontsize=10, arrowprops=dict(arrowstyle="-", color=INK_2, linewidth=0.8))
    axes[1].text(1.5, 74.2, "ResNet-18 predicts one class for every image (73.08%)",
                 color=INK_2, fontsize=9.5, ha="center")

    handles = [Line2D([], [], color=MODEL_COLOR[m], linewidth=2.2, marker="o", markersize=8,
                      markeredgecolor="white", label=MODEL_NAME[m]) for m in MODEL_COLOR]
    handles += [Line2D([], [], color=INK_2, linewidth=2.2, marker="o", markersize=7, label="Ours (1 seed)"),
                Line2D([], [], color=INK_2, linewidth=1.6, linestyle=(0, (4, 3)), label="Paper (mean, band = ± std, 3 seeds)")]
    axes[2].text(1.5, 71.2, "Our kNN results are identical to the paper's,\nso the dashed lines are hidden underneath",
                 color=INK_2, fontsize=9.5, ha="center")
    header(fig, "Does a bigger image help? Not steadily.",
           "BreastMNIST test accuracy at four image sizes, for three training schemes", handles)
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    fig.savefig(OUT_DIR / "fig1_accuracy_vs_image_size.png", dpi=200)
    plt.close(fig)


def fig2_training_schemes(df: pd.DataFrame):
    """Dot plot: our accuracy per model and scheme at 28px and 224px, with the paper's range behind it."""
    rows = [(m, s) for m in MODEL_COLOR for s in ["kNN", "linearProbing", "endToEnd"]]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.4), sharey=True)

    for ax, size in zip(axes, [28, 224]):
        for i, (model, scheme) in enumerate(rows):
            r = df[(df.architecture == model) & (df.training_procedure == scheme) & (df.img_size == size)].iloc[0]
            y = len(rows) - 1 - i
            std = 0 if pd.isna(r.paper_ACC_std) else r.paper_ACC_std
            ax.plot([r.paper_ACC - std, r.paper_ACC + std], [y, y], color=PAPER_GRAY, alpha=0.45,
                    linewidth=9, solid_capstyle="round")
            ax.plot([r.paper_ACC, r.paper_ACC], [y - 0.22, y + 0.22], color=INK_2, linewidth=1.6)
            ax.plot(r.our_ACC, y, marker="o", markersize=11, color=MODEL_COLOR[model],
                    markeredgecolor="white", markeredgewidth=2, linestyle="none")
            ax.text(r.our_ACC, y + 0.27, f"{r.our_ACC:.1f}", ha="center", va="bottom", fontsize=9.5, color=INK)
        ax.set_title(f"{size}×{size} pixels", loc="left")
        ax.set_xlim(70, 94)
        ax.set_xlabel("Test accuracy (%)")
        ax.grid(axis="y", visible=False)
        ax.axhline(2.5, color=GRID, linewidth=1)
    axes[0].set_yticks(range(len(rows)),
                       [f"{MODEL_NAME[m]} · {SCHEME_NAME[s].replace(' (k = 11)', '')}" for m, s in reversed(rows)])

    handles = [Line2D([], [], color=MODEL_COLOR[m], marker="o", markersize=10, markeredgecolor="white",
                      linestyle="none", label=f"Ours: {MODEL_NAME[m]}") for m in MODEL_COLOR]
    handles += [Line2D([], [], color=INK_2, linewidth=1.6, label="Paper mean"),
                Line2D([], [], color=PAPER_GRAY, alpha=0.45, linewidth=9, label="Paper ± std")]
    header(fig, "At 224×224, cheap training on a foundation model beats full training",
           "BreastMNIST. Linear probing trains only the last layer; end-to-end trains the whole network; kNN trains nothing.",
           handles)
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    fig.savefig(OUT_DIR / "fig2_training_schemes.png", dpi=200)
    plt.close(fig)


def fig3_knn_match(df: pd.DataFrame):
    """Scatter: our kNN accuracy vs the paper's for all 10 models and 4 sizes."""
    knn = df[df.training_procedure == "kNN"].copy()
    same = knn[knn.diff_ACC.abs() < 0.01]
    diff = knn[knn.diff_ACC.abs() >= 0.01]

    fig, ax = plt.subplots(figsize=(8.2, 7.6))
    lo, hi = 72, 90
    ax.plot([lo, hi], [lo, hi], color=AXIS, linestyle=(0, (4, 3)), linewidth=1.4, zorder=1)
    ax.text(hi - 0.3, hi - 1.1, "same as paper", color=INK_2, fontsize=10, ha="right", rotation=45,
            rotation_mode="anchor")
    ax.scatter(same.paper_ACC, same.our_ACC, s=90, color=INK, edgecolor="white", linewidth=2, zorder=3,
               label=f"Identical to the paper ({len(same)})")
    ax.scatter(diff.paper_ACC, diff.our_ACC, s=110, facecolor="white", edgecolor=INK, linewidth=2, zorder=4,
               label=f"Differs by one test image, 0.64 points ({len(diff)})")
    for _, r in diff.iterrows():
        left = r.diff_ACC > 0  # points above the diagonal get their label on the left
        ax.annotate(f"{KNN_NAME[r.architecture]}, {r.img_size}px", xy=(r.paper_ACC, r.our_ACC),
                    xytext=(-12, 6) if left else (10, -14), textcoords="offset points",
                    ha="right" if left else "left", fontsize=9.5, color=INK)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("Paper: kNN test accuracy (%)")
    ax.set_ylabel("Ours: kNN test accuracy (%)")
    ax.legend(loc="lower right", frameon=False, labelcolor=INK_2, fontsize=10)
    fig.text(0.02, 0.985, "kNN reproduced almost exactly", color=INK, fontsize=15, fontweight="bold", va="top")
    fig.text(0.02, 0.945, "10 models × 4 image sizes = 40 results on BreastMNIST (equal results sit on top of each other)", color=INK_2, fontsize=11, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT_DIR / "fig3_knn_match.png", dpi=200)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_comparison()
    missing = df["paper_ACC"].isna().sum()
    if missing:
        print(f"Warning: {missing} runs have no paper value and are left out of the plots.")
    fig1_accuracy_vs_size(df)
    fig2_training_schemes(df)
    fig3_knn_match(df)
    knn = df[df.training_procedure == "kNN"]
    print(f"{len(df)} runs loaded; kNN identical to the paper: {(knn.diff_ACC.abs() < 0.01).sum()} of {len(knn)}")
    print(f"Figures saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
