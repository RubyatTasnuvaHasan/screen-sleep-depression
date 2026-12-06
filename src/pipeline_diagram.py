"""Draw the study-pipeline overview figure (Figure 1 of the paper)."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from config import INK, PALETTE
from utils import save_fig, set_style

BOXES = {
    # key: (x, y, w, h, title, body, colour)
    "data": (0.2, 3.1, 2.3, 1.5, "Data (N = 4,810)",
             "Summary scores +\nitem-level survey\n(screen, sleep, BDI-21)", INK["muted"]),
    "prep": (3.1, 3.1, 2.5, 1.5, "Preparation",
             "Merge & integrity checks\nLeakage audit (BDI items)\nCronbach's alpha\nFeature engineering", INK["muted"]),
    "stats": (6.4, 5.35, 2.8, 1.25, "RQ1-2  Statistics",
              "Regression, sex interactions\nBootstrap mediation", PALETTE[0]),
    "clust": (6.4, 3.9, 2.8, 1.25, "RQ3  Clustering",
              "K-means / GMM / Ward\nLifestyle phenotypes\nSymptom subtypes", PALETTE[2]),
    "ml": (6.4, 2.45, 2.8, 1.25, "RQ4  Classical ML",
           "8 tuned models (SVM, RF, AdaBoost,\nKNN, XGBoost, Bagging, LR, DT)", PALETTE[1]),
    "dl": (6.4, 1.0, 2.8, 1.25, "RQ4  Deep learning",
           "ANN, LSTM, Bi-LSTM, 1D-CNN\n+ proposed multi-task ANN", PALETTE[6]),
    "xai": (10.0, 1.7, 2.6, 1.5, "Evaluation & XAI",
            "Shared hold-out test set\nDeLong, decision curves\nSHAP, permutation, PDP", PALETTE[4]),
    "out": (10.0, 4.3, 2.6, 1.5, "Outputs",
            "29 figures, 17 tables\nExcel metrics report\nResearch paper", INK["muted"]),
}
ARROWS = [("data", "prep"), ("prep", "stats"), ("prep", "clust"), ("prep", "ml"), ("prep", "dl"),
          ("ml", "xai"), ("dl", "xai"), ("stats", "out"), ("clust", "out"), ("xai", "out")]


def _anchor(key, side):
    x, y, w, h = BOXES[key][:4]
    return {"left": (x, y + h / 2), "right": (x + w, y + h / 2),
            "top": (x + w / 2, y + h), "bottom": (x + w / 2, y)}[side]


def run():
    set_style()
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0.7, 6.8)
    ax.axis("off")
    for key, (x, y, w, h, title, body, color) in BOXES.items():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    linewidth=1.6, edgecolor=color, facecolor=INK["surface"]))
        ax.add_patch(FancyBboxPatch((x, y + h - 0.38), w, 0.38,
                                    boxstyle="round,pad=0.02,rounding_size=0.12",
                                    linewidth=0, facecolor=color, alpha=0.18))
        ax.text(x + w / 2, y + h - 0.19, title, ha="center", va="center", fontsize=10,
                fontweight="bold", color=INK["primary"])
        ax.text(x + w / 2, y + (h - 0.38) / 2, body, ha="center", va="center", fontsize=8.5,
                color=INK["secondary"], linespacing=1.4)
    for a, b in ARROWS:
        if a == "prep":
            start, end = _anchor(a, "right"), _anchor(b, "left")
        elif b == "xai":
            start, end = _anchor(a, "right"), _anchor(b, "left")
        elif a == "xai":
            start, end = _anchor(a, "top"), _anchor(b, "bottom")
        else:
            start, end = _anchor(a, "right"), _anchor(b, "left")
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12,
                                     color=INK["muted"], lw=1.2, connectionstyle="arc3,rad=0"))
    ax.set_title("Study pipeline", fontsize=13)
    save_fig(fig, "fig00_pipeline")


if __name__ == "__main__":
    run()
