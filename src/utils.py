"""Shared helpers: plot styling, figure/table saving, classification metrics."""
import json
import random
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)

from config import DIV_CMAP_HEX, FIG_DIR, INK, PALETTE, SEED, SEQ_CMAP_HEX, TAB_DIR

# Spurious matmul RuntimeWarnings from numpy + Apple Accelerate (results unaffected)
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*encountered in matmul")

SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ_CMAP_HEX)
DIV_CMAP = LinearSegmentedColormap.from_list("div_blue_red", DIV_CMAP_HEX)


def load_xgboost():
    """Import XGBClassifier, working around a missing OpenMP runtime on macOS.

    XGBoost needs libomp. If it is not installed system-wide (`brew install libomp`),
    the copy bundled with PyTorch is pre-loaded instead.
    """
    try:
        from xgboost import XGBClassifier
        return XGBClassifier
    except Exception:
        import ctypes
        import glob
        import os
        import torch
        for lib in glob.glob(os.path.join(os.path.dirname(torch.__file__), "lib", "libomp*.dylib")):
            ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
        import importlib
        import sys
        for mod in [m for m in sys.modules if m.startswith("xgboost")]:
            del sys.modules[mod]
        return importlib.import_module("xgboost").XGBClassifier


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def set_style() -> None:
    """Thin marks, recessive grid and axes, system sans font."""
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "figure.facecolor": INK["surface"],
        "axes.facecolor": INK["surface"],
        "axes.edgecolor": INK["axis"],
        "axes.labelcolor": INK["secondary"],
        "axes.titlecolor": INK["primary"],
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
        "grid.color": INK["grid"],
        "grid.linewidth": 0.6,
        "xtick.color": INK["muted"],
        "ytick.color": INK["muted"],
        "xtick.labelcolor": INK["secondary"],
        "ytick.labelcolor": INK["secondary"],
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 2,
        "lines.markersize": 6,
        "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    })


def save_fig(fig, name: str) -> None:
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  [fig] {path.relative_to(FIG_DIR.parents[1])}")


def save_table(df: pd.DataFrame, name: str, index: bool = True) -> None:
    path = TAB_DIR / f"{name}.csv"
    df.to_csv(path, index=index, float_format="%.4f")
    print(f"  [tab] {path.relative_to(TAB_DIR.parents[1])}")


def save_json(obj, name: str) -> None:
    path = TAB_DIR / f"{name}.json"
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)
    print(f"  [json] {path.relative_to(TAB_DIR.parents[1])}")


def youden_threshold(y_true, y_prob) -> float:
    """Probability threshold that maximises sensitivity + specificity - 1."""
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    return float(thr[np.argmax(tpr - fpr)])


def classification_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    """Full metric panel required by the course template."""
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced accuracy": balanced_accuracy_score(y_true, y_pred),
        "Sensitivity": recall_score(y_true, y_pred, zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_prob),
        "PR-AUC": average_precision_score(y_true, y_prob),
        "Kappa": cohen_kappa_score(y_true, y_pred),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "Threshold": threshold,
    }


def bootstrap_auc_ci(y_true, y_prob, n_boot: int = 1000, seed: int = SEED):
    """Percentile 95% CI for ROC-AUC by resampling the test set."""
    rng = np.random.default_rng(seed)
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].min() == y_true[idx].max():
            continue
        aucs.append(roc_auc_score(y_true[idx], y_prob[idx]))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def cramers_v(confusion: pd.DataFrame) -> float:
    from scipy.stats import chi2_contingency
    chi2 = chi2_contingency(confusion)[0]
    n = confusion.values.sum()
    r, k = confusion.shape
    return float(np.sqrt(chi2 / (n * (min(r, k) - 1))))


def cohens_d(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                     / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / pooled)
