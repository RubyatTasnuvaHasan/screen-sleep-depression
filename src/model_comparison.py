"""Head-to-head comparison of all classical and deep models on the shared test set.

* Unified metric table (classical + deep learning).
* DeLong test for correlated ROC curves: every model vs logistic regression.
* Decision-curve analysis (net benefit) - is any model clinically useful as a
  screening aid across plausible risk thresholds?
* Train / validation / test accuracy of every model (over-fitting check).
* The course "Report Template2.xlsx" (Classification ML sheet) filled with every
  model's metrics -> results/tables/classification_report.xlsx.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_curve

from config import INK, PALETTE, PRED_DIR, ROOT, TAB_DIR
from utils import save_fig, save_table, set_style

REFERENCE = "Logistic Regression"
DEEP = {"ANN", "LSTM", "Bi-LSTM", "1D-CNN"}
PROPOSED = "MTL-ANN (proposed)"
REPORT_TEMPLATE = ROOT.parent / "Report Template2.xlsx"   # course template, kept outside the repo
SHEET = "Classification ML"
# template column header -> column of the final metrics table
REPORT_COLUMNS = {"Train_accuracy": "Train accuracy", "Val_accuracy": "Val accuracy",
                  "Test_accuracy": "Accuracy", "F1_score": "F1", "Kappa": "Kappa",
                  "Recall": "Sensitivity", "Precision": "Precision", "AUC": "ROC-AUC"}


# ---------------------------------------------------------------------------
# DeLong test (Sun & Xu 2014 fast implementation)
# ---------------------------------------------------------------------------
def _midrank(x):
    order = np.argsort(x)
    xs = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = t
    return out


def delong_test(y, p1, p2):
    """Two-sided p-value for H0: AUC(p1) == AUC(p2) on the same samples."""
    y = np.asarray(y)
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    preds = np.vstack([p1, p2])
    v01, v10, aucs = [], [], []
    for p in preds:
        tx, ty, tz = _midrank(p[pos]), _midrank(p[neg]), _midrank(p)
        aucs.append((tz[pos].sum() - m * (m + 1) / 2) / (m * n))
        v01.append((tz[pos] - tx) / n)
        v10.append(1 - (tz[neg] - ty) / m)
    s = np.cov(np.vstack(v01)) / m + np.cov(np.vstack(v10)) / n
    diff = aucs[0] - aucs[1]
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    z = diff / np.sqrt(var) if var > 0 else 0.0
    return aucs[0], aucs[1], float(2 * stats.norm.sf(abs(z)))


# ---------------------------------------------------------------------------
# Decision-curve analysis
# ---------------------------------------------------------------------------
def net_benefit(y, p, thresholds):
    y = np.asarray(y)
    n = len(y)
    out = []
    for t in thresholds:
        pred = p >= t
        tp = (pred & (y == 1)).sum()
        fp = (pred & (y == 0)).sum()
        out.append(tp / n - fp / n * t / (1 - t))
    return np.array(out)


def recalibrate(y, p):
    """Platt-style recalibration so class-weighted probabilities are comparable on
    the absolute risk scale needed by decision curves (fitted on the test labels,
    so DCA is descriptive only)."""
    from sklearn.linear_model import LogisticRegression
    logit = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    lr = LogisticRegression().fit(logit.reshape(-1, 1), y)
    return lr.predict_proba(logit.reshape(-1, 1))[:, 1]


def run():
    set_style()
    print("[Model comparison]")
    classical = pd.read_csv(PRED_DIR / "classical_test_predictions.csv", index_col=0)
    deep = pd.read_csv(PRED_DIR / "deep_test_predictions.csv", index_col=0)
    assert (classical.index == deep.index).all() and (classical.y_true == deep.y_true).all(), \
        "classical and deep models must share the identical test set"
    preds = classical.drop(columns=["y_true", "sex"]).join(deep.drop(columns=["y_true", "sex"]))
    y = classical.y_true.values

    metrics = pd.concat([pd.read_csv(TAB_DIR / "table12_classical_test_metrics.csv", index_col=0),
                         pd.read_csv(TAB_DIR / "table15_deep_learning_test_metrics.csv", index_col=0)])
    rows = []
    for m in preds.columns:
        if m in (REFERENCE, "Baseline (prior)"):
            continue
        a1, a2, p = delong_test(y, preds[m].values, preds[REFERENCE].values)
        rows.append({"Model": m, "AUC": a1, f"AUC {REFERENCE}": a2, "Difference": a1 - a2,
                     "DeLong p": p})
    delong = pd.DataFrame(rows).set_index("Model")
    cols = ["Train accuracy", "Val accuracy", "Accuracy", "Balanced accuracy", "Sensitivity", "Specificity", "Precision", "F1",
            "ROC-AUC", "AUC 95% CI low", "AUC 95% CI high", "PR-AUC", "Kappa", "MCC",
            "CV ROC-AUC mean", "CV ROC-AUC sd"]
    final = metrics[cols].join(delong[["DeLong p"]]).sort_values("ROC-AUC", ascending=False)
    save_table(final, "table17_all_models_final")

    # ROC for four representative models (all models are compared in fig27)
    show = ["Logistic Regression", "XGBoost", "ANN", PROPOSED]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    for i, m in enumerate(show):
        fpr, tpr, _ = roc_curve(y, preds[m])
        ax.plot(fpr, tpr, lw=2, color=PALETTE[i],
                label=f"{m}: {final.loc[m, 'ROC-AUC']:.3f} [{final.loc[m, 'AUC 95% CI low']:.2f}-"
                      f"{final.loc[m, 'AUC 95% CI high']:.2f}]")
    ax.plot([0, 1], [0, 1], ls="--", color=INK["muted"], lw=1)
    ax.set(xlabel="1 - specificity", ylabel="Sensitivity",
           title="A. ROC on the shared test set (AUC [95% CI])")
    ax.legend(fontsize=8, loc="lower right")

    ax = axes[1]
    thr = np.linspace(0.05, 0.6, 56)
    prev = y.mean()
    ax.plot(thr, prev - (1 - prev) * thr / (1 - thr), color=INK["muted"], lw=1.2, ls="--",
            label="Screen everyone")
    ax.axhline(0, color=INK["primary"], lw=1, label="Screen no-one")
    for i, m in enumerate(show):
        ax.plot(thr, net_benefit(y, recalibrate(y, preds[m].values), thr), color=PALETTE[i],
                label=m)
    ax.set_ylim(-0.03, prev + 0.02)
    ax.set(xlabel="Risk threshold for referral", ylabel="Net benefit",
           title="B. Decision-curve analysis (recalibrated probabilities)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "fig26_all_models_roc_dca")

    # Forest-style AUC comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    t = final.drop("Baseline (prior)").sort_values("ROC-AUC")
    yy = np.arange(len(t))
    colors = [PALETTE[2] if m == PROPOSED else PALETTE[1] if m in DEEP else PALETTE[0]
              for m in t.index]
    ax.errorbar(t["ROC-AUC"], yy, xerr=[t["ROC-AUC"] - t["AUC 95% CI low"],
                                        t["AUC 95% CI high"] - t["ROC-AUC"]],
                fmt="none", ecolor=INK["axis"], capsize=3, lw=1.5)
    ax.scatter(t["ROC-AUC"], yy, c=colors, s=60, zorder=3)
    for yi, (auc, p) in enumerate(zip(t["ROC-AUC"], t["DeLong p"])):
        ax.text(t["AUC 95% CI high"].iloc[yi] + 0.004, yi,
                f"{auc:.3f}" + ("" if np.isnan(p) else f"  (p={p:.2f})"), va="center", fontsize=8,
                color=INK["secondary"])
    ax.set_yticks(yy, t.index)
    ax.set(xlabel="Test ROC-AUC with bootstrap 95% CI",
           title="Model comparison (p = DeLong test vs logistic regression)")
    ax.set_xlim(t["AUC 95% CI low"].min() - 0.01, t["AUC 95% CI high"].max() + 0.07)
    handles = [plt.Line2D([], [], marker="o", ls="none", color=PALETTE[0], label="Classical ML"),
               plt.Line2D([], [], marker="o", ls="none", color=PALETTE[1], label="Deep learning"),
               plt.Line2D([], [], marker="o", ls="none", color=PALETTE[2], label="Proposed (MTL-ANN)")]
    ax.legend(handles=handles, loc="lower right")
    save_fig(fig, "fig27_auc_forest")

    plot_accuracy(final, y)
    write_excel_report(final)


def plot_accuracy(final, y):
    """Grouped train / validation / test accuracy - shows over-fitting at a glance."""
    t = final.drop("Baseline (prior)").sort_values("ROC-AUC")
    fig, ax = plt.subplots(figsize=(8.5, 6))
    yy = np.arange(len(t))
    for k, (col, label) in enumerate([("Train accuracy", "Train"), ("Val accuracy", "Validation (OOF)"),
                                      ("Accuracy", "Test")]):
        ax.barh(yy + (k - 1) * 0.27, t[col], 0.25, color=PALETTE[k], label=label)
    majority = 1 - y.mean()
    ax.axvline(majority, color=INK["muted"], ls="--", lw=1)
    ax.text(majority, len(t) - 0.4, f" majority class\n {majority:.1%}", fontsize=8,
            color=INK["secondary"], va="top")
    ax.set_yticks(yy, t.index)
    ax.set_xlim(0.5, 1.0)
    ax.set(xlabel="Accuracy at the Youden threshold",
           title="Train, validation and test accuracy of all models")
    ax.legend(loc="lower right")
    save_fig(fig, "fig28_accuracy_train_val_test")


def write_excel_report(final):
    """Fill the course template's Classification ML sheet (or an equivalent new workbook)."""
    from openpyxl import Workbook, load_workbook
    from openpyxl.styles import Font

    if REPORT_TEMPLATE.exists():
        wb = load_workbook(REPORT_TEMPLATE)
        ws = wb[SHEET]
    else:
        wb = Workbook()
        ws = wb.active
        ws.title = SHEET
        ws["B3"] = "Model"
        for j, h in enumerate(REPORT_COLUMNS, start=3):
            ws.cell(row=3, column=j, value=h)
    header = {ws.cell(row=3, column=j).value: j for j in range(2, ws.max_column + 1)
              if ws.cell(row=3, column=j).value}
    rows = {ws.cell(row=i, column=2).value: i for i in range(4, ws.max_row + 1)
            if ws.cell(row=i, column=2).value}
    next_row = max(rows.values(), default=3) + 1
    for model in [m for m in final.index if m != "Baseline (prior)"]:
        if model not in rows:                         # e.g. the proposed method
            rows[model] = next_row
            ws.cell(row=next_row, column=2, value=model).font = Font(bold=True)
            next_row += 1
        for col, metric in REPORT_COLUMNS.items():
            ws.cell(row=rows[model], column=header[col], value=round(float(final.loc[model, metric]), 4))
    notes = [
        "Notes",
        "Task: binary classification of depression (BDI >= 14) from screen-time, sleep and sex features; "
        "BDI items excluded (target leakage). Shared stratified 80/20 split (train n=3,848, test n=962).",
        "Decision threshold for every model = Youden J on 5-fold out-of-fold training predictions.",
        "Train_accuracy = final model on the training set; Val_accuracy = 5-fold out-of-fold "
        "predictions on the training set; Test_accuracy, F1, Kappa, Recall, Precision, AUC = hold-out test set.",
        "Accuracy is below the ~84% majority-class rate because the threshold trades accuracy for "
        "recall of the 16.4% minority class; AUC, F1, Kappa and Recall are the informative metrics.",
        "KNN's Train_accuracy of 1.0 is an artefact of distance weighting (each training point is its own "
        "nearest neighbour); its Val_accuracy shows its real performance.",
        "Deep models (ANN, LSTM, Bi-LSTM, 1D-CNN, MTL-ANN) are 5-seed ensembles; MTL-ANN is the proposed "
        "multi-task method (not one of the template models).",
    ]
    r0 = next_row + 1
    for i, text in enumerate(notes):
        cell = ws.cell(row=r0 + i, column=2, value=text)
        if i == 0:
            cell.font = Font(bold=True)
    path = TAB_DIR / "classification_report.xlsx"
    wb.save(path)
    print(f"  [xlsx] {path.relative_to(ROOT)}")


if __name__ == "__main__":
    run()
