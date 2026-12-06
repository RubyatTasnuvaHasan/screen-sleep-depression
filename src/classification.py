"""Supervised machine learning (RQ4): can non-clinical screen & sleep data screen
for depression, and which feature groups carry the signal?

Eight classical models from the course report template (Classification ML sheet):
SVM, Random Forest, AdaBoost, KNN, XGBoost, Bagging, Logistic Regression and
Decision Tree. The four deep models (ANN, LSTM, Bi-LSTM, 1D-CNN) and the proposed
multi-task ANN are in deep_learning.py.

Protocol
--------
* One stratified 80/20 hold-out split shared by every model (and by the deep
  learning script), so test-set results are directly comparable.
* Hyper-parameters tuned with RandomizedSearchCV (5-fold stratified CV, ROC-AUC)
  on the training set only.
* Class imbalance (16% positive) handled with class weights.
* Decision threshold chosen on out-of-fold training predictions (Youden J),
  never on the test set.
* Train / validation / test accuracy at that threshold: train = refit model on
  the training set, validation = out-of-fold predictions of 5-fold CV, test =
  hold-out set.
* Test metrics: accuracy, balanced accuracy, sensitivity, specificity, precision,
  F1, ROC-AUC (+ bootstrap 95% CI), PR-AUC, Cohen's kappa, MCC.
* Ablation study across predictor groups (sex / screen / sleep / combinations).
"""
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (RandomizedSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_predict, cross_val_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import (CV_FOLDS, FEATURE_SETS, FULL_FEATURES, INK, MODEL_DIR, PALETTE,
                    PRED_DIR, SEED, TARGET)
from data_loader import load_data, train_test
from utils import (SEQ_CMAP, bootstrap_auc_ci, classification_metrics, load_xgboost,
                   save_fig, save_table, set_seed, set_style, youden_threshold)

XGBClassifier = load_xgboost()

N_ITER = 25
CV = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)


def outer_jobs(estimator) -> int:
    """XGBoost already uses every core internally, and its libomp workaround
    (utils.load_xgboost) does not reach joblib worker processes, so CV loops
    around XGBoost run in-process."""
    parts = [estimator] + list(estimator.get_params(deep=True).values())
    return 1 if any(isinstance(p, XGBClassifier) for p in parts) else -1


def model_zoo(pos_weight: float):
    """(estimator, search space) for each model family."""
    scaled = lambda est: Pipeline([("scale", StandardScaler()), ("clf", est)])
    return {
        "Logistic Regression": (
            scaled(LogisticRegression(class_weight="balanced", solver="liblinear", max_iter=2000)),
            {"clf__C": loguniform(1e-3, 1e2), "clf__penalty": ["l1", "l2"]}),
        "KNN": (
            scaled(KNeighborsClassifier()),
            {"clf__n_neighbors": randint(15, 400), "clf__weights": ["uniform", "distance"],
             "clf__p": [1, 2]}),
        "SVM": (
            scaled(SVC(kernel="rbf", class_weight="balanced", probability=True,
                       random_state=SEED)),
            {"clf__C": loguniform(1e-2, 1e1), "clf__gamma": loguniform(1e-3, 1e0)}),
        "Decision Tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
            {"max_depth": randint(2, 10), "min_samples_leaf": randint(10, 120),
             "criterion": ["gini", "entropy"]}),
        "Random Forest": (
            RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample",
                                   n_jobs=-1, random_state=SEED),
            {"max_depth": randint(3, 14), "min_samples_leaf": randint(5, 60),
             "max_features": uniform(0.2, 0.7)}),
        # Decision stumps: the classic AdaBoost weak learner. Deeper class-weighted trees
        # make some boosting rounds "worse than random" and score lower in CV.
        "AdaBoost": (
            AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1, class_weight="balanced"),
                               random_state=SEED),
            {"n_estimators": randint(50, 500), "learning_rate": loguniform(0.01, 1.0)}),
        "Bagging": (
            BaggingClassifier(estimator=DecisionTreeClassifier(class_weight="balanced"),
                              n_estimators=200, random_state=SEED),
            {"estimator__max_depth": randint(3, 12), "estimator__min_samples_leaf": randint(5, 60),
             "max_samples": uniform(0.5, 0.5), "max_features": uniform(0.5, 0.5)}),
        "XGBoost": (
            XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                          scale_pos_weight=pos_weight, n_jobs=-1, random_state=SEED,
                          tree_method="hist"),
            {"n_estimators": randint(100, 600), "max_depth": randint(2, 6),
             "learning_rate": loguniform(0.01, 0.2), "subsample": uniform(0.6, 0.4),
             "colsample_bytree": uniform(0.5, 0.5), "min_child_weight": randint(1, 20),
             "reg_lambda": loguniform(0.1, 20)}),
    }


def tune(name, estimator, space, X, y):
    if not space:
        return clone(estimator).fit(X, y), {}, np.nan
    search = RandomizedSearchCV(estimator, space, n_iter=N_ITER, scoring="roc_auc", cv=CV,
                                n_jobs=outer_jobs(estimator), random_state=SEED, refit=True)
    search.fit(X, y)
    return search.best_estimator_, search.best_params_, search.best_score_


def evaluate(name, model, X_tr, y_tr, X_te, y_te):
    """OOF threshold on training data, then train / validation / test metrics."""
    jobs = outer_jobs(model)
    oof = cross_val_predict(clone(model), X_tr, y_tr, cv=CV, method="predict_proba",
                            n_jobs=jobs)[:, 1]
    thr = youden_threshold(y_tr, oof)
    cv_auc = cross_val_score(clone(model), X_tr, y_tr, cv=CV, scoring="roc_auc", n_jobs=jobs)
    prob = model.predict_proba(X_te)[:, 1]
    m = {"Train accuracy": accuracy_score(y_tr, model.predict_proba(X_tr)[:, 1] >= thr),
         "Val accuracy": accuracy_score(y_tr, oof >= thr)}
    m.update(classification_metrics(y_te, prob, thr))
    m["CV ROC-AUC mean"], m["CV ROC-AUC sd"] = cv_auc.mean(), cv_auc.std()
    m["AUC 95% CI low"], m["AUC 95% CI high"] = bootstrap_auc_ci(y_te, prob)
    return m, prob


def train_all(df):
    X_tr, X_te, y_tr, y_te = train_test(df, FULL_FEATURES)
    pos_weight = (y_tr == 0).sum() / (y_tr == 1).sum()
    results, probs, fitted, params = {}, {}, {}, {}

    baseline = DummyClassifier(strategy="prior").fit(X_tr, y_tr)
    probs["Baseline (prior)"] = baseline.predict_proba(X_te)[:, 1]
    results["Baseline (prior)"] = classification_metrics(y_te, probs["Baseline (prior)"], y_tr.mean())

    for name, (est, space) in model_zoo(pos_weight).items():
        t0 = time.time()
        model, best, cv_best = tune(name, est, space, X_tr, y_tr)
        results[name], probs[name] = evaluate(name, model, X_tr, y_tr, X_te, y_te)
        results[name]["Train time (s)"] = time.time() - t0
        fitted[name], params[name] = model, best
        print(f"  {name:24s} CV AUC={results[name]['CV ROC-AUC mean']:.3f} "
              f"test AUC={results[name]['ROC-AUC']:.3f}  ({time.time() - t0:.0f}s)")

    table = pd.DataFrame(results).T
    pred = pd.DataFrame(probs, index=X_te.index).assign(y_true=y_te.values,
                                                        sex=df.loc[X_te.index, "sex"].values)
    pred.to_csv(PRED_DIR / "classical_test_predictions.csv")
    for name, model in fitted.items():
        joblib.dump(model, MODEL_DIR / f"{name.lower().replace(' ', '_')}.joblib")
    clean = {m: {k: (round(float(v), 5) if isinstance(v, np.floating) else v) for k, v in p.items()}
             for m, p in params.items()}
    save_table(pd.Series({k: str(v) for k, v in clean.items()}, name="best_params").to_frame(),
               "best_hyperparameters")
    return table, pred, fitted, (X_tr, X_te, y_tr, y_te)


# ---------------------------------------------------------------------------
# Ablation: which predictor groups matter?
# ---------------------------------------------------------------------------
def ablation(df):
    rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    learners = {
        "Logistic Regression": Pipeline([("scale", StandardScaler()),
                                         ("clf", LogisticRegression(class_weight="balanced",
                                                                    max_iter=2000))]),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                                 subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                                 scale_pos_weight=5.1, n_jobs=-1, random_state=SEED),
    }
    sets = dict(FEATURE_SETS)
    sets["All + engineered"] = FULL_FEATURES
    rows = []
    for set_name, feats in sets.items():
        for lname, learner in learners.items():
            s = cross_val_score(learner, df[feats], df[TARGET], cv=rcv, scoring="roc_auc",
                                n_jobs=outer_jobs(learner))
            rows.append({"Feature set": set_name, "Model": lname, "n features": len(feats),
                         "AUC mean": s.mean(), "AUC sd": s.std()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_roc_pr(pred, table):
    order = table.sort_values("ROC-AUC", ascending=False).index
    order = [m for m in order if m != "Baseline (prior)"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    colors = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(order)}
    for m in order:
        fpr, tpr, _ = roc_curve(pred.y_true, pred[m])
        lw = 2.4 if m == order[0] else 1.4
        axes[0].plot(fpr, tpr, color=colors[m], lw=lw, label=f"{m} ({table.loc[m, 'ROC-AUC']:.3f})")
        p, r, _ = precision_recall_curve(pred.y_true, pred[m])
        axes[1].plot(r, p, color=colors[m], lw=lw, label=f"{m} ({table.loc[m, 'PR-AUC']:.3f})")
    axes[0].plot([0, 1], [0, 1], ls="--", color=INK["muted"], lw=1)
    axes[0].set(xlabel="False positive rate (1 - specificity)", ylabel="True positive rate (sensitivity)",
                title="A. ROC curves (test set)")
    prev = pred.y_true.mean()
    axes[1].axhline(prev, ls="--", color=INK["muted"], lw=1)
    axes[1].text(0.98, prev + 0.01, f"prevalence = {prev:.2f}", ha="right", fontsize=8,
                 color=INK["secondary"])
    axes[1].set(xlabel="Recall (sensitivity)", ylabel="Precision (PPV)",
                title="B. Precision-recall curves (test set)")
    for ax in axes:
        ax.legend(fontsize=7.5, loc="lower right" if ax is axes[0] else "upper right")
    fig.tight_layout()
    save_fig(fig, "fig15_roc_pr_classical")


def plot_metric_heatmap(table):
    cols = ["Accuracy", "Balanced accuracy", "Sensitivity", "Specificity", "Precision", "F1",
            "ROC-AUC", "PR-AUC", "Kappa", "MCC"]
    t = table[cols].sort_values("ROC-AUC", ascending=False).astype(float)
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.heatmap(t, annot=True, fmt=".3f", cmap=SEQ_CMAP, vmin=0, vmax=1, linewidths=2,
                linecolor=INK["surface"], cbar_kws={"label": "Score"}, ax=ax,
                annot_kws={"size": 8.5})
    ax.set_title("Test-set performance of classical models (threshold = Youden J on OOF training)")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(False)
    save_fig(fig, "fig16_metric_heatmap_classical")


def plot_confusions(pred, table):
    top = table.drop("Baseline (prior)").sort_values("ROC-AUC", ascending=False).index[:3]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    for ax, m in zip(axes, top):
        y_hat = (pred[m] >= table.loc[m, "Threshold"]).astype(int)
        ConfusionMatrixDisplay.from_predictions(pred.y_true, y_hat, ax=ax, cmap=SEQ_CMAP,
                                                colorbar=False,
                                                display_labels=["Not dep.", "Depressed"])
        ax.set_title(f"{m}\nSens={table.loc[m, 'Sensitivity']:.2f}  "
                     f"Spec={table.loc[m, 'Specificity']:.2f}", fontsize=10)
        ax.grid(False)
    fig.tight_layout()
    save_fig(fig, "fig17_confusion_matrices")


def plot_calibration(pred, table):
    top = table.drop("Baseline (prior)").sort_values("ROC-AUC", ascending=False).index[:4]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], ls="--", color=INK["muted"], lw=1, label="Perfect calibration")
    for i, m in enumerate(top):
        frac, mean_pred = calibration_curve(pred.y_true, pred[m], n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac, marker="o", color=PALETTE[i], label=m)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed fraction depressed",
           title="Calibration (class-weighted models over-predict risk)")
    ax.legend(fontsize=8)
    save_fig(fig, "fig18_calibration")


def plot_ablation(abl):
    order = list(FEATURE_SETS) + ["All + engineered"]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    x = np.arange(len(order))
    for k, (model, color) in enumerate([("Logistic Regression", PALETTE[0]), ("XGBoost", PALETTE[1])]):
        t = abl[abl.Model == model].set_index("Feature set").loc[order]
        bars = ax.bar(x + (k - 0.5) * 0.38, t["AUC mean"], 0.35, yerr=t["AUC sd"], capsize=3,
                      color=color, label=model, error_kw={"ecolor": INK["secondary"], "lw": 1})
        ax.bar_label(bars, fmt="%.3f", fontsize=7.5, padding=3, color=INK["secondary"])
    ax.axhline(0.5, ls="--", color=INK["muted"], lw=1)
    ax.set_xticks(x, order)
    ax.set_ylim(0.45, 0.85)
    ax.set(ylabel="ROC-AUC (5x3 repeated CV, mean +/- SD)",
           title="Ablation: sleep carries most of the predictive signal; screen time adds little")
    ax.legend(loc="upper left")
    save_fig(fig, "fig19_feature_ablation")


def subgroup_auc(pred, table):
    rows = []
    for m in table.drop("Baseline (prior)").index:
        row = {"Model": m}
        for sex in ("Boy", "Girl"):
            sub = pred[pred.sex == sex]
            row[f"AUC {sex}s"] = roc_auc_score(sub.y_true, sub[m])
            thr = table.loc[m, "Threshold"]
            yhat = sub[m] >= thr
            row[f"Sensitivity {sex}s"] = (yhat & (sub.y_true == 1)).sum() / (sub.y_true == 1).sum()
            row[f"Specificity {sex}s"] = (~yhat & (sub.y_true == 0)).sum() / (sub.y_true == 0).sum()
        rows.append(row)
    return pd.DataFrame(rows).set_index("Model")


def run():
    set_style()
    set_seed()
    print("[Classical ML]")
    df = load_data()
    table, pred, fitted, splits = train_all(df)
    save_table(table, "table12_classical_test_metrics")
    save_table(subgroup_auc(pred, table), "table13_subgroup_performance_by_sex")
    plot_roc_pr(pred, table)
    plot_metric_heatmap(table)
    plot_confusions(pred, table)
    plot_calibration(pred, table)
    print("  running ablation ...")
    abl = ablation(df)
    save_table(abl, "table14_feature_ablation", index=False)
    plot_ablation(abl)
    return table


if __name__ == "__main__":
    run()
