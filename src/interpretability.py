"""Explainable AI (RQ4): what drives the predictions?

* SHAP (TreeExplainer) for the tuned XGBoost model - global importance,
  beeswarm and dependence plots (screen time / sleep quality, coloured by sex).
* Permutation importance (drop in test ROC-AUC) for logistic regression,
  random forest and XGBoost - a model-agnostic cross-check.
* Standardised logistic-regression coefficients (L1-regularised).
* Partial dependence curves for the four most important features.
"""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import PartialDependenceDisplay, permutation_importance

from config import FULL_FEATURES, INK, MODEL_DIR, PALETTE, PRETTY, SEED
from data_loader import load_data, train_test
from utils import load_xgboost, save_fig, save_table, set_style

load_xgboost()   # registers xgboost (libomp workaround) before unpickling models

MODELS = {"Logistic Regression": "logistic_regression.joblib",
          "Random Forest": "random_forest.joblib",
          "XGBoost": "xgboost.joblib"}


def pretty(cols):
    return [PRETTY.get(c, c) for c in cols]


def shap_analysis(model, X_te):
    explainer = shap.TreeExplainer(model)
    sv = explainer(X_te)
    sv.feature_names = pretty(X_te.columns)
    mean_abs = pd.Series(np.abs(sv.values).mean(axis=0), index=X_te.columns,
                         name="mean |SHAP|").sort_values(ascending=False)

    plt.figure(figsize=(8, 6))
    shap.plots.beeswarm(sv, max_display=16, show=False, color=plt.get_cmap("coolwarm"))
    fig = plt.gcf()
    fig.axes[0].set_title("SHAP summary - XGBoost (test set)")
    fig.axes[0].set_xlabel("SHAP value (impact on log-odds of depression)")
    save_fig(fig, "fig22_shap_beeswarm")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    girl = X_te["is_girl"].values == 1
    for ax, col in zip(axes, ["sqi_fall_asleep_1to6", "avg_sleep_hours", "screen_normal_day_1to6"]):
        j = list(X_te.columns).index(col)
        jitter = np.random.default_rng(SEED).normal(0, 0.06, len(X_te)) \
            if X_te[col].nunique() < 10 else 0
        for mask, sex, color in [(~girl, "Boys", PALETTE[0]), (girl, "Girls", PALETTE[1])]:
            ax.scatter(X_te[col].values[mask] + (jitter[mask] if np.ndim(jitter) else 0),
                       sv.values[mask, j], s=9, alpha=0.45, color=color, label=sex, linewidths=0)
        ax.axhline(0, color=INK["muted"], lw=1, ls="--")
        ax.set(xlabel=PRETTY.get(col, col), ylabel="SHAP value", title=f"Dependence: {PRETTY.get(col, col)}")
        ax.legend()
    fig.tight_layout()
    save_fig(fig, "fig23_shap_dependence")
    return mean_abs


def permutation_table(models, X_te, y_te):
    frames = {}
    for name, model in models.items():
        r = permutation_importance(model, X_te, y_te, scoring="roc_auc", n_repeats=30,
                                   random_state=SEED, n_jobs=1)
        frames[name] = pd.Series(r.importances_mean, index=X_te.columns)
        frames[f"{name} sd"] = pd.Series(r.importances_std, index=X_te.columns)
    return pd.DataFrame(frames)


def plot_importance(perm, shap_imp, lr_coef):
    order = perm[["Logistic Regression", "Random Forest", "XGBoost"]].mean(axis=1) \
        .sort_values().index
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), sharey=True)
    y = np.arange(len(order))
    ax = axes[0]
    for k, m in enumerate(["Logistic Regression", "Random Forest", "XGBoost"]):
        ax.barh(y + (k - 1) * 0.27, perm.loc[order, m], 0.25, xerr=perm.loc[order, f"{m} sd"],
                color=PALETTE[k], label=m, error_kw={"ecolor": INK["muted"], "lw": 0.8})
    ax.set_yticks(y, pretty(order))
    ax.axvline(0, color=INK["muted"], lw=1)
    ax.set(xlabel="Drop in test ROC-AUC when permuted", title="A. Permutation importance")
    ax.legend(loc="lower right")

    ax = axes[1]
    ax.barh(y, shap_imp.reindex(order), color=PALETTE[2])
    ax.set(xlabel="Mean |SHAP value|", title="B. SHAP importance (XGBoost)")

    ax = axes[2]
    c = lr_coef.reindex(order)
    ax.barh(y, c, color=[PALETTE[7] if v > 0 else PALETTE[0] for v in c])
    ax.axvline(0, color=INK["muted"], lw=1)
    ax.set(xlabel="Standardised coefficient (log-odds per SD)",
           title="C. L1 logistic regression (red = risk, blue = protective)")
    fig.tight_layout()
    save_fig(fig, "fig24_feature_importance_comparison")


def plot_pdp(model, X_te, features):
    fig, axes = plt.subplots(1, len(features), figsize=(4 * len(features), 3.6), sharey=True)
    PartialDependenceDisplay.from_estimator(
        model, X_te, features, kind="both", subsample=400, random_state=SEED, ax=axes,
        ice_lines_kw={"color": PALETTE[0], "alpha": 0.05, "lw": 0.6},
        pd_line_kw={"color": PALETTE[1], "lw": 2.5})
    for ax, f in zip(np.atleast_1d(fig.axes), features):
        ax.set_xlabel(PRETTY.get(f, f))
    fig.suptitle("Partial dependence (orange) with ICE curves - XGBoost", fontweight="bold", y=1.03)
    fig.tight_layout()
    save_fig(fig, "fig25_partial_dependence")


def run():
    set_style()
    print("[Interpretability]")
    df = load_data()
    X_tr, X_te, y_tr, y_te = train_test(df, FULL_FEATURES)
    models = {n: joblib.load(MODEL_DIR / f) for n, f in MODELS.items()}

    shap_imp = shap_analysis(models["XGBoost"], X_te)
    perm = permutation_table(models, X_te, y_te)
    lr = models["Logistic Regression"].named_steps["clf"]
    lr_coef = pd.Series(lr.coef_[0], index=FULL_FEATURES)
    plot_importance(perm, shap_imp, lr_coef)

    imp = perm.join(shap_imp).assign(**{"LR coefficient": lr_coef})
    imp.index = pretty(imp.index)
    save_table(imp.sort_values("mean |SHAP|", ascending=False), "table16_feature_importance")
    top = [f for f in shap_imp.index if X_te[f].nunique() > 2][:4]   # PDP needs non-binary
    plot_pdp(models["XGBoost"], X_te, top)


if __name__ == "__main__":
    run()
