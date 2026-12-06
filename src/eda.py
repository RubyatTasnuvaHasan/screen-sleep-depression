"""Exploratory data analysis and descriptive visualisation (RQ1)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.stats.proportion import proportion_confint

from config import (BDI_ITEMS, BDI_LABELS, BDI_TOTAL, CLUSTER_VARS, DEP_COLORS, INK,
                    PRETTY, SCREEN_VARS, SEX_COLORS, SLEEP_VARS, TARGET)
from data_loader import load_data, validate
from utils import (DIV_CMAP, SEQ_CMAP, cohens_d, save_fig, save_json, save_table,
                   set_style)

CONTINUOUS = SCREEN_VARS + SLEEP_VARS + [BDI_TOTAL]


def descriptive_table(df: pd.DataFrame) -> pd.DataFrame:
    """Table 1: mean (SD) by sex and by depression status with tests and effect sizes."""
    rows = []
    for var in CONTINUOUS:
        boys, girls = df.loc[df.sex == "Boy", var], df.loc[df.sex == "Girl", var]
        nd, d = df.loc[df[TARGET] == 0, var], df.loc[df[TARGET] == 1, var]
        rows.append({
            "Variable": PRETTY.get(var, var),
            "All": f"{df[var].mean():.2f} ({df[var].std():.2f})",
            "Boys": f"{boys.mean():.2f} ({boys.std():.2f})",
            "Girls": f"{girls.mean():.2f} ({girls.std():.2f})",
            "p (sex)": stats.ttest_ind(boys, girls, equal_var=False).pvalue,
            "d (girls-boys)": cohens_d(girls, boys),
            "Not depressed": f"{nd.mean():.2f} ({nd.std():.2f})",
            "Depressed": f"{d.mean():.2f} ({d.std():.2f})",
            "p (depression)": stats.ttest_ind(d, nd, equal_var=False).pvalue,
            "d (dep-not)": cohens_d(d, nd),
        })
    ct = pd.crosstab(df.sex, df[TARGET])
    chi2, p, *_ = stats.chi2_contingency(ct)
    rows.append({
        "Variable": "Depressed, n (%)",
        "All": f"{df[TARGET].sum()} ({df[TARGET].mean():.1%})",
        "Boys": f"{ct.loc['Boy', 1]} ({ct.loc['Boy', 1] / ct.loc['Boy'].sum():.1%})",
        "Girls": f"{ct.loc['Girl', 1]} ({ct.loc['Girl', 1] / ct.loc['Girl'].sum():.1%})",
        "p (sex)": p,
    })
    return pd.DataFrame(rows).set_index("Variable")


def plot_outcome(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    bins = np.arange(0, 53, 2)
    for sex, color in SEX_COLORS.items():
        ax.hist(df.loc[df.sex == sex, BDI_TOTAL], bins=bins, alpha=0.55, color=color,
                label=sex, edgecolor=INK["surface"], linewidth=1)
    ax.axvline(14, color=INK["primary"], ls="--", lw=1.2)
    ax.text(14.6, ax.get_ylim()[1] * 0.9, "Cut-off BDI = 14", color=INK["secondary"], fontsize=9)
    ax.set(xlabel="BDI total score", ylabel="Number of adolescents",
           title="A. Depressive symptoms are right-skewed")
    ax.legend()

    ax = axes[1]
    sev = (pd.crosstab(df.sex, df.bdi_severity, normalize="index") * 100)
    sev = sev[["Mild", "Moderate", "Severe"]]
    x = np.arange(len(sev.columns))
    w = 0.38
    for i, (sex, color) in enumerate(SEX_COLORS.items()):
        bars = ax.bar(x + (i - 0.5) * w, sev.loc[sex], w - 0.03, color=color, label=sex)
        ax.bar_label(bars, fmt="%.1f%%", fontsize=8, color=INK["secondary"], padding=2)
    ax.set_xticks(x, sev.columns)
    ax.set(ylabel="% of sex group", title="B. Severity bands (BDI >= 14) by sex")
    ax.legend()
    save_fig(fig, "fig01_outcome_distribution")


def plot_feature_distributions(df):
    vars_ = SCREEN_VARS[:1] + SLEEP_VARS + SCREEN_VARS[1:]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, var in zip(axes.flat, vars_):
        sns.violinplot(data=df, x="sex", y=var, hue=TARGET, split=True, inner="quart",
                       palette=DEP_COLORS, ax=ax, linewidth=0.8, cut=0,
                       order=["Boy", "Girl"])
        ax.set(xlabel="", ylabel="", title=PRETTY[var])
        ax.get_legend().remove()
    handles = [plt.Rectangle((0, 0), 1, 1, color=DEP_COLORS[k]) for k in (0, 1)]
    fig.legend(handles, ["Not depressed", "Depressed (BDI>=14)"], loc="upper center",
               ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Screen and sleep characteristics by sex and depression status",
                 y=1.06, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "fig02_feature_distributions")


def plot_correlations(df):
    cols = SCREEN_VARS + SLEEP_VARS + [BDI_TOTAL]
    corr = df[cols].corr(method="spearman")
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    sns.heatmap(corr, mask=mask, cmap=DIV_CMAP, vmin=-1, vmax=1, center=0, annot=True,
                fmt=".2f", annot_kws={"size": 8}, linewidths=2, linecolor=INK["surface"],
                cbar_kws={"label": "Spearman rho", "shrink": 0.8}, ax=ax,
                xticklabels=[PRETTY[c] for c in cols], yticklabels=[PRETTY[c] for c in cols])
    ax.set_title("Spearman correlations among exposures, mediators and outcome")
    ax.grid(False)
    save_fig(fig, "fig03_correlation_heatmap")
    return corr


def _prevalence(df, by):
    g = df.groupby(by, observed=True)[TARGET].agg(["sum", "count"])
    lo, hi = proportion_confint(g["sum"], g["count"], method="wilson")
    g["prev"], g["lo"], g["hi"] = g["sum"] / g["count"], lo, hi
    return g


def plot_dose_response(df):
    df = df.copy()
    df["sleep_q_quintile"] = pd.qcut(df.sleep_quality_index.rank(method="first"), 5,
                                     labels=["Q1\nbest", "Q2", "Q3", "Q4", "Q5\nworst"])
    df["sleep_dur_band"] = pd.cut(df.avg_sleep_hours, [0, 6, 7, 8, 9, 24],
                                  labels=["<6", "6-7", "7-8", "8-9", ">=9"])
    panels = [("screen_level", "Screen-time index (rounded, 1-6)", "A. Screen time"),
              ("sleep_q_quintile", "Poor sleep-quality quintile", "B. Sleep quality"),
              ("sleep_dur_band", "Sleep duration (h)", "C. Sleep duration")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, (var, xlabel, title) in zip(axes, panels):
        for sex, color in SEX_COLORS.items():
            g = _prevalence(df[df.sex == sex], var)
            x = np.arange(len(g))
            ax.errorbar(x, g.prev * 100, yerr=[(g.prev - g.lo) * 100, (g.hi - g.prev) * 100],
                        color=color, marker="o", capsize=3, label=sex, lw=2, ms=6)
            ax.set_xticks(x, g.index.astype(str))
        ax.set(xlabel=xlabel, title=title)
    axes[0].set_ylabel("Depression prevalence, % (95% Wilson CI)")
    axes[0].legend()
    fig.suptitle("Dose-response: prevalence of depression across exposure levels",
                 fontweight="bold", y=1.03)
    fig.tight_layout()
    save_fig(fig, "fig04_dose_response")


def plot_screen_sleep_heatmap(df):
    df = df.copy()
    df["sleep_q_tertile"] = pd.qcut(df.sleep_quality_index.rank(method="first"), 3,
                                    labels=["Good", "Medium", "Poor"])
    df["screen_tertile"] = pd.qcut(df.screen_time_index.rank(method="first"), 3,
                                   labels=["Low", "Medium", "High"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, sex in zip(axes, ["Boy", "Girl"]):
        sub = df[df.sex == sex]
        prev = sub.pivot_table(index="sleep_q_tertile", columns="screen_tertile",
                               values=TARGET, aggfunc="mean", observed=True) * 100
        n = sub.pivot_table(index="sleep_q_tertile", columns="screen_tertile",
                            values=TARGET, aggfunc="count", observed=True)
        annot = prev.round(1).astype(str) + "%\n(n=" + n.astype(str) + ")"
        sns.heatmap(prev, annot=annot, fmt="", cmap=SEQ_CMAP, vmin=0, vmax=50, ax=ax,
                    linewidths=2, linecolor=INK["surface"], annot_kws={"size": 9},
                    cbar_kws={"label": "% depressed"})
        ax.set(xlabel="Screen-time tertile", ylabel="Sleep-quality tertile",
               title=f"{'Boys' if sex == 'Boy' else 'Girls'}")
        ax.grid(False)
    fig.suptitle("Joint exposure: depression prevalence by screen time x sleep quality",
                 fontweight="bold", y=1.03)
    fig.tight_layout()
    save_fig(fig, "fig05_screen_sleep_joint_heatmap")


def plot_bdi_items(df):
    means = df.groupby(["sex", TARGET])[BDI_ITEMS].mean().T
    means.index = [BDI_LABELS[i] for i in means.index]
    order = df[BDI_ITEMS].mean().sort_values().index.map(BDI_LABELS)
    means = means.loc[order]
    fig, ax = plt.subplots(figsize=(8, 7))
    y = np.arange(len(means))
    styles = {("Boy", 0): ("o", SEX_COLORS["Boy"], "none"),
              ("Girl", 0): ("o", SEX_COLORS["Girl"], "none"),
              ("Boy", 1): ("o", SEX_COLORS["Boy"], SEX_COLORS["Boy"]),
              ("Girl", 1): ("o", SEX_COLORS["Girl"], SEX_COLORS["Girl"])}
    for key, (m, c, fc) in styles.items():
        lab = f"{key[0]}s - {'depressed' if key[1] else 'not depressed'}"
        ax.plot(means[key], y, m, color=c, mfc=fc, mew=1.5, ms=7, label=lab, ls="none")
    ax.set_yticks(y, means.index)
    ax.set(xlabel="Mean item score (0-3)", title="BDI symptom profile by sex and depression status")
    ax.legend(loc="lower right")
    save_fig(fig, "fig06_bdi_item_profile")


def plot_scatter_matrix(df):
    sample = df.sample(1500, random_state=0)
    g = sns.pairplot(sample, vars=CLUSTER_VARS, hue="sex", palette=SEX_COLORS,
                     plot_kws={"s": 8, "alpha": 0.35, "linewidth": 0},
                     diag_kws={"fill": True, "alpha": 0.3}, corner=True, height=1.9)
    for ax in g.axes.flat:
        if ax is not None:
            ax.set_xlabel(PRETTY.get(ax.get_xlabel(), ax.get_xlabel()), fontsize=8)
            ax.set_ylabel(PRETTY.get(ax.get_ylabel(), ax.get_ylabel()), fontsize=8)
    g.figure.suptitle("Pairwise structure of screen and sleep variables (random n=1,500)",
                      y=1.01, fontweight="bold")
    save_fig(g.figure, "fig07_pairplot")


def run():
    set_style()
    print("[EDA]")
    df = load_data()
    save_json(validate(df), "data_checks")
    save_table(descriptive_table(df), "table1_descriptives")
    plot_outcome(df)
    plot_feature_distributions(df)
    save_table(plot_correlations(df), "spearman_correlations")
    plot_dose_response(df)
    plot_screen_sleep_heatmap(df)
    plot_bdi_items(df)
    plot_scatter_matrix(df)


if __name__ == "__main__":
    run()
