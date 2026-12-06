"""Inferential statistics (RQ1-RQ2).

1. Sex-stratified Spearman correlations with Fisher z-tests for sex differences.
2. Hierarchical OLS on BDI total: variance explained by sex -> screen -> sleep.
3. Logistic regression (odds ratios) overall and stratified by sex, with
   screen x sex and sleep x sex interaction tests.
4. Parallel multiple-mediator model (screen -> 4 sleep facets -> BDI) estimated
   separately for boys and girls with percentile-bootstrap CIs.
5. Sensitivity: do sleep associations survive removing BDI's somatic items
   (sleep change, energy, appetite, fatigue) that overlap with the sleep measures?
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from config import (BDI_ITEMS, BDI_TOTAL, INK, N_BOOTSTRAP, PRETTY, SCREEN_VARS, SEED,
                    SEX_COLORS, SLEEP_VARS, TARGET)
from data_loader import load_data
from utils import save_fig, save_json, save_table, set_style

MEDIATORS = SLEEP_VARS
EXPOSURE = "screen_time_index"
SOMATIC_ITEMS = ["bdi_item_15", "bdi_item_16", "bdi_item_18", "bdi_item_20"]


def zscore(s):
    return (s - s.mean()) / s.std()


# ---------------------------------------------------------------------------
# 1. Correlations
# ---------------------------------------------------------------------------
def sex_stratified_correlations(df):
    rows = []
    for var in SCREEN_VARS + SLEEP_VARS:
        r_all, p_all = stats.spearmanr(df[var], df[BDI_TOTAL])
        res = {"Variable": PRETTY[var], "rho_all": r_all, "p_all": p_all}
        for sex in ("Boy", "Girl"):
            sub = df[df.sex == sex]
            r, p = stats.spearmanr(sub[var], sub[BDI_TOTAL])
            res[f"rho_{sex.lower()}"], res[f"p_{sex.lower()}"], res[f"n_{sex.lower()}"] = r, p, len(sub)
        # Fisher z-test for difference between independent correlations
        z1, z2 = np.arctanh(res["rho_boy"]), np.arctanh(res["rho_girl"])
        se = np.sqrt(1 / (res["n_boy"] - 3) + 1 / (res["n_girl"] - 3))
        z = (z2 - z1) / se
        res["z_diff"], res["p_diff"] = z, 2 * (1 - stats.norm.cdf(abs(z)))
        rows.append(res)
    return pd.DataFrame(rows).set_index("Variable")


# ---------------------------------------------------------------------------
# 2. Hierarchical regression
# ---------------------------------------------------------------------------
def hierarchical_regression(df):
    steps = [
        ("1. Sex", "bdi_total ~ is_girl"),
        ("2. + Screen time", "bdi_total ~ is_girl + screen_time_index"),
        ("3. + Sleep (4 facets)", "bdi_total ~ is_girl + screen_time_index + sleep_quality_index"
                                  " + avg_sleep_hours + midsleep_weekend_hours + social_jetlag_hours"),
        ("4. + Sex interactions", "bdi_total ~ is_girl * (screen_time_index + sleep_quality_index"
                                  " + avg_sleep_hours + midsleep_weekend_hours + social_jetlag_hours)"),
    ]
    rows, prev = [], None
    for name, formula in steps:
        m = smf.ols(formula, data=df).fit()
        row = {"Step": name, "R2": m.rsquared, "Adj R2": m.rsquared_adj, "AIC": m.aic,
               "df_model": m.df_model}
        if prev is not None:
            f, p, _ = m.compare_f_test(prev)
            row.update({"Delta R2": m.rsquared - prev.rsquared, "F change": f, "p change": p})
        rows.append(row)
        prev = m
    # Screen time alone, for comparison with Orben & Przybylski (2019)
    alone = smf.ols("bdi_total ~ screen_time_index", data=df).fit()
    rows.append({"Step": "Screen time alone", "R2": alone.rsquared, "Adj R2": alone.rsquared_adj,
                 "AIC": alone.aic, "df_model": alone.df_model})
    sleep_alone = smf.ols("bdi_total ~ sleep_quality_index + avg_sleep_hours + "
                          "midsleep_weekend_hours + social_jetlag_hours", data=df).fit()
    rows.append({"Step": "Sleep alone (4 facets)", "R2": sleep_alone.rsquared,
                 "Adj R2": sleep_alone.rsquared_adj, "AIC": sleep_alone.aic,
                 "df_model": sleep_alone.df_model})
    return pd.DataFrame(rows).set_index("Step")


# ---------------------------------------------------------------------------
# 3. Logistic regression with odds ratios
# ---------------------------------------------------------------------------
def _odds_ratios(model):
    ci = model.conf_int()
    out = pd.DataFrame({"OR": np.exp(model.params), "CI low": np.exp(ci[0]),
                        "CI high": np.exp(ci[1]), "p": model.pvalues})
    return out.drop(index="Intercept")


def logistic_models(df):
    d = df.copy()
    for v in [EXPOSURE] + MEDIATORS:
        d[v] = zscore(d[v])   # ORs per 1 SD increase
    preds = " + ".join([EXPOSURE] + MEDIATORS)
    results, tables = {}, []
    m_overall = smf.logit(f"depressed ~ is_girl + {preds}", data=d).fit(disp=0)
    t = _odds_ratios(m_overall).assign(Model="All (adjusted for sex)")
    tables.append(t)
    results["overall_pseudo_r2"] = m_overall.prsquared
    for sex in ("Boy", "Girl"):
        m = smf.logit(f"depressed ~ {preds}", data=d[d.sex == sex]).fit(disp=0)
        tables.append(_odds_ratios(m).assign(Model=f"{sex}s"))
        results[f"{sex.lower()}_pseudo_r2"] = m.prsquared
    m_int = smf.logit(f"depressed ~ is_girl * ({preds})", data=d).fit(disp=0)
    inter = _odds_ratios(m_int)
    inter = inter[inter.index.str.contains(":")].assign(Model="Sex interaction terms")
    tables.append(inter)
    lr_stat = 2 * (m_int.llf - m_overall.llf)
    df_diff = m_int.df_model - m_overall.df_model
    results["interaction_LR_chi2"] = lr_stat
    results["interaction_LR_df"] = df_diff
    results["interaction_LR_p"] = stats.chi2.sf(lr_stat, df_diff)
    table = pd.concat(tables)
    table.index = [PRETTY.get(i, i.replace("is_girl:", "Girl x ").replace("is_girl", "Sex (girl)"))
                   for i in table.index]
    table.index = [i if not i.startswith("Girl x ") else "Girl x " + PRETTY.get(i[7:], i[7:])
                   for i in table.index]
    return table, results


def plot_forest(or_table):
    sub = or_table[or_table.Model.isin(["Boys", "Girls"])]
    variables = [PRETTY[v] for v in [EXPOSURE] + MEDIATORS]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(variables))
    for k, (model, color) in enumerate([("Boys", SEX_COLORS["Boy"]), ("Girls", SEX_COLORS["Girl"])]):
        t = sub[sub.Model == model].loc[variables]
        off = (k - 0.5) * 0.28
        ax.errorbar(t.OR, y + off, xerr=[t.OR - t["CI low"], t["CI high"] - t.OR], fmt="o",
                    color=color, capsize=3, label=model, ms=7, lw=2)
        for yi, (o, p) in enumerate(zip(t.OR, t.p)):
            star = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""
            ax.text(t["CI high"].iloc[yi] + 0.03, yi + off, f"{o:.2f}{star}", va="center",
                    fontsize=8, color=INK["secondary"])
    ax.axvline(1, color=INK["muted"], lw=1, ls="--")
    ax.set_yticks(y, variables)
    ax.invert_yaxis()
    ax.set(xlabel="Odds ratio per 1 SD (95% CI), mutually adjusted",
           title="Independent associations with depression (BDI>=14), by sex")
    ax.legend(loc="lower right")
    save_fig(fig, "fig08_forest_odds_ratios")


# ---------------------------------------------------------------------------
# 4. Parallel mediation with bootstrap
# ---------------------------------------------------------------------------
def _mediation_paths(X, M, Y):
    """Standardised a-, b-, c'- and c-paths via OLS (numpy, fast for bootstrap)."""
    n = len(X)
    ones = np.ones(n)
    a = np.array([np.linalg.lstsq(np.column_stack([ones, X]), M[:, j], rcond=None)[0][1]
                  for j in range(M.shape[1])])
    coef_b = np.linalg.lstsq(np.column_stack([ones, X, M]), Y, rcond=None)[0]
    c_prime, b = coef_b[1], coef_b[2:]
    c = np.linalg.lstsq(np.column_stack([ones, X]), Y, rcond=None)[0][1]
    return a, b, c_prime, c


def mediation_by_sex(df, n_boot=N_BOOTSTRAP):
    rng = np.random.default_rng(SEED)
    rows = []
    for sex in ("Boy", "Girl", "All"):
        sub = df if sex == "All" else df[df.sex == sex]
        X = zscore(sub[EXPOSURE]).values
        M = sub[MEDIATORS].apply(zscore).values
        Y = zscore(sub[BDI_TOTAL]).values
        a, b, cp, c = _mediation_paths(X, M, Y)
        boot = np.empty((n_boot, len(MEDIATORS) + 3))
        for i in range(n_boot):
            idx = rng.integers(0, len(X), len(X))
            ab, bb, cpb, cb = _mediation_paths(X[idx], M[idx], Y[idx])
            boot[i] = np.r_[ab * bb, (ab * bb).sum(), cpb, cb]
        point = np.r_[a * b, (a * b).sum(), cp, c]
        labels = [f"Indirect via {PRETTY[m]}" for m in MEDIATORS] + \
                 ["Total indirect", "Direct (c')", "Total (c)"]
        for j, lab in enumerate(labels):
            lo, hi = np.percentile(boot[:, j], [2.5, 97.5])
            row = {"Group": sex, "Effect": lab, "Estimate": point[j], "CI low": lo, "CI high": hi,
                   "Significant": not (lo <= 0 <= hi)}
            if j < len(MEDIATORS):
                row["a path"], row["b path"] = a[j], b[j]
            rows.append(row)
        rows.append({"Group": sex, "Effect": "Proportion mediated",
                     "Estimate": point[len(MEDIATORS)] / point[-1]})
    return pd.DataFrame(rows)


def plot_mediation(med):
    effects = [e for e in med.Effect.unique() if e.startswith("Indirect")] + \
              ["Total indirect", "Direct (c')"]
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    y = np.arange(len(effects))
    for k, sex in enumerate(["Boy", "Girl"]):
        t = med[(med.Group == sex)].set_index("Effect").loc[effects]
        off = (k - 0.5) * 0.28
        ax.errorbar(t.Estimate, y + off,
                    xerr=[t.Estimate - t["CI low"], t["CI high"] - t.Estimate],
                    fmt="o", color=SEX_COLORS[sex], capsize=3, ms=7, lw=2, label=f"{sex}s")
    ax.axvline(0, color=INK["muted"], ls="--", lw=1)
    ax.axhline(len(effects) - 2.5, color=INK["grid"], lw=1)
    ax.set_yticks(y, [e.replace("Indirect via ", "via ") for e in effects])
    ax.invert_yaxis()
    ax.set(xlabel="Standardised effect of screen time on BDI (95% bootstrap CI)",
           title="Parallel mediation: screen time -> sleep facets -> depressive symptoms")
    ax.legend(loc="lower right")
    save_fig(fig, "fig09_mediation_effects")


# ---------------------------------------------------------------------------
# 5. Sensitivity: remove somatic BDI items that overlap with sleep measures
# ---------------------------------------------------------------------------
def somatic_sensitivity(df):
    non_somatic = [i for i in BDI_ITEMS if i not in SOMATIC_ITEMS]
    d = df.assign(bdi_non_somatic=df[non_somatic].sum(axis=1))
    rows = []
    for var in SCREEN_VARS[:1] + SLEEP_VARS:
        rows.append({"Variable": PRETTY[var],
                     "rho with full BDI (21 items)": stats.spearmanr(d[var], d[BDI_TOTAL])[0],
                     "rho with non-somatic BDI (17 items)":
                         stats.spearmanr(d[var], d["bdi_non_somatic"])[0]})
    return pd.DataFrame(rows).set_index("Variable")


def run():
    set_style()
    print("[Statistics]")
    df = load_data()
    save_table(sex_stratified_correlations(df), "table2_correlations_by_sex")
    save_table(hierarchical_regression(df), "table3_hierarchical_regression")
    or_table, logit_summary = logistic_models(df)
    save_table(or_table, "table4_logistic_odds_ratios")
    save_json(logit_summary, "logistic_summary")
    plot_forest(or_table)
    med = mediation_by_sex(df)
    save_table(med, "table5_mediation", index=False)
    plot_mediation(med)
    save_table(somatic_sensitivity(df), "table6_somatic_sensitivity")


if __name__ == "__main__":
    run()
