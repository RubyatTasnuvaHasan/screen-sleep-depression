"""Rashomon-set analysis: is screen time necessary for predicting adolescent depression?

Many different models predict depression (almost) equally well - the Rashomon set.
Instead of reading variable importance off one model, we compute it for every
near-optimal model and summarise the resulting distribution, following the
Rashomon Importance Distribution (RID; Donnelly et al., NeurIPS 2023):

1. Draw B bootstrap samples. In each, fit a balanced pool of 36 model
   configurations (6 each of logistic regression, decision tree, random forest,
   XGBoost, multilayer perceptron and k-nearest neighbours).
2. The Rashomon set of a bootstrap = configurations whose out-of-bag (OOB)
   ROC-AUC is within epsilon of the best configuration's.
3. For every configuration, three importance measures of the feature groups
   (screen, sleep, sex) are computed on the OOB data:
     * direct (LOCO):  AUC(full) - AUC(same configuration refit without the group)
     * total screen:   AUC(screen [+ sex]) - AUC(sex only), i.e. screen's value when
                       sleep is unavailable (refit without sleep)
     * model reliance: AUC drop when the group is permuted jointly (Fisher et al. 2019)
4. RID: within each bootstrap every Rashomon model gets equal weight, and
   bootstraps are weighted equally; weighted quantiles and P(importance <= delta)
   summarise the distribution.

Populations: pooled sample, girls only, boys only (sex then not a feature).
Outcomes: BDI >= 14 (main), non-somatic BDI (17 items) at matched prevalence,
moderate depression (BDI >= 20).

Run:   python src/rashomon.py                 (compute + analyse, ~25 min on 10 cores)
       python src/rashomon.py --analyse-only  (figures/tables from saved raw results)
"""
import argparse
import itertools
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from config import BDI_ITEMS, BDI_TOTAL, INK, PALETTE, RESULTS, SEED, SLEEP_ITEMS, SCREEN_ITEMS
from data_loader import load_data
from utils import save_fig, save_json, save_table, set_style

OUT = RESULTS / "rashomon"
OUT.mkdir(parents=True, exist_ok=True)

SCREEN = list(SCREEN_ITEMS)
SLEEP = list(SLEEP_ITEMS) + ["avg_sleep_hours", "midsleep_weekend_hours", "social_jetlag_hours"]
SEX = ["is_girl"]
SOMATIC_ITEMS = ["bdi_item_15", "bdi_item_16", "bdi_item_18", "bdi_item_20"]

EPSILON = 0.01          # Rashomon tolerance in ROC-AUC (main analysis)
DELTA = 0.005           # pre-specified "negligible importance" threshold in ROC-AUC
N_PERM = 3              # permutation repeats for model reliance
FAMILIES = ["LR", "DT", "RF", "XGB", "MLP", "KNN"]
FAMILY_NAMES = {"LR": "Logistic regression", "DT": "Decision tree", "RF": "Random forest",
                "XGB": "XGBoost", "MLP": "Neural network (MLP)", "KNN": "k-nearest neighbours"}

# ---------------------------------------------------------------------------
# Model pool: 6 configurations per family
# ---------------------------------------------------------------------------
MODEL_POOL = (
    [("LR", {"C": c, "penalty": p}) for c, p in itertools.product([0.01, 0.1, 1.0], ["l1", "l2"])]
    + [("DT", {"max_depth": d, "min_samples_leaf": m}) for d, m in itertools.product([3, 5, 7], [25, 100])]
    + [("RF", {"max_depth": d, "max_features": f}) for d, f in itertools.product([4, 6, 10], [0.3, 0.6])]
    + [("XGB", {"max_depth": d, "learning_rate": lr}) for d, lr in itertools.product([2, 3, 4], [0.01, 0.03])]
    + [("MLP", {"hidden": h, "alpha": a}) for h, a in itertools.product([(16,), (32, 16)], [1.0, 3.0, 10.0])]
    + [("KNN", {"n_neighbors": k, "weights": w}) for k, w in itertools.product([51, 151, 301], ["uniform", "distance"])]
)


def build_model(family, params, pos_weight):
    """Create an unfitted model. Imports live here so joblib workers stay light."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier
    if family == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(
            C=params["C"], penalty=params["penalty"], solver="liblinear", class_weight="balanced"))
    if family == "DT":
        return DecisionTreeClassifier(class_weight="balanced", random_state=SEED, **params)
    if family == "RF":
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=20, class_weight="balanced_subsample",
                                      n_jobs=1, random_state=SEED, **params)
    if family == "XGB":
        from utils import load_xgboost
        XGB = load_xgboost()
        return XGB(n_estimators=300, subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                   scale_pos_weight=pos_weight, eval_metric="logloss", n_jobs=1, random_state=SEED,
                   tree_method="hist", **params)
    if family == "MLP":
        # Strong L2 penalty and a fixed iteration budget. sklearn's early stopping monitors
        # accuracy, which barely moves with an 84% majority class and stops training erratically.
        return make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=params["hidden"], alpha=params["alpha"], max_iter=200, random_state=SEED))
    if family == "KNN":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(**params))
    raise ValueError(family)


def feature_sets(stratified):
    """Feature sets refit for every configuration. Sex is dropped inside a single sex."""
    base = [] if stratified else SEX
    sets = {"full": SCREEN + SLEEP + base,
            "no_screen": SLEEP + base,
            "no_sleep": SCREEN + base}
    if not stratified:
        sets["no_sex"] = SCREEN + SLEEP
    return sets


def auc(y, p):
    return roc_auc_score(y, p)


# ---------------------------------------------------------------------------
# One bootstrap replicate (runs in a worker process)
# ---------------------------------------------------------------------------
def run_bootstrap(b, X, y, stratified):
    import warnings
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(SEED + b)
    n = len(y)
    idx = rng.integers(0, n, n)
    oob = np.setdiff1d(np.arange(n), idx)
    sets = feature_sets(stratified)
    cols = {name: [X.columns.get_loc(c) for c in feats] for name, feats in sets.items()}
    Xv = X.values
    y_tr, y_oob = y[idx], y[oob]
    pos_weight = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    groups = {"screen": SCREEN, "sleep": SLEEP} | ({} if stratified else {"sex": SEX})
    full_feats = sets["full"]
    sex_only_auc = 0.5 if stratified else auc(y_oob, X["is_girl"].values[oob])
    rows = []
    for cfg_id, (family, params) in enumerate(MODEL_POOL):
        row = {"bootstrap": b, "config": cfg_id, "family": family, "params": str(params),
               "auc_sex_only": sex_only_auc}
        for name, c in cols.items():
            m = build_model(family, params, pos_weight).fit(Xv[idx][:, c], y_tr)
            p = m.predict_proba(Xv[oob][:, c])[:, 1]
            row[f"auc_{name}"] = auc(y_oob, p)
            if name == "full":
                full_model, X_oob_full, p_full = m, Xv[oob][:, c].copy(), p
        # model reliance: permute each group (and each single feature) on the OOB data
        for g, feats in list(groups.items()) + [(f, [f]) for f in full_feats]:
            j = [full_feats.index(f) for f in feats]
            drops = []
            for _ in range(N_PERM):
                Xp = X_oob_full.copy()
                Xp[:, j] = Xp[rng.permutation(len(oob))][:, j]
                drops.append(row["auc_full"] - auc(y_oob, full_model.predict_proba(Xp)[:, 1]))
            key = f"mr_{g}" if g in groups else f"mr_item_{g}"
            row[key] = float(np.mean(drops))
        rows.append(row)
    df = pd.DataFrame(rows)
    df["loco_screen"] = df.auc_full - df.auc_no_screen
    df["loco_sleep"] = df.auc_full - df.auc_no_sleep
    if not stratified:
        df["loco_sex"] = df.auc_full - df.auc_no_sex
    # total screen = value of screen when sleep is unavailable
    df["total_screen"] = df.auc_no_sleep - df.auc_sex_only
    return df


def outcome(df, kind):
    if kind == "bdi14":
        return (df[BDI_TOTAL] >= 14).astype(int).values
    if kind == "bdi20":
        return (df[BDI_TOTAL] >= 20).astype(int).values
    if kind == "nonsomatic":
        score = df[[c for c in BDI_ITEMS if c not in SOMATIC_ITEMS]].sum(axis=1)
        target = (df[BDI_TOTAL] >= 14).mean()
        cut = min(range(1, 52), key=lambda c: abs((score >= c).mean() - target))
        return (score >= cut).astype(int).values
    raise ValueError(kind)


ANALYSES = {
    # name: (population, outcome, bootstraps)
    "all_bdi14": ("all", "bdi14", 50),
    "girls_bdi14": ("girls", "bdi14", 50),
    "boys_bdi14": ("boys", "bdi14", 50),
    "all_nonsomatic": ("all", "nonsomatic", 30),
    "all_bdi20": ("all", "bdi20", 30),
}


def compute(name, n_jobs):
    population, outcome_kind, B = ANALYSES[name]
    df = load_data()
    if population == "girls":
        df = df[df.sex == "Girl"]
    elif population == "boys":
        df = df[df.sex == "Boy"]
    df = df.reset_index(drop=True)
    y = outcome(df, outcome_kind)
    X = df[SCREEN + SLEEP + SEX]
    t0 = time.time()
    parts = Parallel(n_jobs=n_jobs)(delayed(run_bootstrap)(b, X, y, population != "all") for b in range(B))
    raw = pd.concat(parts, ignore_index=True)
    raw.attrs = {}
    raw.to_csv(OUT / f"raw_{name}.csv", index=False)
    print(f"  {name:16s} n={len(y)} prevalence={y.mean():.3f} B={B}  ({time.time() - t0:.0f}s)")
    return raw


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------
def rashomon_set(raw, eps=EPSILON):
    best = raw.groupby("bootstrap").auc_full.transform("max")
    return raw[raw.auc_full >= best - eps].copy()


def rid_weights(rs, balance_families=False):
    """Equal weight per bootstrap; within a bootstrap equal weight per model (or per family)."""
    B = rs.bootstrap.nunique()
    if balance_families:
        n_fam = rs.groupby("bootstrap").family.transform("nunique")
        n_in_fam = rs.groupby(["bootstrap", "family"]).config.transform("count")
        return 1.0 / (B * n_fam * n_in_fam)
    return 1.0 / (B * rs.groupby("bootstrap").config.transform("count"))


def wquantile(values, weights, qs):
    order = np.argsort(values)
    v, w = np.asarray(values)[order], np.asarray(weights)[order]
    cdf = np.cumsum(w) / w.sum()
    return [float(np.interp(q, cdf, v)) for q in qs]


def summarise(rs, measure, delta=DELTA, balance_families=False):
    w = rid_weights(rs, balance_families)
    v = rs[measure].values
    q05, q25, q50, q75, q95 = wquantile(v, w, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {"median": q50, "q05": q05, "q25": q25, "q75": q75, "q95": q95,
            "P(<=delta)": float(w[v <= delta].sum() / w.sum()),
            "P(<=0)": float(w[v <= 0].sum() / w.sum())}


def existence_test(raw, group, eps=EPSILON):
    """Share of bootstraps where the best model WITHOUT the group is still in the Rashomon set."""
    g = raw.groupby("bootstrap")
    return float((g[f"auc_no_{group}"].max() >= g.auc_full.max() - eps).mean())


MEASURES = {"loco": "Direct (LOCO refit)", "mr": "Model reliance (permutation)"}
GROUP_LABEL = {"screen": "Screen time", "sleep": "Sleep", "sex": "Sex"}


def summary_table(raws):
    rows = []
    for name, raw in raws.items():
        rs = rashomon_set(raw)
        groups = ["screen", "sleep"] + (["sex"] if "loco_sex" in raw else [])
        for g in groups:
            for m, label in MEASURES.items():
                s = summarise(rs, f"{m}_{g}")
                rows.append({"analysis": name, "group": GROUP_LABEL[g], "measure": label, **s,
                             "existence: best model without group in Rashomon set": existence_test(raw, g)
                             if m == "loco" else np.nan})
        s = summarise(rs, "total_screen")
        rows.append({"analysis": name, "group": "Screen time", "measure": "Total (sleep unavailable)", **s})
    return pd.DataFrame(rows)


def composition_table(raws):
    rows = []
    for name, raw in raws.items():
        rs = rashomon_set(raw)
        per_b = rs.groupby("bootstrap").size()
        row = {"analysis": name, "bootstraps": raw.bootstrap.nunique(),
               "best AUC (median over bootstraps)": float(raw.groupby("bootstrap").auc_full.max().median()),
               "Rashomon set size median": float(per_b.median()),
               "Rashomon set size min": int(per_b.min()), "Rashomon set size max": int(per_b.max())}
        share = rs.family.value_counts(normalize=True)
        for f in FAMILIES:
            row[f"share {f}"] = float(share.get(f, 0.0))
        rows.append(row)
    return pd.DataFrame(rows)


def robustness_table(raws):
    rows = []
    for name in ["all_bdi14", "all_nonsomatic", "all_bdi20", "girls_bdi14", "boys_bdi14"]:
        raw = raws[name]
        for eps in [0.005, 0.01, 0.02]:
            rs = rashomon_set(raw, eps)
            for delta in [0.0025, 0.005, 0.01]:
                for bal in [False, True]:
                    s_scr = summarise(rs, "loco_screen", delta, bal)
                    s_slp = summarise(rs, "loco_sleep", delta, bal)
                    rows.append({"analysis": name, "epsilon": eps, "delta": delta,
                                 "weighting": "family-balanced" if bal else "per model",
                                 "screen median": s_scr["median"], "P(screen <= delta)": s_scr["P(<=delta)"],
                                 "sleep median": s_slp["median"], "P(sleep <= delta)": s_slp["P(<=delta)"],
                                 "existence screen": existence_test(raw, "screen", eps),
                                 "existence sleep": existence_test(raw, "sleep", eps)})
    return pd.DataFrame(rows)


def single_model_table(raw):
    """What would a single-model analysis conclude? Best model per bootstrap and a fixed XGBoost."""
    best = raw.loc[raw.groupby("bootstrap").auc_full.idxmax()]
    fixed_cfg = [i for i, (f, p) in enumerate(MODEL_POOL) if f == "XGB" and p == {"max_depth": 2, "learning_rate": 0.03}][0]
    fixed = raw[raw.config == fixed_cfg]
    rows = []
    for label, d in [("Best single model per bootstrap", best), ("Fixed XGBoost (depth 2, lr 0.03)", fixed)]:
        for m in ["mr_screen", "loco_screen"]:
            v = d[m].values
            rows.append({"approach": label, "measure": m, "median": float(np.median(v)),
                         "q05": float(np.quantile(v, .05)), "q95": float(np.quantile(v, .95)),
                         "share > delta": float((v > DELTA).mean())})
        rows.append({"approach": label, "measure": "best-model family", **{"median": np.nan},
                     "family counts": d.family.value_counts().to_dict()})
    return pd.DataFrame(rows), best


def decomposition_table(raws):
    """Direct vs total screen importance by sex: an ML analogue of mediation."""
    rows = []
    for name in ["girls_bdi14", "boys_bdi14", "all_bdi14"]:
        rs = rashomon_set(raws[name])
        w = rid_weights(rs)
        direct = float(np.average(rs.loco_screen, weights=w))
        total = float(np.average(rs.total_screen, weights=w))
        # bootstrap-level ratios -> interval
        per_b = rs.groupby("bootstrap")[["loco_screen", "total_screen"]].mean()
        absorbed_b = 1 - per_b.loco_screen / per_b.total_screen
        d_q = wquantile(rs.loco_screen.values, w, [0.05, 0.95])
        t_q = wquantile(rs.total_screen.values, w, [0.05, 0.95])
        rows.append({"analysis": name, "direct (mean)": direct, "direct q05": d_q[0], "direct q95": d_q[1],
                     "total (mean)": total, "total q05": t_q[0], "total q95": t_q[1],
                     "share absorbed by sleep": 1 - direct / total,
                     "absorbed q05": float(absorbed_b.quantile(.05)),
                     "absorbed q95": float(absorbed_b.quantile(.95))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
FAM_COLORS = {f: PALETTE[i] for i, f in enumerate(FAMILIES)}


def fig_cloud(raw):
    best = raw.groupby("bootstrap").auc_full.transform("max")
    gap = best - raw.auc_full
    inside = gap <= EPSILON
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, (m, lab) in zip(axes, [("loco_screen", "Screen time"), ("loco_sleep", "Sleep")]):
        for f in FAMILIES:
            sel = raw.family == f
            ax.scatter(raw.loc[sel & ~inside, m], gap[sel & ~inside], s=7, color=FAM_COLORS[f], alpha=0.12,
                       linewidths=0)
            ax.scatter(raw.loc[sel & inside, m], gap[sel & inside], s=12, color=FAM_COLORS[f], alpha=0.75,
                       linewidths=0, label=FAMILY_NAMES[f])
        ax.axhline(EPSILON, color=INK["primary"], ls="--", lw=1)
        ax.axvline(0, color=INK["muted"], lw=1)
        ax.axvspan(-1, DELTA, color=INK["grid"], alpha=0.5, lw=0)
        ax.set(xlabel=f"Direct importance of {lab.lower()} (AUC lost when refit without it)",
               title=f"{'AB'[m == 'loco_sleep']}. {lab}")
        lo, hi = raw[m].quantile([0.005, 0.995])
        ax.set_xlim(min(lo, -0.01), hi + 0.01)
    axes[0].set_ylabel("AUC gap to best model in bootstrap")
    axes[0].set_ylim(0.06, -0.003)
    axes[0].text(axes[0].get_xlim()[0] + 0.001, EPSILON + 0.003, "ε = 0.01: Rashomon set above the line",
                 va="top", ha="left", fontsize=8, color=INK["secondary"])
    axes[1].legend(loc="lower right", fontsize=8, markerscale=1.8)
    fig.suptitle("The Rashomon cloud: every fitted model, bootstrap by bootstrap (shaded band = negligible)",
                 fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "r02_rashomon_cloud")


def fig_rid(raws):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), sharex=True)
    for ax, name, title in zip(axes, ["all_bdi14", "girls_bdi14", "boys_bdi14"], ["A. All", "B. Girls", "C. Boys"]):
        rs = rashomon_set(raws[name])
        w = rid_weights(rs)
        groups = ["screen", "sleep"] + (["sex"] if name.startswith("all") else [])
        for k, g in enumerate(groups):
            v = rs[f"loco_{g}"].values
            order = np.argsort(v)
            cdf = np.cumsum(w.values[order]) / w.sum()
            ax.step(v[order], cdf, where="post", color=PALETTE[[0, 2, 1][k]], lw=2, label=GROUP_LABEL[g])
        ax.axvline(DELTA, color=INK["muted"], ls="--", lw=1)
        ax.axvline(0, color=INK["axis"], lw=1)
        ax.set(title=title, xlabel="Direct importance (ΔAUC, LOCO refit)")
    axes[0].set_ylabel("Rashomon importance CDF")
    axes[0].legend(loc="lower right")
    axes[0].text(DELTA, 0.03, " δ", color=INK["secondary"])
    fig.suptitle("Rashomon Importance Distributions: screen time is negligible in most good models; sleep never is",
                 fontweight="bold", y=1.03)
    fig.tight_layout()
    save_fig(fig, "r03_rid_cdfs")


def fig_decomposition(dec, raws):
    d = dec.set_index("analysis").loc[["girls_bdi14", "boys_bdi14"]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axes[0]
    x = np.arange(2)
    for k, (col, lab, c) in enumerate([("total", "Total (sleep not in the model)", PALETTE[0]),
                                       ("direct", "Direct (sleep in the model)", PALETTE[1])]):
        m = d[f"{col} (mean)"]
        ax.bar(x + (k - 0.5) * 0.36, m, 0.34, color=c, label=lab,
               yerr=[m - d[f"{col} q05"], d[f"{col} q95"] - m], capsize=3,
               error_kw={"ecolor": INK["secondary"], "lw": 1})
    for xi, a, top in zip(x, d["share absorbed by sleep"], d["total q95"]):
        ax.text(xi, top + 0.005, f"{a:.0%} absorbed by sleep", ha="center", fontsize=8.5,
                color=INK["secondary"])
    ax.set_xticks(x, ["Girls", "Boys"])
    ax.set_ylim(bottom=min(0, d["direct q05"].min() * 1.3), top=d["total q95"].max() * 1.25)
    ax.axhline(0, color=INK["muted"], lw=1)
    ax.set(ylabel="Screen-time importance (ΔAUC)", title="A. Total vs direct importance (mean, 90% RID interval)")
    ax.legend(loc="upper left", fontsize=8, bbox_to_anchor=(0, 1))
    ax = axes[1]
    for k, (name, lab, c) in enumerate([("girls_bdi14", "Girls", PALETTE[1]), ("boys_bdi14", "Boys", PALETTE[0])]):
        rs = rashomon_set(raws[name])
        w = rid_weights(rs)
        v = rs.loco_screen.values
        order = np.argsort(v)
        ax.step(v[order], np.cumsum(w.values[order]) / w.sum(), where="post", color=c, lw=2, label=lab)
    ax.axvspan(-1, DELTA, color=INK["grid"], alpha=0.5, lw=0, zorder=0)
    ax.axvline(0, color=INK["muted"], lw=1)
    ax.set_xlim(-0.015, 0.04)
    ax.set(xlabel="Direct screen-time importance (ΔAUC, LOCO refit)", ylabel="Rashomon importance CDF",
           title="B. Direct screen-time importance by sex (shaded = negligible)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    save_fig(fig, "r04_direct_total_by_sex")


def fig_single_vs_rashomon(raw, best):
    rs = rashomon_set(raw)
    fig, ax = plt.subplots(figsize=(8.5, 4))
    data = [best.mr_screen.values, rs.mr_screen.values, best.loco_screen.values, rs.loco_screen.values]
    labels = ["Single best model\n(permutation)", "Rashomon set\n(permutation)",
              "Single best model\n(LOCO refit)", "Rashomon set\n(LOCO refit)"]
    parts = ax.violinplot(data, showmedians=True, showextrema=False, widths=0.8)
    for k, body in enumerate(parts["bodies"]):
        body.set_facecolor([PALETTE[1], PALETTE[0], PALETTE[1], PALETTE[0]][k])
        body.set_alpha(0.55)
    parts["cmedians"].set_color(INK["primary"])
    ax.axhspan(-1, DELTA, color=INK["grid"], alpha=0.5, lw=0, zorder=0)
    ax.axhline(0, color=INK["muted"], lw=1)
    ax.set_ylim(min(np.quantile(np.concatenate(data), 0.005), -0.01), np.quantile(np.concatenate(data), 0.995) + 0.005)
    ax.set_xticks(range(1, 5), labels, fontsize=8.5)
    ax.set(ylabel="Screen-time importance (ΔAUC)",
           title="One model vs. all good models (shaded = negligible, δ = 0.005)")
    save_fig(fig, "r05_single_vs_rashomon")


def fig_items(raw):
    rs = rashomon_set(raw)
    w = rid_weights(rs)
    feats = SCREEN + SLEEP + SEX
    labels = {"screen_normal_day_1to6": "Screen: normal day", "screen_weekday_1to6": "Screen: weekday",
              "screen_weekend_1to6": "Screen: weekend", "sqi_fall_asleep_1to6": "Difficulty falling asleep",
              "sqi_repeated_awake_1to6": "Repeated awakenings", "sqi_disturbed_1to6": "Disturbed sleep",
              "sqi_early_awake_1to6": "Early awakening", "avg_sleep_hours": "Sleep duration",
              "midsleep_weekend_hours": "Weekend mid-sleep (chronotype)",
              "social_jetlag_hours": "Social jetlag", "is_girl": "Sex (girl)"}
    stats = []
    for f in feats:
        q = wquantile(rs[f"mr_item_{f}"].values, w, [0.05, 0.25, 0.5, 0.75, 0.95])
        stats.append((f, *q))
    st = pd.DataFrame(stats, columns=["f", "q05", "q25", "q50", "q75", "q95"]).sort_values("q50")
    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(st))
    col = [PALETTE[0] if f in SCREEN else PALETTE[1] if f in SEX else PALETTE[2] for f in st.f]
    ax.hlines(y, st.q05, st.q95, color=col, lw=1.5, alpha=0.6)
    ax.hlines(y, st.q25, st.q75, color=col, lw=5)
    ax.scatter(st.q50, y, color=INK["surface"], edgecolor=col, s=40, zorder=3, lw=1.5)
    ax.axvline(0, color=INK["muted"], lw=1)
    ax.set_yticks(y, [labels[f] for f in st.f])
    ax.set(xlabel="Model reliance (ΔAUC when the feature is permuted)",
           title="Feature-level Rashomon importance (median, IQR, 90% interval)")
    save_fig(fig, "r06_item_rid")
    return st.assign(feature=[labels[f] for f in st.f])


def fig_robustness(rob):
    t = rob[(rob.weighting == "per model") & (rob.delta == DELTA)]
    names = {"all_bdi14": "All, BDI ≥ 14", "all_nonsomatic": "All, non-somatic BDI",
             "all_bdi20": "All, BDI ≥ 20", "girls_bdi14": "Girls, BDI ≥ 14", "boys_bdi14": "Boys, BDI ≥ 14"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, col, title in [(axes[0], "P(screen <= delta)", "A. P(screen-time importance ≤ δ)"),
                           (axes[1], "existence screen", "B. Best model without screen time is in the Rashomon set")]:
        piv = t.pivot(index="analysis", columns="epsilon", values=col).loc[list(names)]
        x = np.arange(len(piv))
        for k, eps in enumerate(piv.columns):
            ax.bar(x + (k - 1) * 0.26, piv[eps] * 100, 0.24, color=PALETTE[k], label=f"ε = {eps}")
        ax.set_xticks(x, [names[i] for i in piv.index], rotation=20, ha="right", fontsize=8.5)
        ax.set(ylabel="% (bootstrap-weighted)", title=title, ylim=(0, 105))
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "r07_robustness")


def fig_schematic():
    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.axis("off")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.2)
    steps = [("1. Bootstrap", "B resamples of\n4,810 adolescents"),
             ("2. Model pool", "36 configurations\n6 families × 6"),
             ("3. Rashomon set", "OOB AUC within ε\nof the best model"),
             ("4. Importance", "LOCO refit, total,\npermutation (groups)"),
             ("5. RID", "Weighted distribution\nP(importance ≤ δ)")]
    for k, (t, b) in enumerate(steps):
        x = 0.2 + k * 2.4
        ax.add_patch(plt.Rectangle((x, 0.6), 2.0, 2.0, fill=False, ec=PALETTE[k], lw=1.8))
        ax.add_patch(plt.Rectangle((x, 2.15), 2.0, 0.45, color=PALETTE[k], alpha=0.18, lw=0))
        ax.text(x + 1.0, 2.37, t, ha="center", va="center", fontsize=10, fontweight="bold", color=INK["primary"])
        ax.text(x + 1.0, 1.35, b, ha="center", va="center", fontsize=9, color=INK["secondary"], linespacing=1.4)
        if k < len(steps) - 1:
            ax.annotate("", xy=(x + 2.35, 1.6), xytext=(x + 2.05, 1.6),
                        arrowprops=dict(arrowstyle="-|>", color=INK["muted"]))
    ax.set_title("Study design: Rashomon importance analysis of screen time, sleep and sex", fontsize=12)
    save_fig(fig, "r01_design")


def analyse():
    set_style()
    raws = {name: pd.read_csv(OUT / f"raw_{name}.csv") for name in ANALYSES if (OUT / f"raw_{name}.csv").exists()}
    tab = lambda df, n, index=False: save_table(df, n, index=index)
    tab(composition_table(raws), "r_table_composition")
    summ = summary_table(raws)
    tab(summ, "r_table_rid_summary")
    rob = robustness_table(raws)
    tab(rob, "r_table_robustness")
    single, best = single_model_table(raws["all_bdi14"])
    tab(single, "r_table_single_model")
    dec = decomposition_table(raws)
    tab(dec, "r_table_decomposition")
    fig_schematic()
    fig_cloud(raws["all_bdi14"])
    fig_rid(raws)
    fig_decomposition(dec, raws)
    fig_single_vs_rashomon(raws["all_bdi14"], best)
    items = fig_items(raws["all_bdi14"])
    tab(items, "r_table_items")
    fig_robustness(rob)
    # headline numbers for the paper
    rs = rashomon_set(raws["all_bdi14"])
    save_json({"n_models_total": int(len(raws["all_bdi14"])), "n_rashomon": int(len(rs)),
               "epsilon": EPSILON, "delta": DELTA, "n_configs": len(MODEL_POOL)}, "r_headline")


def run(n_jobs=-1, analyse_only=False, only=None):
    print("[Rashomon]")
    if not analyse_only:
        for name in (only or ANALYSES):
            compute(name, n_jobs)
    analyse()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--only", nargs="+", choices=list(ANALYSES))
    ap.add_argument("--n-jobs", type=int, default=-1)
    a = ap.parse_args()
    run(a.n_jobs, a.analyse_only, a.only)
