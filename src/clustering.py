"""Unsupervised learning (RQ3).

Part A - Lifestyle phenotypes: cluster adolescents on screen + sleep behaviour
         only (outcome and sex excluded), then test whether depression risk
         differs across the discovered phenotypes.
Part B - Symptom subtypes: among depressed adolescents, cluster the *shape* of
         the 21-item BDI profile (row-normalised, so clusters are not just
         severity levels) and compare screen/sleep behaviour between subtypes.
Part C - Symptom network: hierarchical clustering of the BDI items themselves.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.proportion import proportion_confint

from config import (BDI_ITEMS, BDI_LABELS, BDI_TOTAL, CLUSTER_VARS, INK, PALETTE, PRETTY,
                    SEED, SEX_COLORS, SLEEP_VARS, TARGET)
from data_loader import load_data
from utils import DIV_CMAP, cramers_v, save_fig, save_json, save_table, set_style

K_RANGE = range(2, 9)
K_INTERPRETABLE = range(3, 7)   # search window for a usable number of phenotypes

try:
    import umap
    HAS_UMAP = True
except ImportError:          # UMAP is optional; PCA is always produced
    HAS_UMAP = False


# ---------------------------------------------------------------------------
# Part A: lifestyle phenotypes
# ---------------------------------------------------------------------------
def model_selection(X):
    rows = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(X)
        gmm = GaussianMixture(n_components=k, covariance_type="full", n_init=3,
                              random_state=SEED).fit(X)
        agg = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(X)
        rows.append({
            "k": k,
            "KMeans inertia": km.inertia_,
            "KMeans silhouette": silhouette_score(X, km.labels_, sample_size=3000,
                                                  random_state=SEED),
            "KMeans Calinski-Harabasz": calinski_harabasz_score(X, km.labels_),
            "KMeans Davies-Bouldin": davies_bouldin_score(X, km.labels_),
            "GMM BIC": gmm.bic(X),
            "Agglomerative silhouette": silhouette_score(X, agg.labels_, sample_size=3000,
                                                         random_state=SEED),
            "ARI KMeans vs Agglomerative": adjusted_rand_score(km.labels_, agg.labels_),
            "ARI KMeans vs GMM": adjusted_rand_score(km.labels_, gmm.predict(X)),
        })
    return pd.DataFrame(rows).set_index("k")


def choose_k(sel):
    """Rank-aggregate silhouette (high), CH (high) and DB (low) inside K_INTERPRETABLE."""
    s = sel.loc[list(K_INTERPRETABLE)]
    ranks = (s["KMeans silhouette"].rank(ascending=False)
             + s["KMeans Calinski-Harabasz"].rank(ascending=False)
             + s["KMeans Davies-Bouldin"].rank(ascending=True))
    return int(ranks.idxmin())


def bootstrap_stability(X, k, n_boot=30):
    """Mean ARI between the full-data solution and solutions on 80% subsamples."""
    rng = np.random.default_rng(SEED)
    ref = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(X)
    aris = []
    for b in range(n_boot):
        idx = rng.choice(len(X), int(0.8 * len(X)), replace=False)
        km = KMeans(n_clusters=k, n_init=10, random_state=b).fit(X[idx])
        aris.append(adjusted_rand_score(ref.labels_[idx], km.labels_))
    return float(np.mean(aris)), float(np.std(aris))


def name_clusters(profile_z):
    """Readable names from the three most extreme standardised features."""
    words = {"screen_time_index": ("High screen", "Low screen"),
             "sleep_quality_index": ("Poor sleep quality", "Good sleep quality"),
             "avg_sleep_hours": ("Long sleep", "Short sleep"),
             "midsleep_weekend_hours": ("Late chronotype", "Early chronotype"),
             "social_jetlag_hours": ("High social jetlag", "Low social jetlag")}
    names = {}
    for c, row in profile_z.iterrows():
        top = row.abs().sort_values(ascending=False).index[:3]
        parts = [words[v][0] if row[v] > 0 else words[v][1] for v in top
                 if abs(row[v]) > 0.25]
        names[c] = " / ".join(parts) if parts else "Average"
    return names


def plot_model_selection(sel, k):
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
    specs = [("KMeans inertia", "Elbow (inertia)"), ("KMeans silhouette", "Silhouette (higher better)"),
             ("KMeans Davies-Bouldin", "Davies-Bouldin (lower better)"), ("GMM BIC", "GMM BIC (lower better)")]
    for ax, (col, title) in zip(axes, specs):
        ax.plot(sel.index, sel[col], marker="o", color=PALETTE[0])
        ax.axvline(k, color=PALETTE[1], ls="--", lw=1.2)
        ax.set(title=title, xlabel="Number of clusters k")
    if "Agglomerative silhouette" in sel:
        axes[1].plot(sel.index, sel["Agglomerative silhouette"], marker="s", color=PALETTE[2],
                     label="Ward")
        axes[1].legend(["K-means", "Selected k", "Ward"], loc="upper right")
    fig.suptitle("Choosing the number of lifestyle phenotypes", fontweight="bold", y=1.04)
    fig.tight_layout()
    save_fig(fig, "fig10_cluster_model_selection")


def plot_embedding(X, labels, names, title_suffix=""):
    pca = PCA(n_components=2, random_state=SEED).fit(X)
    emb = {"PCA": pca.transform(X)}
    if HAS_UMAP:
        emb["UMAP"] = umap.UMAP(n_neighbors=30, min_dist=0.2, random_state=SEED).fit_transform(X)
    fig, axes = plt.subplots(1, len(emb), figsize=(6.2 * len(emb), 5))
    axes = np.atleast_1d(axes)
    for ax, (kind, Z) in zip(axes, emb.items()):
        for c in sorted(np.unique(labels)):
            m = labels == c
            ax.scatter(Z[m, 0], Z[m, 1], s=6, alpha=0.5, color=PALETTE[c], linewidths=0,
                       label=f"C{c + 1}: {names[c]}")
        if kind == "PCA":
            ev = pca.explained_variance_ratio_
            ax.set(xlabel=f"PC1 ({ev[0]:.0%} variance)", ylabel=f"PC2 ({ev[1]:.0%} variance)")
            # loading arrows (biplot)
            for j, v in enumerate(CLUSTER_VARS):
                vec = pca.components_[:, j] * 3
                ax.annotate("", xy=vec, xytext=(0, 0),
                            arrowprops=dict(arrowstyle="->", color=INK["primary"], lw=1.2))
                ax.text(vec[0] * 1.12, vec[1] * 1.12, PRETTY[v], fontsize=7.5,
                        color=INK["primary"], ha="center")
        else:
            ax.set(xlabel="UMAP-1", ylabel="UMAP-2")
        ax.set_title(f"{kind} projection{title_suffix}")
    axes[0].legend(markerscale=3, fontsize=8, loc="best")
    fig.tight_layout()
    save_fig(fig, "fig11_cluster_embedding")


def plot_profiles(profile_z, prev, names, df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw={"width_ratios": [1.3, 1]})
    hm = profile_z.copy()
    hm.index = [f"C{c + 1}: {names[c]}" for c in hm.index]
    hm.columns = [PRETTY[c] for c in hm.columns]
    sns.heatmap(hm, cmap=DIV_CMAP, center=0, vmin=-1.5, vmax=1.5, annot=True, fmt=".2f",
                linewidths=2, linecolor=INK["surface"], ax=axes[0],
                cbar_kws={"label": "Mean z-score"})
    axes[0].set_title("A. Phenotype profiles (standardised means)")
    axes[0].tick_params(axis="x", rotation=25)
    for lab in axes[0].get_xticklabels():
        lab.set_ha("right")
    axes[0].grid(False)

    ax = axes[1]
    n_clusters = prev.cluster.nunique()
    x = np.arange(n_clusters)
    for k, sex in enumerate(["Boy", "Girl"]):
        p = prev[prev.sex == sex].set_index("cluster").reindex(range(n_clusters))
        ax.bar(x + (k - 0.5) * 0.38, p.prev * 100, 0.35, color=SEX_COLORS[sex], label=f"{sex}s",
               yerr=[(p.prev - p.lo) * 100, (p.hi - p.prev) * 100], capsize=3,
               error_kw={"ecolor": INK["secondary"], "lw": 1})
    overall = df[TARGET].mean() * 100
    ax.axhline(overall, color=INK["muted"], ls="--", lw=1)
    ax.text(len(x) - 0.5, overall + 0.8, f"overall {overall:.1f}%", ha="right", fontsize=8,
            color=INK["secondary"])
    ax.set_xticks(x, [f"C{c + 1}" for c in range(len(x))])
    ax.set(ylabel="% depressed (95% CI)", title="B. Depression prevalence by phenotype and sex")
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "fig12_cluster_profiles_prevalence")


def lifestyle_phenotypes(df):
    X = StandardScaler().fit_transform(df[CLUSTER_VARS])
    sel = model_selection(X)
    save_table(sel, "table7_cluster_model_selection")
    k = choose_k(sel)
    km = KMeans(n_clusters=k, n_init=50, random_state=SEED).fit(X)
    # order clusters by depression prevalence so C1 = lowest risk
    tmp = pd.Series(km.labels_, index=df.index)
    order = df.groupby(tmp)[TARGET].mean().sort_values().index
    remap = {old: new for new, old in enumerate(order)}
    labels = tmp.map(remap).values
    df = df.assign(cluster=labels)

    profile_raw = df.groupby("cluster")[CLUSTER_VARS].mean()
    profile_z = pd.DataFrame(X, columns=CLUSTER_VARS).groupby(labels).mean()
    names = name_clusters(profile_z)

    # depression prevalence per cluster and sex (Wilson CI)
    g = df.groupby(["cluster", "sex"])[TARGET].agg(["sum", "count"]).reset_index()
    lo, hi = proportion_confint(g["sum"], g["count"], method="wilson")
    prev = g.assign(prev=g["sum"] / g["count"], lo=lo, hi=hi)

    ct = pd.crosstab(df.cluster, df[TARGET])
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    logit = smf.logit("depressed ~ C(cluster) + is_girl", data=df).fit(disp=0)
    ci = logit.conf_int()
    ors = pd.DataFrame({"OR": np.exp(logit.params), "CI low": np.exp(ci[0]),
                        "CI high": np.exp(ci[1]), "p": logit.pvalues}).drop("Intercept")
    stab_mean, stab_sd = bootstrap_stability(X, k)

    summary = profile_raw.copy()
    summary.columns = [PRETTY[c] for c in summary.columns]
    summary.insert(0, "Name", [names[c] for c in summary.index])
    summary.insert(1, "n", df.cluster.value_counts().sort_index())
    summary["% girls"] = df.groupby("cluster").is_girl.mean() * 100
    summary["Mean BDI"] = df.groupby("cluster")[BDI_TOTAL].mean()
    summary["% depressed"] = df.groupby("cluster")[TARGET].mean() * 100
    summary.index = [f"C{c + 1}" for c in summary.index]
    save_table(summary, "table8_cluster_profiles")
    save_table(ors, "table9_cluster_odds_ratios")
    save_json({"k_selected": k, "chi2": chi2, "p": p, "dof": dof, "cramers_v": cramers_v(ct),
               "bootstrap_ARI_mean": stab_mean, "bootstrap_ARI_sd": stab_sd,
               "silhouette": float(sel.loc[k, "KMeans silhouette"]),
               "names": {f"C{c + 1}": n for c, n in names.items()}}, "cluster_summary")

    plot_model_selection(sel, k)
    plot_embedding(X, labels, names)
    plot_profiles(profile_z, prev, names, df)
    return df


# ---------------------------------------------------------------------------
# Part B: symptom subtypes among depressed adolescents
# ---------------------------------------------------------------------------
def symptom_subtypes(df):
    dep = df[df[TARGET] == 1].copy()
    # Row-normalise: share of each item in the person's total -> profile *shape*
    shape = dep[BDI_ITEMS].div(dep[BDI_TOTAL], axis=0).values
    rows = []
    for k in range(2, 7):
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(shape)
        rows.append({"k": k, "silhouette": silhouette_score(shape, km.labels_),
                     "Davies-Bouldin": davies_bouldin_score(shape, km.labels_)})
    sel = pd.DataFrame(rows).set_index("k")
    k = int(sel["silhouette"].idxmax())
    km = KMeans(n_clusters=k, n_init=50, random_state=SEED).fit(shape)
    dep["subtype"] = km.labels_

    item_means = dep.groupby("subtype")[BDI_ITEMS].mean()
    domains = {"Cognitive-affective": ["bdi_item_01", "bdi_item_02", "bdi_item_03", "bdi_item_05",
                                       "bdi_item_06", "bdi_item_07", "bdi_item_08", "bdi_item_09",
                                       "bdi_item_14"],
               "Somatic": ["bdi_item_11", "bdi_item_15", "bdi_item_16", "bdi_item_17",
                           "bdi_item_18", "bdi_item_19", "bdi_item_20"]}
    dom = pd.DataFrame({d: dep[cols].mean(axis=1) for d, cols in domains.items()})
    dep["somatic_ratio"] = dom["Somatic"] / (dom["Cognitive-affective"] + 1e-9)
    order = dep.groupby("subtype").somatic_ratio.mean().sort_values().index
    labels = {old: ("Cognitive-affective dominant" if i == 0 else
                    "Somatic dominant" if i == len(order) - 1 else f"Mixed {i}")
              for i, old in enumerate(order)}
    dep["subtype_name"] = dep.subtype.map(labels)

    # compare behaviour across subtypes (Kruskal-Wallis + eta^2_H)
    comp = []
    for v in ["screen_time_index"] + SLEEP_VARS + [BDI_TOTAL, "is_girl"]:
        groups = [g[v].values for _, g in dep.groupby("subtype_name")]
        h, p = stats.kruskal(*groups)
        eta2 = (h - k + 1) / (len(dep) - k)
        row = {"Variable": PRETTY.get(v, v), "H": h, "p": p, "eta2_H": eta2}
        for name, g in dep.groupby("subtype_name"):
            row[name] = g[v].mean()
        comp.append(row)
    comp = pd.DataFrame(comp).set_index("Variable")
    save_table(sel, "table10_symptom_subtype_selection")
    save_table(comp, "table11_symptom_subtype_comparison")
    save_json({"k_selected": k, "n_depressed": int(len(dep)),
               "sizes": dep.subtype_name.value_counts().to_dict()}, "symptom_subtype_summary")

    # figure: item profiles of each subtype
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    x = np.arange(len(BDI_ITEMS))
    for i, sub in enumerate(order):
        name = labels[sub]
        n = (dep.subtype == sub).sum()
        ax.plot(x, item_means.loc[sub], marker="o", color=PALETTE[i], label=f"{name} (n={n})")
    ax.set_xticks(x, [BDI_LABELS[c] for c in BDI_ITEMS], rotation=60, ha="right")
    ax.set(ylabel="Mean item score (0-3)", title="A. BDI symptom subtypes among depressed adolescents")
    ax.legend()

    ax = axes[1]
    vars_ = ["screen_time_index", "sleep_quality_index", "avg_sleep_hours", "midsleep_weekend_hours"]
    zs = dep[vars_].apply(lambda s: (s - df[s.name].mean()) / df[s.name].std())
    zs["subtype_name"] = dep.subtype_name
    zm = zs.groupby("subtype_name")[vars_].mean().loc[[labels[o] for o in order]]
    y = np.arange(len(vars_))
    for i, (name, row) in enumerate(zm.iterrows()):
        ax.barh(y + (i - (len(zm) - 1) / 2) * 0.8 / len(zm), row.values, 0.8 / len(zm) - 0.02,
                color=PALETTE[i], label=name)
    ax.axvline(0, color=INK["muted"], lw=1)
    ax.set_yticks(y, [PRETTY[v] for v in vars_])
    ax.invert_yaxis()
    ax.set(xlabel="Mean z-score vs whole sample", title="B. Screen & sleep by subtype")
    fig.tight_layout()
    save_fig(fig, "fig13_symptom_subtypes")
    return dep


# ---------------------------------------------------------------------------
# Part C: clustering of BDI items (symptom structure)
# ---------------------------------------------------------------------------
def item_dendrogram(df):
    corr = df[BDI_ITEMS + ["sleep_quality_index", "avg_sleep_hours", "screen_time_index"]] \
        .corr(method="spearman")
    dist = 1 - corr.abs()
    np.fill_diagonal(dist.values, 0)
    Z = linkage(squareform(dist.values, checks=False), method="average")
    fig, ax = plt.subplots(figsize=(10, 4.8))
    labels = [BDI_LABELS.get(c, PRETTY.get(c, c)) for c in corr.columns]
    dendrogram(Z, labels=labels, ax=ax, color_threshold=0.75,
               above_threshold_color=INK["muted"], leaf_rotation=70)
    for lab in ax.get_xticklabels():
        if lab.get_text() in {PRETTY["sleep_quality_index"], PRETTY["avg_sleep_hours"],
                              PRETTY["screen_time_index"]}:
            lab.set_color(PALETTE[1])
            lab.set_fontweight("bold")
    ax.set(ylabel="1 - |Spearman rho|",
           title="Hierarchical clustering of BDI symptoms with screen & sleep measures (orange)")
    ax.grid(False)
    save_fig(fig, "fig14_symptom_dendrogram")


def run():
    set_style()
    print("[Clustering]")
    df = load_data()
    clustered = lifestyle_phenotypes(df)
    clustered[["subject_id", "cluster"]].to_csv(
        __import__("config").TAB_DIR / "cluster_assignments.csv", index=False)
    symptom_subtypes(df)
    item_dendrogram(df)


if __name__ == "__main__":
    run()
