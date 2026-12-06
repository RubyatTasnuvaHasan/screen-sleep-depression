"""Deep learning (RQ4): PyTorch neural networks for depression screening.

Models (the four deep rows of the course report template, plus the proposed method)
------
1. ANN       - feed-forward network (Linear -> BatchNorm -> ReLU -> Dropout blocks).
2. LSTM      - each of the 16 predictors is one step of a sequence; a learned
               per-feature embedding turns the value into a token, and the final
               LSTM hidden state feeds the classifier.
3. Bi-LSTM   - as LSTM, reading the feature sequence in both directions.
4. 1D-CNN    - two Conv1d blocks slide over the ordered feature vector (features are
               grouped: screen items, sleep items, sleep timing, sex, engineered),
               then a dense layer.
5. MTL-ANN   - proposed multi-task network: a shared ANN trunk with two heads that
               jointly (a) classify depression (BDI >= 14) and (b) regress the
               continuous BDI score. The regression head uses the severity
               information that a binary label discards, acting as an auxiliary
               signal / regulariser.

The survey data are not a time series, so LSTM / Bi-LSTM / 1D-CNN treat the feature
vector as an ordered sequence; this is a common way to apply them to tabular data,
and their results are interpreted with that caveat.

Every model is a 5-seed deep ensemble trained with weighted BCE, AdamW and early
stopping on an internal validation split. Architecture hyper-parameters are chosen
by grid search on that split. As in classification.py, the decision threshold is
the Youden point of 5-fold out-of-fold predictions on the training set, which also
give the validation accuracy; the shared hold-out test set is used once.
"""
import copy
import itertools
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, mean_absolute_error, mean_squared_error, r2_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from config import BDI_TOTAL, CV_FOLDS, FULL_FEATURES, INK, MODEL_DIR, PALETTE, PRED_DIR, SEED
from data_loader import load_data, train_test
from utils import (SEQ_CMAP, bootstrap_auc_ci, classification_metrics, save_fig, save_json,
                   save_table, set_seed, set_style, youden_threshold)

torch.set_num_threads(4)
MAX_EPOCHS, PATIENCE, BATCH = 300, 30, 128
N_SEEDS = 5
MTL_WEIGHTS = [0.5, 1.0]

# "units" means: hidden layer sizes (ANN), LSTM hidden size (LSTM / Bi-LSTM),
# convolution channels (1D-CNN).
GRIDS = {
    "ANN": {"units": [(64, 32), (128, 64, 32)], "dropout": [0.2, 0.4], "lr": [1e-3, 3e-3]},
    "LSTM": {"units": [(32,), (64,)], "dropout": [0.2, 0.4], "lr": [1e-3, 3e-3]},
    "Bi-LSTM": {"units": [(32,), (64,)], "dropout": [0.2, 0.4], "lr": [1e-3, 3e-3]},
    "1D-CNN": {"units": [(16, 32), (32, 64)], "dropout": [0.2, 0.4], "lr": [1e-3, 3e-3]},
}
GRIDS["MTL-ANN"] = GRIDS["ANN"]
DISPLAY = {"ANN": "ANN", "LSTM": "LSTM", "Bi-LSTM": "Bi-LSTM", "1D-CNN": "1D-CNN",
           "MTL-ANN": "MTL-ANN (proposed)"}
KINDS = list(DISPLAY)


# ---------------------------------------------------------------------------
# Architectures: an encoder produces a representation h; heads map h to outputs
# ---------------------------------------------------------------------------
class MLPEncoder(nn.Module):
    def __init__(self, n_in, units, dropout):
        super().__init__()
        layers, d = [], n_in
        for h in units:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        self.net = nn.Sequential(*layers)
        self.out_dim = d

    def forward(self, x):
        return self.net(x)


class RNNEncoder(nn.Module):
    """Feature-as-token LSTM: token_f = value_f * W_f + b_f (one embedding per feature)."""

    def __init__(self, n_in, units, dropout, bidirectional, emb_dim=16):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_in, emb_dim) * 0.1)
        self.b = nn.Parameter(torch.zeros(n_in, emb_dim))
        self.lstm = nn.LSTM(emb_dim, units[0], batch_first=True, bidirectional=bidirectional)
        self.drop = nn.Dropout(dropout)
        self.out_dim = units[0] * (2 if bidirectional else 1)

    def forward(self, x):
        tokens = x.unsqueeze(-1) * self.W + self.b            # (batch, features, emb_dim)
        _, (h_n, _) = self.lstm(tokens)                        # h_n: (directions, batch, units)
        h = torch.cat(list(h_n), dim=-1)
        return self.drop(h)


class CNNEncoder(nn.Module):
    def __init__(self, n_in, units, dropout, dense=32):
        super().__init__()
        c1, c2 = units
        self.conv = nn.Sequential(
            nn.Conv1d(1, c1, kernel_size=3, padding=1), nn.BatchNorm1d(c1), nn.ReLU(),
            nn.Conv1d(c1, c2, kernel_size=3, padding=1), nn.BatchNorm1d(c2), nn.ReLU(),
            nn.Dropout(dropout))
        self.dense = nn.Sequential(nn.Linear(c2 * n_in, dense), nn.ReLU(), nn.Dropout(dropout))
        self.out_dim = dense

    def forward(self, x):
        return self.dense(self.conv(x.unsqueeze(1)).flatten(1))


class TabularNet(nn.Module):
    def __init__(self, encoder, multitask=False):
        super().__init__()
        self.encoder = encoder
        self.cls = nn.Linear(encoder.out_dim, 1)
        self.reg = nn.Linear(encoder.out_dim, 1) if multitask else None

    def forward(self, x):
        h = self.encoder(x)
        return self.cls(h).squeeze(-1), None if self.reg is None else self.reg(h).squeeze(-1)

    def embed(self, x):
        return self.encoder(x)


def build_model(kind, n_in, cfg):
    units, dropout = cfg["units"], cfg["dropout"]
    if kind in ("ANN", "MTL-ANN"):
        enc = MLPEncoder(n_in, units, dropout)
    elif kind in ("LSTM", "Bi-LSTM"):
        enc = RNNEncoder(n_in, units, dropout, bidirectional=kind == "Bi-LSTM")
    elif kind == "1D-CNN":
        enc = CNNEncoder(n_in, units, dropout)
    else:
        raise ValueError(kind)
    return TabularNet(enc, multitask=kind == "MTL-ANN")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_net(kind, cfg, X_tr, y_tr, r_tr, X_val, y_val, seed, lam=0.0):
    """Train with early stopping on validation ROC-AUC. Returns model, best AUC, history."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(kind, X_tr.shape[1], cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=10)
    pos_weight = torch.tensor((y_tr == 0).sum() / (y_tr == 1).sum(), dtype=torch.float32)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    mse = nn.MSELoss()
    Xt = torch.tensor(X_tr, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.float32)
    rt = torch.tensor(r_tr, dtype=torch.float32)
    Xv = torch.tensor(X_val, dtype=torch.float32)
    yv_t = torch.tensor(y_val, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    best_auc, best_state, wait = -np.inf, None, 0
    hist = {"train_loss": [], "val_loss": [], "val_auc": []}  # losses = classification BCE
    for epoch in range(MAX_EPOCHS):
        model.train()
        perm = torch.randperm(len(Xt), generator=g)
        tot_bce = 0.0
        for i in range(0, len(Xt), BATCH):
            idx = perm[i:i + BATCH]
            if len(idx) < 2:
                continue
            logit, reg = model(Xt[idx])
            loss_bce = bce(logit, yt[idx])
            loss = loss_bce
            if reg is not None:
                loss = loss + lam * mse(reg, rt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_bce += loss_bce.item() * len(idx)
        model.eval()
        with torch.no_grad():
            vlogit, _ = model(Xv)
            vloss = bce(vlogit, yv_t).item()
            vauc = roc_auc_score(y_val, torch.sigmoid(vlogit).numpy())
        hist["train_loss"].append(tot_bce / len(Xt))
        hist["val_loss"].append(vloss)
        hist["val_auc"].append(vauc)
        sched.step(vauc)
        if vauc > best_auc + 1e-4:
            best_auc, best_state, wait = vauc, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    hist["best_epoch"] = int(np.argmax(hist["val_auc"]))
    return model, best_auc, hist


def predict(model, X):
    with torch.no_grad():
        logit, reg = model(torch.tensor(X, dtype=torch.float32))
    return torch.sigmoid(logit).numpy(), None if reg is None else reg.numpy()


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------
def prepare(df, features=FULL_FEATURES):
    X_tr_df, X_te_df, y_tr_s, y_te_s = train_test(df, features)
    # auxiliary regression target: standardised log(1 + BDI)
    r_all = np.log1p(df[BDI_TOTAL])
    r_mu, r_sd = r_all.loc[X_tr_df.index].mean(), r_all.loc[X_tr_df.index].std()
    r = ((r_all - r_mu) / r_sd).values
    pos = {i: k for k, i in enumerate(df.index)}
    tr_idx = [pos[i] for i in X_tr_df.index]
    te_idx = [pos[i] for i in X_te_df.index]
    return dict(X_tr=X_tr_df.values, X_te=X_te_df.values, y_tr=y_tr_s.values, y_te=y_te_s.values,
                r_tr=r[tr_idx], r_te=r[te_idx], r_mu=r_mu, r_sd=r_sd,
                test_index=X_te_df.index, sex_te=df.loc[X_te_df.index, "sex"].values,
                bdi_te=df.loc[X_te_df.index, BDI_TOTAL].values)


def inner_split(X, y, r, seed=SEED):
    i_tr, i_val = train_test_split(np.arange(len(y)), test_size=0.15, stratify=y,
                                   random_state=seed)
    sc = StandardScaler().fit(X[i_tr])
    return (sc.transform(X[i_tr]), y[i_tr], r[i_tr], sc.transform(X[i_val]), y[i_val], sc)


def grid_search(kind, d):
    Xa, ya, ra, Xv, yv, _ = inner_split(d["X_tr"], d["y_tr"], d["r_tr"])
    grid = GRIDS[kind]
    lams = MTL_WEIGHTS if kind == "MTL-ANN" else [0.0]
    rows = []
    for units, dropout, lr, lam in itertools.product(grid["units"], grid["dropout"], grid["lr"], lams):
        cfg = {"units": units, "dropout": dropout, "lr": lr}
        _, auc, hist = train_net(kind, cfg, Xa, ya, ra, Xv, yv, seed=SEED, lam=lam)
        rows.append({**cfg, "lambda": lam, "val_auc": auc, "epochs": len(hist["val_auc"])})
    res = pd.DataFrame(rows).sort_values("val_auc", ascending=False)
    best = res.iloc[0]
    return ({"units": best["units"], "dropout": best["dropout"], "lr": best["lr"]},
            float(best["lambda"]), res)


def out_of_fold(kind, cfg, lam, d):
    """5-fold out-of-fold probabilities on the training set (same folds as classical CV)."""
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    oof, aucs = np.zeros(len(d["y_tr"])), []
    for f, (i_tr, i_va) in enumerate(skf.split(d["X_tr"], d["y_tr"])):
        Xa, ya, ra, Xv, yv, sc = inner_split(d["X_tr"][i_tr], d["y_tr"][i_tr], d["r_tr"][i_tr], seed=f)
        m, _, _ = train_net(kind, cfg, Xa, ya, ra, Xv, yv, seed=f, lam=lam)
        oof[i_va] = predict(m, sc.transform(d["X_tr"][i_va]))[0]
        aucs.append(roc_auc_score(d["y_tr"][i_va], oof[i_va]))
    return oof, float(np.mean(aucs)), float(np.std(aucs))


def deep_ensemble(kind, cfg, lam, d):
    Xa, ya, ra, Xv, yv, sc = inner_split(d["X_tr"], d["y_tr"], d["r_tr"])
    Xte, Xtr_all = sc.transform(d["X_te"]), sc.transform(d["X_tr"])
    train_p, test_p, test_r, hists, models = [], [], [], [], []
    for s in range(N_SEEDS):
        m, _, hist = train_net(kind, cfg, Xa, ya, ra, Xv, yv, seed=SEED + s, lam=lam)
        p, r = predict(m, Xte)
        test_p.append(p)
        train_p.append(predict(m, Xtr_all)[0])
        if r is not None:
            test_r.append(r)
        hists.append(hist)
        models.append(m)
    return dict(prob=np.mean(test_p, axis=0), train_prob=np.mean(train_p, axis=0),
                single_probs=test_p, hists=hists, models=models, scaler=sc, X_test_scaled=Xte,
                reg=np.mean(test_r, axis=0) if test_r else None)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_learning_curves(runs):
    fig, axes = plt.subplots(2, len(runs), figsize=(3.4 * len(runs), 6), sharey="row")
    for k, (kind, run) in enumerate(runs.items()):
        color = PALETTE[k]
        for h in run["hists"]:
            axes[0, k].plot(h["train_loss"], color=color, lw=1, alpha=0.35)
            axes[0, k].plot(h["val_loss"], color=color, lw=1.5)
            axes[1, k].plot(h["val_auc"], color=color, lw=1.3, alpha=0.85)
            axes[1, k].plot(h["best_epoch"], h["val_auc"][h["best_epoch"]], "o", color=color, ms=5)
        axes[0, k].set_title(DISPLAY[kind])
        axes[1, k].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Weighted BCE loss\n(faint = train, solid = val)")
    axes[1, 0].set_ylabel("Validation ROC-AUC\n(dot = early-stopping epoch)")
    fig.suptitle("Learning curves of the deep models (5 seeds each)", fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig20_dl_learning_curves")


def plot_regression_and_embedding(d, run):
    pred_bdi = np.expm1(run["reg"] * d["r_sd"] + d["r_mu"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    ax = axes[0]
    ax.scatter(d["bdi_te"], pred_bdi, s=10, alpha=0.4, color=PALETTE[0], linewidths=0)
    lim = [0, max(d["bdi_te"].max(), pred_bdi.max()) + 2]
    ax.plot(lim, lim, ls="--", color=INK["muted"], lw=1)
    ax.axvline(14, color=PALETTE[7], lw=1, ls=":")
    ax.axhline(14, color=PALETTE[7], lw=1, ls=":")
    r2 = r2_score(d["bdi_te"], pred_bdi)
    ax.set(xlabel="Observed BDI", ylabel="Predicted BDI (MTL-ANN regression head)",
           title=f"A. Auxiliary regression head (R2={r2:.2f})", xlim=lim, ylim=lim)

    # Deep feature extraction: penultimate-layer embedding of the first ensemble member
    with torch.no_grad():
        emb = run["models"][0].embed(torch.tensor(run["X_test_scaled"], dtype=torch.float32)).numpy()
    Z = PCA(n_components=2, random_state=SEED).fit_transform(emb)
    ax = axes[1]
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=d["bdi_te"], cmap=SEQ_CMAP, s=12, alpha=0.8, linewidths=0,
                    vmin=0, vmax=30)
    dep = d["y_te"] == 1
    ax.scatter(Z[dep, 0], Z[dep, 1], s=22, facecolors="none", edgecolors=PALETTE[7], lw=0.6,
               label="Depressed (BDI>=14)")
    fig.colorbar(sc, ax=ax, label="Observed BDI")
    ax.set(xlabel="PC1 of learned embedding", ylabel="PC2",
           title="B. Learned representation (penultimate layer, test set)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    save_fig(fig, "fig21_dl_regression_embedding")
    return {"R2": r2, "MAE": mean_absolute_error(d["bdi_te"], pred_bdi),
            "RMSE": float(np.sqrt(mean_squared_error(d["bdi_te"], pred_bdi)))}


def run():
    set_style()
    set_seed()
    print("[Deep learning]")
    df = load_data()
    d = prepare(df)
    results, preds, runs, grids, summary = {}, {}, {}, [], {}
    for kind in KINDS:
        t0 = time.time()
        cfg, lam, grid = grid_search(kind, d)
        grids.append(grid.assign(model=DISPLAY[kind]))
        oof, cv_mean, cv_sd = out_of_fold(kind, cfg, lam, d)
        thr = youden_threshold(d["y_tr"], oof)
        run_ = deep_ensemble(kind, cfg, lam, d)
        runs[kind] = run_
        m = {"Train accuracy": accuracy_score(d["y_tr"], run_["train_prob"] >= thr),
             "Val accuracy": accuracy_score(d["y_tr"], oof >= thr)}
        m.update(classification_metrics(d["y_te"], run_["prob"], thr))
        m["CV ROC-AUC mean"], m["CV ROC-AUC sd"] = cv_mean, cv_sd
        m["AUC 95% CI low"], m["AUC 95% CI high"] = bootstrap_auc_ci(d["y_te"], run_["prob"])
        single = [roc_auc_score(d["y_te"], p) for p in run_["single_probs"]]
        m["Single-seed AUC mean"], m["Single-seed AUC sd"] = np.mean(single), np.std(single)
        m["Train time (s)"] = time.time() - t0
        name = DISPLAY[kind]
        results[name], preds[name] = m, run_["prob"]
        summary[kind] = {"config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
                         "lambda": lam}
        torch.save([mm.state_dict() for mm in run_["models"]],
                   MODEL_DIR / f"{kind.lower().replace('-', '_')}_ensemble.pt")
        print(f"  {name:20s} CV AUC={cv_mean:.3f}+/-{cv_sd:.3f}  test AUC={m['ROC-AUC']:.3f}  "
              f"({time.time() - t0:.0f}s)")

    table = pd.DataFrame(results).T
    save_table(table, "table15_deep_learning_test_metrics")
    save_table(pd.concat(grids), "dl_grid_search", index=False)
    pd.DataFrame(preds, index=d["test_index"]).assign(y_true=d["y_te"], sex=d["sex_te"]) \
        .to_csv(PRED_DIR / "deep_test_predictions.csv")
    plot_learning_curves(runs)
    summary["mtl_regression_head"] = plot_regression_and_embedding(d, runs["MTL-ANN"])
    save_json(summary, "dl_summary")
    return table


if __name__ == "__main__":
    run()
