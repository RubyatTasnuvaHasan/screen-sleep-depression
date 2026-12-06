"""Benchmark of the 12 models in the course report template, on the conference paper's
feature set (3 screen items, 7 sleep measures, sex - no engineered features).

Same protocol as classification.py / deep_learning.py: shared stratified 80/20 split,
hyper-parameters tuned by 5-fold CV on the training set, decision threshold = Youden J
on 5-fold out-of-fold training predictions (which also give the validation accuracy).

Output: results/tables/r_table_benchmark.csv (Train/Val/Test accuracy, F1, Kappa,
Recall, Precision, AUC and extras for every model). Run: python src/benchmark.py
"""
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

import classification as C
import deep_learning as D
from data_loader import load_data, train_test
from rashomon import SCREEN, SEX, SLEEP
from utils import (bootstrap_auc_ci, classification_metrics, save_json, save_table, set_seed,
                   youden_threshold)

FEATURES = SCREEN + SLEEP + SEX
ORDER = ["SVM", "Random Forest", "AdaBoost", "KNN", "XGBoost", "Bagging", "ANN", "LSTM", "Bi-LSTM",
         "1D-CNN", "Logistic Regression", "Decision Tree"]


PARAMS = {}   # tuned settings, saved so the Colab script can reuse them


def classical(df):
    X_tr, X_te, y_tr, y_te = train_test(df, FEATURES)
    pos_weight = (y_tr == 0).sum() / (y_tr == 1).sum()
    out = {}
    for name, (est, space) in C.model_zoo(pos_weight).items():
        t0 = time.time()
        model, best, _ = C.tune(name, est, space, X_tr, y_tr)
        PARAMS[name] = {k: (float(v) if isinstance(v, np.floating) else int(v) if isinstance(v, np.integer) else v)
                        for k, v in best.items()}
        out[name], _ = C.evaluate(name, model, X_tr, y_tr, X_te, y_te)
        print(f"  {name:20s} test AUC={out[name]['ROC-AUC']:.3f}  ({time.time() - t0:.0f}s)")
    return out


def deep(df):
    d = D.prepare(df, FEATURES)
    out = {}
    for kind in ["ANN", "LSTM", "Bi-LSTM", "1D-CNN"]:
        t0 = time.time()
        cfg, lam, _ = D.grid_search(kind, d)
        PARAMS[kind] = {"units": list(cfg["units"]), "dropout": float(cfg["dropout"]), "lr": float(cfg["lr"])}
        oof, cv_mean, cv_sd = D.out_of_fold(kind, cfg, lam, d)
        thr = youden_threshold(d["y_tr"], oof)
        run = D.deep_ensemble(kind, cfg, lam, d)
        m = {"Train accuracy": accuracy_score(d["y_tr"], run["train_prob"] >= thr),
             "Val accuracy": accuracy_score(d["y_tr"], oof >= thr)}
        m.update(classification_metrics(d["y_te"], run["prob"], thr))
        m["CV ROC-AUC mean"], m["CV ROC-AUC sd"] = cv_mean, cv_sd
        m["AUC 95% CI low"], m["AUC 95% CI high"] = bootstrap_auc_ci(d["y_te"], run["prob"])
        out[kind] = m
        print(f"  {kind:20s} test AUC={m['ROC-AUC']:.3f}  ({time.time() - t0:.0f}s)")
    return out


def run():
    set_seed()
    print("[Benchmark: 12 template models on paper features]")
    df = load_data()
    res = {**classical(df), **deep(df)}
    table = pd.DataFrame(res).T.loc[ORDER]
    save_table(table, "r_table_benchmark")
    save_json(PARAMS, "r_benchmark_params")
    return table


if __name__ == "__main__":
    run()
