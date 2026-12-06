# =============================================================================
# Screen time, sleep and adolescent depression - all 12 models + report table
# CINF 528 - Rubyat Tasnuva Hasan
#
# Runs in Google Colab (or any Python 3 with pandas, scikit-learn, xgboost, torch).
#
# HOW TO RUN IN COLAB
#   1. Upload screen_time_mental_health.csv and bdi_and_screen_items.csv
#      (folder icon on the left -> upload). They go to /content.
#   2. Paste this whole file into one cell and run it (about 10-15 minutes on CPU).
#   3. The table is printed at the end and saved as model_results.csv / .xlsx.
#
# Steps: 1) load  2) clean  3) preprocess  4) split  5) feature selection (random forest)
#        6) evaluation helper  7) eight classical models  8) four deep-learning models  9) report table
# =============================================================================

import copy
import os
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
SEED = 42

# Folder with the two CSV files. In Colab, uploaded files are in /content.
# If you keep them in Google Drive instead, run:
#   from google.colab import drive; drive.mount("/content/drive")
# and set DATA_FOLDER = "/content/drive/MyDrive/<your folder>".
DATA_FOLDER = "/content" if os.path.exists("/content") else "data/raw"
RESULTS_FOLDER = os.environ.get("RESULTS_FOLDER", ".")       # where the result files are written
os.makedirs(RESULTS_FOLDER, exist_ok=True)


# -----------------------------------------------------------------------------
# 1. LOAD THE DATA
# -----------------------------------------------------------------------------
summary = pd.read_csv(os.path.join(DATA_FOLDER, "screen_time_mental_health.csv"))
items = pd.read_csv(os.path.join(DATA_FOLDER, "bdi_and_screen_items.csv"))
df = pd.merge(summary, items, on="subject_id")          # one row per student
print("Rows and columns after merging:", df.shape)


# -----------------------------------------------------------------------------
# 2. CLEANING
# -----------------------------------------------------------------------------
print("Missing values:", df.isnull().sum().sum())
print("Duplicate students:", df.duplicated(subset="subject_id").sum())
df = df.dropna().drop_duplicates(subset="subject_id")   # (there are none)


# -----------------------------------------------------------------------------
# 3. PREPROCESSING
# -----------------------------------------------------------------------------
df["is_girl"] = (df["sex"] == "Girl").astype(int)       # Girl = 1, Boy = 0

# 11 predictors: 3 screen-time items, 7 sleep measures, sex.
# The 21 BDI items are NOT used: they add up to the depression score (data leakage).
features = [
    "screen_normal_day_1to6", "screen_weekday_1to6", "screen_weekend_1to6",          # screen time
    "sqi_fall_asleep_1to6", "sqi_repeated_awake_1to6", "sqi_disturbed_1to6",         # sleep quality
    "sqi_early_awake_1to6", "avg_sleep_hours", "midsleep_weekend_hours",             # sleep
    "social_jetlag_hours", "is_girl",                                                # sleep timing, sex
]
X = df[features]
y = df["depressed"]                                     # 1 = BDI score 14 or more
print("Class balance (0 = not depressed, 1 = depressed):", y.value_counts().to_dict())


# -----------------------------------------------------------------------------
# 4. TRAIN / TEST SPLIT (80% / 20%, same share of depressed students in both)
# -----------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
print("Training rows:", len(X_train), "| Test rows:", len(X_test))

folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)   # 5-fold validation


# -----------------------------------------------------------------------------
# 5. FEATURE SELECTION WITH A RANDOM FOREST
# -----------------------------------------------------------------------------
# Only TRAINING data is used here, so the test set stays untouched.
#
# Step A - rank the features. A random forest is trained on 75% of the training data, and
# permutation importance is measured on the other 25%: how much the AUC drops when one
# feature is shuffled. (The forest's built-in importance is not used: it favours features
# with many different values, such as hours, over 1-6 rating items.)
X_fit, X_hold, y_fit, y_hold = train_test_split(X_train, y_train, test_size=0.25, stratify=y_train,
                                                random_state=0)
forest = RandomForestClassifier(n_estimators=400, max_depth=11, min_samples_leaf=55, max_features=0.2325,
                                class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)
forest.fit(X_fit, y_fit)
perm = permutation_importance(forest, X_hold, y_hold, scoring="roc_auc", n_repeats=30, random_state=0)
ranking = pd.Series(perm.importances_mean, index=features).sort_values(ascending=False)
print("Feature ranking (drop in AUC when shuffled):")
print(ranking.round(4).to_string())

# Step B - how many features to keep? 5-fold cross-validated AUC of a random forest using the
# top 1, 2, ..., 11 features. Keep the SMALLEST number whose AUC is within 0.005 of the best.
cv_auc = {}
for k in range(1, len(ranking) + 1):
    top_k = list(ranking.index[:k])
    rf_k = RandomForestClassifier(n_estimators=200, max_depth=11, min_samples_leaf=55,
                                  class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)
    cv_auc[k] = cross_val_score(rf_k, X_train[top_k], y_train, cv=folds, scoring="roc_auc").mean()
best_auc = max(cv_auc.values())
n_keep = min(k for k, auc in cv_auc.items() if auc >= best_auc - 0.005)
selected = list(ranking.index[:n_keep])
print("\nCross-validated AUC by number of top features:")
print(pd.Series(cv_auc).round(3).to_string())
print(f"\nKeeping the top {n_keep} features: {selected}")
pd.DataFrame({"rank": range(1, len(ranking) + 1), "feature": ranking.index,
              "permutation_importance": ranking.values, "importance_sd": perm.importances_std[
                  [features.index(f) for f in ranking.index]],
              "cv_auc_top_k": [cv_auc[k] for k in range(1, len(ranking) + 1)],
              "selected": [k <= n_keep for k in range(1, len(ranking) + 1)]}
             ).to_csv(os.path.join(RESULTS_FOLDER, "feature_selection.csv"), index=False)

# All models below use only the selected features.
features = selected
X_train, X_test = X_train[selected], X_test[selected]


# -----------------------------------------------------------------------------
# 6. EVALUATION HELPER (the columns of the professor's table)
# -----------------------------------------------------------------------------
def report_row(name, val_prob, train_prob, test_prob):
    """val_prob: 5-fold out-of-fold predictions on the training set (validation).
    The decision threshold is the one that best balances sensitivity and specificity
    on the validation predictions (Youden's J), because only 16% of students are
    depressed and the usual 0.5 would miss many of them."""
    fpr, tpr, thresholds = roc_curve(y_train, val_prob)
    threshold = thresholds[np.argmax(tpr - fpr)]
    test_pred = (test_prob >= threshold).astype(int)
    return {
        "Model": name,
        "Train_accuracy": accuracy_score(y_train, train_prob >= threshold),
        "Val_accuracy": accuracy_score(y_train, val_prob >= threshold),
        "Test_accuracy": accuracy_score(y_test, test_pred),
        "F1_score": f1_score(y_test, test_pred),
        "Kappa": cohen_kappa_score(y_test, test_pred),
        "Recall": recall_score(y_test, test_pred),
        "Precision": precision_score(y_test, test_pred),
        "AUC": roc_auc_score(y_test, test_prob),
    }


results = []


# -----------------------------------------------------------------------------
# 7. EIGHT CLASSICAL MODELS
# -----------------------------------------------------------------------------
# Settings found by hyper-parameter tuning (randomised search, 5-fold CV) in the project
# (tuned on all 11 features and reused here for the selected features).
# class_weight="balanced" gives the smaller "depressed" class more weight.
pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
scaled = lambda model: Pipeline([("scale", StandardScaler()), ("clf", model)])   # z-score inputs

classical_models = {
    "SVM": scaled(SVC(kernel="rbf", C=0.59874749104614, gamma=0.001378323745500718,
                      class_weight="balanced", probability=True, random_state=SEED)),
    "Random Forest": RandomForestClassifier(n_estimators=400, max_depth=11, min_samples_leaf=55,
                                            max_features=0.23251528890399842,
                                            class_weight="balanced_subsample", n_jobs=-1, random_state=SEED),
    "AdaBoost": AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1, class_weight="balanced"),
                                   n_estimators=409, learning_rate=0.04649617447336333, random_state=SEED),
    "KNN": scaled(KNeighborsClassifier(n_neighbors=387, weights="distance", p=2)),
    "XGBoost": XGBClassifier(n_estimators=332, max_depth=2, learning_rate=0.013905315749737282,
                             subsample=0.6658623412571767, colsample_bytree=0.6590017374859319,
                             min_child_weight=13, reg_lambda=0.5027022362089214,
                             scale_pos_weight=pos_weight, objective="binary:logistic", eval_metric="logloss",
                             tree_method="hist", n_jobs=-1, random_state=SEED),
    "Bagging": BaggingClassifier(estimator=DecisionTreeClassifier(max_depth=4, min_samples_leaf=13,
                                                                  class_weight="balanced"),
                                 n_estimators=200, max_samples=0.6154469128110744, max_features=0.5079831261101071,
                                 random_state=SEED),
    "Logistic Regression": scaled(LogisticRegression(C=0.004982752357076452, penalty="l2", solver="liblinear",
                                                     class_weight="balanced", max_iter=2000)),
    "Decision Tree": DecisionTreeClassifier(criterion="entropy", max_depth=5, min_samples_leaf=98,
                                            class_weight="balanced", random_state=SEED),
}

for name, model in classical_models.items():
    val_prob = cross_val_predict(model, X_train, y_train, cv=folds, method="predict_proba")[:, 1]
    model.fit(X_train, y_train)
    train_prob = model.predict_proba(X_train)[:, 1]
    test_prob = model.predict_proba(X_test)[:, 1]
    results.append(report_row(name, val_prob, train_prob, test_prob))
    print(f"{name:20s} test AUC = {results[-1]['AUC']:.3f}")


# -----------------------------------------------------------------------------
# 8. FOUR DEEP-LEARNING MODELS (PyTorch)
# -----------------------------------------------------------------------------
# ANN     : feed-forward network
# LSTM    : each selected predictor is one step of a sequence
# Bi-LSTM : the same, read in both directions
# 1D-CNN  : convolutions slide over the ordered list of predictors
# Each model is an average of 5 networks trained with different random seeds.
torch.set_num_threads(4)
MAX_EPOCHS, PATIENCE, BATCH = 300, 30, 128

deep_settings = {          # tuned settings: layer sizes / LSTM units / CNN channels, dropout, learning rate
    "ANN": {"units": (128, 64, 32), "dropout": 0.4, "lr": 0.003},
    "LSTM": {"units": (32,), "dropout": 0.2, "lr": 0.001},
    "Bi-LSTM": {"units": (64,), "dropout": 0.4, "lr": 0.001},
    "1D-CNN": {"units": (16, 32), "dropout": 0.4, "lr": 0.003},
}


class ANN(nn.Module):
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


class LSTMNet(nn.Module):
    def __init__(self, n_in, units, dropout, bidirectional, emb_dim=16):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_in, emb_dim) * 0.1)    # one embedding per predictor
        self.b = nn.Parameter(torch.zeros(n_in, emb_dim))
        self.lstm = nn.LSTM(emb_dim, units[0], batch_first=True, bidirectional=bidirectional)
        self.drop = nn.Dropout(dropout)
        self.out_dim = units[0] * (2 if bidirectional else 1)

    def forward(self, x):
        tokens = x.unsqueeze(-1) * self.W + self.b                # (batch, predictors, emb_dim)
        _, (h_n, _) = self.lstm(tokens)
        return self.drop(torch.cat(list(h_n), dim=-1))


class CNN1D(nn.Module):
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


class Net(nn.Module):
    """Body (ANN / LSTM / CNN) + one output unit for 'depressed'."""

    def __init__(self, body):
        super().__init__()
        self.body = body
        self.out = nn.Linear(body.out_dim, 1)

    def forward(self, x):
        return self.out(self.body(x)).squeeze(-1)


def make_net(kind, n_in, s):
    if kind == "ANN":
        body = ANN(n_in, s["units"], s["dropout"])
    elif kind in ("LSTM", "Bi-LSTM"):
        body = LSTMNet(n_in, s["units"], s["dropout"], bidirectional=(kind == "Bi-LSTM"))
    else:
        body = CNN1D(n_in, s["units"], s["dropout"])
    return Net(body)


def train_net(kind, s, X_tr, y_tr, X_val, y_val, seed):
    """Train with early stopping: keep the epoch with the best validation AUC."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make_net(kind, X_tr.shape[1], s)
    opt = torch.optim.AdamW(model.parameters(), lr=s["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=10)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((y_tr == 0).sum() / (y_tr == 1).sum(),
                                                           dtype=torch.float32))
    Xt, yt = torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32)
    Xv = torch.tensor(X_val, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    best_auc, best_state, wait = -np.inf, None, 0
    for epoch in range(MAX_EPOCHS):
        model.train()
        order = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), BATCH):
            idx = order[i:i + BATCH]
            if len(idx) < 2:
                continue
            loss = loss_fn(model(Xt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_auc = roc_auc_score(y_val, torch.sigmoid(model(Xv)).numpy())
        sched.step(val_auc)
        if val_auc > best_auc + 1e-4:
            best_auc, best_state, wait = val_auc, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def predict(model, X):
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(X, dtype=torch.float32))).numpy()


def split_and_scale(X, y, seed):
    """Hold out 15% for early stopping; z-score with statistics of the rest."""
    i_tr, i_val = train_test_split(np.arange(len(y)), test_size=0.15, stratify=y, random_state=seed)
    scaler = StandardScaler().fit(X[i_tr])
    return scaler.transform(X[i_tr]), y[i_tr], scaler.transform(X[i_val]), y[i_val], scaler


Xtr, ytr, Xte = X_train.values, y_train.values, X_test.values

for kind, s in deep_settings.items():
    # validation: 5-fold out-of-fold predictions (one network per fold)
    val_prob = np.zeros(len(ytr))
    for f, (i_tr, i_va) in enumerate(folds.split(Xtr, ytr)):
        Xa, ya, Xv, yv, scaler = split_and_scale(Xtr[i_tr], ytr[i_tr], seed=f)
        net = train_net(kind, s, Xa, ya, Xv, yv, seed=f)
        val_prob[i_va] = predict(net, scaler.transform(Xtr[i_va]))
    # final model: average of 5 networks with different seeds
    Xa, ya, Xv, yv, scaler = split_and_scale(Xtr, ytr, seed=SEED)
    nets = [train_net(kind, s, Xa, ya, Xv, yv, seed=SEED + k) for k in range(5)]
    train_prob = np.mean([predict(m, scaler.transform(Xtr)) for m in nets], axis=0)
    test_prob = np.mean([predict(m, scaler.transform(Xte)) for m in nets], axis=0)
    results.append(report_row(kind, val_prob, train_prob, test_prob))
    print(f"{kind:20s} test AUC = {results[-1]['AUC']:.3f}")


# -----------------------------------------------------------------------------
# 9. THE REPORT TABLE
# -----------------------------------------------------------------------------
order = ["SVM", "Random Forest", "AdaBoost", "KNN", "XGBoost", "Bagging", "ANN", "LSTM", "Bi-LSTM",
         "1D-CNN", "Logistic Regression", "Decision Tree"]
table = pd.DataFrame(results).set_index("Model").loc[order].round(4)
print()
print(table.to_string())

table.to_csv(os.path.join(RESULTS_FOLDER, "model_results.csv"))
table.to_excel(os.path.join(RESULTS_FOLDER, "model_results.xlsx"))
print("\nSaved model_results.csv and model_results.xlsx")
try:                                    # in Colab, also download the Excel file
    from google.colab import files
    files.download(os.path.join(RESULTS_FOLDER, "model_results.xlsx"))
except ImportError:
    pass
