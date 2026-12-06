# =============================================================================
# Decision Tree: predicting adolescent depression from screen time and sleep
# CINF 528 - Rubyat Tasnuva Hasan
#
# Steps: 1) load data  2) clean  3) preprocess  4) split
#        5) train the decision tree  6) calculate the metrics of the report table
#
# Run:  python decision_tree_demo.py
# =============================================================================

import os

import pandas as pd
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.tree import DecisionTreeClassifier

# Folder that contains the two CSV files (data/raw next to this script)
DATA_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw")


# -----------------------------------------------------------------------------
# 1. LOAD THE DATA
# -----------------------------------------------------------------------------
summary = pd.read_csv(os.path.join(DATA_FOLDER, "screen_time_mental_health.csv"))
items = pd.read_csv(os.path.join(DATA_FOLDER, "bdi_and_screen_items.csv"))

# Both files have one row per student, linked by subject_id
df = pd.merge(summary, items, on="subject_id")
print("Rows and columns after merging:", df.shape)


# -----------------------------------------------------------------------------
# 2. CLEANING
# -----------------------------------------------------------------------------
print("Missing values:", df.isnull().sum().sum())
print("Duplicate students:", df.duplicated(subset="subject_id").sum())

df = df.dropna()                                  # remove rows with missing values (there are none)
df = df.drop_duplicates(subset="subject_id")      # remove repeated students (there are none)
print("Rows after cleaning:", len(df))


# -----------------------------------------------------------------------------
# 3. PREPROCESSING
# -----------------------------------------------------------------------------
# Convert sex from text to a number: Girl = 1, Boy = 0
df["is_girl"] = (df["sex"] == "Girl").astype(int)

# Five extra features built from the existing columns
df["screen_weekend_minus_weekday"] = df["screen_weekend_1to6"] - df["screen_weekday_1to6"]
df["short_sleep"] = (df["avg_sleep_hours"] < 8).astype(int)                 # less than 8 hours
df["late_chronotype"] = (df["midsleep_weekend_hours"]
                         >= df["midsleep_weekend_hours"].quantile(0.75)).astype(int)
df["high_social_jetlag"] = (df["social_jetlag_hours"] > 2).astype(int)      # more than 2 hours

screen_z = (df["screen_time_index"] - df["screen_time_index"].mean()) / df["screen_time_index"].std()
sleep_z = (df["sleep_quality_index"] - df["sleep_quality_index"].mean()) / df["sleep_quality_index"].std()
df["screen_x_sleep_quality"] = screen_z * sleep_z

# Input features (X) and target (y).
# The 21 BDI questionnaire items are NOT used: they add up to the depression score,
# so using them would be cheating (data leakage).
features = [
    "screen_normal_day_1to6", "screen_weekday_1to6", "screen_weekend_1to6",
    "sqi_fall_asleep_1to6", "sqi_repeated_awake_1to6", "sqi_disturbed_1to6", "sqi_early_awake_1to6",
    "avg_sleep_hours", "midsleep_weekend_hours", "social_jetlag_hours", "is_girl",
    "screen_weekend_minus_weekday", "short_sleep", "late_chronotype", "high_social_jetlag",
    "screen_x_sleep_quality",
]
X = df[features]
y = df["depressed"]          # 1 = depressed (BDI score 14 or more), 0 = not depressed

print("Class balance:")
print(y.value_counts())      # imbalanced: about 16% depressed

# Note: a decision tree does not need feature scaling (min-max or z-score),
# because it only compares each feature with a split value.


# -----------------------------------------------------------------------------
# 4. TRAIN / TEST SPLIT  (80% train, 20% test, same class balance in both)
# -----------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
print("Training rows:", len(X_train), "| Test rows:", len(X_test))


# -----------------------------------------------------------------------------
# 5. DECISION TREE
# -----------------------------------------------------------------------------
# These settings were chosen by hyper-parameter tuning in the full project.
# class_weight="balanced" gives the smaller "depressed" class more weight.
model = DecisionTreeClassifier(criterion="entropy", max_depth=5, min_samples_leaf=98,
                               class_weight="balanced", random_state=42)

# Validation: 5-fold cross-validation on the training data.
# Each student gets a prediction from a tree that did NOT see them during training.
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
val_prob = cross_val_predict(model, X_train, y_train, cv=folds, method="predict_proba")[:, 1]

# Decision threshold: the probability cut-off that best balances
# sensitivity and specificity on the validation predictions (Youden's J).
fpr, tpr, thresholds = roc_curve(y_train, val_prob)
best = (tpr - fpr).argmax()
threshold = thresholds[best]
print("Decision threshold:", round(threshold, 3))

# Train the final tree on all training data
model.fit(X_train, y_train)

train_prob = model.predict_proba(X_train)[:, 1]
test_prob = model.predict_proba(X_test)[:, 1]

# Turn probabilities into class labels (0 or 1) using the threshold
train_pred = (train_prob >= threshold).astype(int)
val_pred = (val_prob >= threshold).astype(int)
test_pred = (test_prob >= threshold).astype(int)


# -----------------------------------------------------------------------------
# 6. METRICS (the columns of the report table)
# -----------------------------------------------------------------------------
results = {
    "Model": "Decision Tree",
    "Train_accuracy": accuracy_score(y_train, train_pred),
    "Val_accuracy": accuracy_score(y_train, val_pred),
    "Test_accuracy": accuracy_score(y_test, test_pred),
    "F1_score": f1_score(y_test, test_pred),
    "Kappa": cohen_kappa_score(y_test, test_pred),
    "Recall": recall_score(y_test, test_pred),
    "Precision": precision_score(y_test, test_pred),
    "AUC": roc_auc_score(y_test, test_prob),
}

table = pd.DataFrame([results]).round(4)
print()
print(table.to_string(index=False))
