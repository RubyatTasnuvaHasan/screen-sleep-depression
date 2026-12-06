"""Load, validate, merge and feature-engineer the screen-time / mental-health data."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (BDI_CUTOFF, BDI_ITEMS, BDI_TOTAL, ITEMS_CSV, SCREEN_ITEMS, SEED,
                    SLEEP_ITEMS, SUMMARY_CSV, TARGET, TEST_SIZE)


def load_raw() -> pd.DataFrame:
    """Merge the summary file with the item-level file on subject_id."""
    summary = pd.read_csv(SUMMARY_CSV)
    items = pd.read_csv(ITEMS_CSV)
    df = summary.merge(items, on="subject_id", how="inner", validate="one_to_one")
    assert len(df) == len(summary) == len(items), "subject_id mismatch between files"
    return df


def validate(df: pd.DataFrame) -> dict:
    """Integrity checks that motivate design decisions in the paper.

    Returns a dictionary of facts that are written to results/tables/data_checks.json.
    """
    checks = {
        "n_rows": int(len(df)),
        "n_missing_values": int(df.isna().sum().sum()),
        "n_duplicate_ids": int(df["subject_id"].duplicated().sum()),
        # The 21 BDI items sum exactly to the BDI total -> they are the outcome,
        # not predictors. Using them would be target leakage.
        "bdi_items_sum_equals_total": bool((df[BDI_ITEMS].sum(axis=1) == df[BDI_TOTAL]).all()),
        "depressed_equals_bdi_ge_14": bool(((df[BDI_TOTAL] >= BDI_CUTOFF).astype(int)
                                            == df[TARGET]).all()),
        # Composite indices are item means (confirms how they were constructed)
        "corr_screen_index_vs_item_mean": float(np.corrcoef(
            df["screen_time_index"], df[SCREEN_ITEMS].mean(axis=1))[0, 1]),
        "corr_sleep_index_vs_item_mean": float(np.corrcoef(
            df["sleep_quality_index"], df[SLEEP_ITEMS].mean(axis=1))[0, 1]),
        "prevalence_depressed": float(df[TARGET].mean()),
        "n_boys": int((df["sex"] == "Boy").sum()),
        "n_girls": int((df["sex"] == "Girl").sum()),
        "n_negative_social_jetlag": int((df["social_jetlag_hours"] < 0).sum()),
    }
    # Cronbach's alpha for the three multi-item scales
    for name, cols in {"alpha_screen": SCREEN_ITEMS, "alpha_sleep_quality": SLEEP_ITEMS,
                       "alpha_bdi": BDI_ITEMS}.items():
        checks[name] = cronbach_alpha(df[cols])
    return checks


def cronbach_alpha(items: pd.DataFrame) -> float:
    k = items.shape[1]
    item_var = items.var(axis=0, ddof=1).sum()
    total_var = items.sum(axis=1).var(ddof=1)
    return float(k / (k - 1) * (1 - item_var / total_var))


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add interpretable, theory-driven features.

    Thresholds follow sleep-medicine conventions for adolescents (8-10 h
    recommended) and the chronobiology literature (social jetlag > 2 h).
    """
    df = df.copy()
    df["is_girl"] = (df["sex"] == "Girl").astype(int)
    df["screen_weekend_minus_weekday"] = df["screen_weekend_1to6"] - df["screen_weekday_1to6"]
    df["short_sleep"] = (df["avg_sleep_hours"] < 8).astype(int)
    df["late_chronotype"] = (df["midsleep_weekend_hours"]
                             >= df["midsleep_weekend_hours"].quantile(0.75)).astype(int)
    df["high_social_jetlag"] = (df["social_jetlag_hours"] > 2).astype(int)
    z = lambda s: (s - s.mean()) / s.std()
    df["screen_x_sleep_quality"] = z(df["screen_time_index"]) * z(df["sleep_quality_index"])
    # BDI severity bands (BDI-II manual): minimal / mild / moderate / severe
    df["bdi_severity"] = pd.cut(df[BDI_TOTAL], bins=[-1, 13, 19, 28, 63],
                                labels=["Minimal", "Mild", "Moderate", "Severe"])
    df["screen_level"] = df["screen_time_index"].round().clip(1, 6).astype(int)
    return df


def load_data() -> pd.DataFrame:
    return engineer_features(load_raw())


def train_test(df: pd.DataFrame, features, target: str = TARGET):
    """Single stratified hold-out split shared by every model (same test rows)."""
    idx_train, idx_test = train_test_split(df.index, test_size=TEST_SIZE,
                                           stratify=df[target], random_state=SEED)
    return (df.loc[idx_train, features], df.loc[idx_test, features],
            df.loc[idx_train, target], df.loc[idx_test, target])


if __name__ == "__main__":
    data = load_data()
    print(data.shape)
    for k, v in validate(data).items():
        print(f"{k:35s} {v}")
