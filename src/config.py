"""Project-wide configuration: paths, random seeds, feature groups and plot style."""
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
SUMMARY_CSV = DATA_RAW / "screen_time_mental_health.csv"
ITEMS_CSV = DATA_RAW / "bdi_and_screen_items.csv"

RESULTS = ROOT / "results"
FIG_DIR = RESULTS / "figures"
TAB_DIR = RESULTS / "tables"
PRED_DIR = RESULTS / "predictions"
MODEL_DIR = RESULTS / "models"

for _d in (FIG_DIR, TAB_DIR, PRED_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
N_BOOTSTRAP = 2000

# ---------------------------------------------------------------------------
# Variables
# ---------------------------------------------------------------------------
TARGET = "depressed"          # BDI total >= 14 (clinically relevant symptoms)
BDI_TOTAL = "bdi_total"
BDI_CUTOFF = 14
BDI_ITEMS = [f"bdi_item_{i:02d}" for i in range(1, 22)]

SCREEN_ITEMS = ["screen_normal_day_1to6", "screen_weekday_1to6", "screen_weekend_1to6"]
SLEEP_ITEMS = ["sqi_fall_asleep_1to6", "sqi_repeated_awake_1to6",
               "sqi_disturbed_1to6", "sqi_early_awake_1to6"]

# Composite exposure / mediator variables (from the summary file)
SCREEN_VARS = ["screen_time_index", "est_leisure_screen_hours"]
SLEEP_VARS = ["sleep_quality_index", "avg_sleep_hours",
              "midsleep_weekend_hours", "social_jetlag_hours"]

# Variables used for the lifestyle-phenotype clustering (no outcome, no sex)
CLUSTER_VARS = ["screen_time_index", "sleep_quality_index", "avg_sleep_hours",
                "midsleep_weekend_hours", "social_jetlag_hours"]

# Engineered features (built in data_loader.engineer_features)
ENGINEERED = ["screen_weekend_minus_weekday", "short_sleep", "late_chronotype",
              "high_social_jetlag", "screen_x_sleep_quality"]

# Predictor sets for the ablation study (RQ4). The BDI items are never used as
# predictors because they sum exactly to the outcome (target leakage).
FEATURE_SETS = {
    "Sex only": ["is_girl"],
    "Screen only": SCREEN_ITEMS + ["screen_time_index"],
    "Sleep only": SLEEP_ITEMS + ["avg_sleep_hours", "midsleep_weekend_hours",
                                "social_jetlag_hours"],
    "Screen + Sleep": SCREEN_ITEMS + SLEEP_ITEMS + ["avg_sleep_hours",
                                                    "midsleep_weekend_hours",
                                                    "social_jetlag_hours"],
    "Screen + Sleep + Sex": SCREEN_ITEMS + SLEEP_ITEMS + ["avg_sleep_hours",
                                                          "midsleep_weekend_hours",
                                                          "social_jetlag_hours",
                                                          "is_girl"],
}
FULL_FEATURES = FEATURE_SETS["Screen + Sleep + Sex"] + ENGINEERED

PRETTY = {
    "screen_time_index": "Screen-time index",
    "est_leisure_screen_hours": "Leisure screen hours",
    "sleep_quality_index": "Poor sleep-quality index",
    "avg_sleep_hours": "Sleep duration (h)",
    "midsleep_weekend_hours": "Weekend mid-sleep (chronotype)",
    "social_jetlag_hours": "Social jetlag (h)",
    "screen_normal_day_1to6": "Screen: normal day",
    "screen_weekday_1to6": "Screen: weekday",
    "screen_weekend_1to6": "Screen: weekend",
    "sqi_fall_asleep_1to6": "Difficulty falling asleep",
    "sqi_repeated_awake_1to6": "Repeated awakenings",
    "sqi_disturbed_1to6": "Disturbed sleep",
    "sqi_early_awake_1to6": "Early awakening",
    "is_girl": "Sex (girl)",
    "screen_weekend_minus_weekday": "Weekend - weekday screen",
    "short_sleep": "Short sleep (<8 h)",
    "late_chronotype": "Late chronotype (top 25%)",
    "high_social_jetlag": "Social jetlag > 2 h",
    "screen_x_sleep_quality": "Screen x poor sleep quality",
    "bdi_total": "BDI total",
    "depressed": "Depressed (BDI>=14)",
}

# Beck Depression Inventory item content (standard BDI symptom labels)
BDI_LABELS = {
    "bdi_item_01": "Sadness", "bdi_item_02": "Pessimism", "bdi_item_03": "Past failure",
    "bdi_item_04": "Loss of pleasure", "bdi_item_05": "Guilt", "bdi_item_06": "Punishment",
    "bdi_item_07": "Self-dislike", "bdi_item_08": "Self-criticism",
    "bdi_item_09": "Suicidal thoughts", "bdi_item_10": "Crying", "bdi_item_11": "Agitation",
    "bdi_item_12": "Loss of interest", "bdi_item_13": "Indecisiveness",
    "bdi_item_14": "Worthlessness", "bdi_item_15": "Loss of energy",
    "bdi_item_16": "Sleep changes", "bdi_item_17": "Irritability",
    "bdi_item_18": "Appetite changes", "bdi_item_19": "Concentration",
    "bdi_item_20": "Fatigue", "bdi_item_21": "Loss of libido",
}

# ---------------------------------------------------------------------------
# Plot style (colour-blind-validated categorical palette; light mode for print)
# ---------------------------------------------------------------------------
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
           "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEX_COLORS = {"Boy": PALETTE[0], "Girl": PALETTE[1]}
DEP_COLORS = {0: "#898781", 1: PALETTE[7]}
SEQ_CMAP_HEX = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIV_CMAP_HEX = ["#184f95", "#3987e5", "#9ec5f4", "#f0efec", "#f2a7a6", "#e34948", "#a32a2a"]
INK = {"primary": "#0b0b0b", "secondary": "#52514e", "muted": "#898781",
       "grid": "#e1e0d9", "axis": "#c3c2b7", "surface": "#fcfcfb"}
