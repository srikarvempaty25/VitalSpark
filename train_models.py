import pandas as pd
import numpy as np
import joblib
from collections import Counter

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import IsolationForest
from xgboost import XGBRegressor, XGBClassifier

# =============================
# LOAD DATA
# =============================
LABELLED_PATH = "CT_Tube_Labelled_TimeSeries_Dataset.xlsx"
UNLABELLED_PATH = "CT_Tube_Unlabelled_TimeSeries_Dataset.xlsx"

labelled_df = pd.read_excel(LABELLED_PATH)
unlabelled_df = pd.read_excel(UNLABELLED_PATH)

labelled_df = labelled_df.dropna()
unlabelled_df = unlabelled_df.dropna()

# =============================
# DERIVE TUBE ID FROM TIME RESET
# =============================
labelled_df["Tube_ID"] = (labelled_df["Time_sec"].diff().fillna(0) < 0).cumsum()
unlabelled_df["Tube_ID"] = (unlabelled_df["Time_sec"].diff().fillna(0) < 0).cumsum()

# =============================
# DERIVE RUL PER TUBE
# =============================
labelled_df["RUL"] = (
    labelled_df.groupby("Tube_ID")["Time_sec"]
    .transform("max") - labelled_df["Time_sec"]
)

# =============================
# TARGETS
# =============================
TARGET_RUL = "RUL"
TARGET_FAILURE = "Failure_Label"

# =============================
# FEATURE SELECTION
# =============================
LEAKAGE_COLS = [
    "Time_sec",
    "Tube_ID",
    "NVA",
    TARGET_RUL,
    TARGET_FAILURE
]

feature_cols = [
    c for c in labelled_df.columns
    if c not in LEAKAGE_COLS
]

X = labelled_df[feature_cols]
y_rul = labelled_df[TARGET_RUL]
y_failure = labelled_df[TARGET_FAILURE]

# =============================
# LABEL ENCODING
# =============================
le = LabelEncoder()
y_failure_enc = le.fit_transform(y_failure)

# =============================
# SCALING
# =============================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_unlabelled_scaled = scaler.transform(
    unlabelled_df[feature_cols]
)

# =============================
# ANOMALY DETECTOR
# =============================
anomaly_model = IsolationForest(
    n_estimators=200,
    contamination=0.05,
    random_state=42
)
anomaly_model.fit(X_unlabelled_scaled)

# =============================
# RUL / HEALTH REGRESSOR
# =============================
rul_model = XGBRegressor(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    random_state=42
)
rul_model.fit(X_scaled, y_rul)

# =============================
# FAILURE MODE CLASSIFIER
# =============================
failure_model = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    eval_metric="mlogloss",
    random_state=42
)
failure_model.fit(X_scaled, y_failure_enc)

# =============================
# SAVE ARTIFACTS
# =============================
joblib.dump(anomaly_model, "anomaly_model.joblib")
joblib.dump(rul_model, "rul_model.joblib")
joblib.dump(failure_model, "failure_model.joblib")
joblib.dump(scaler, "scaler.joblib")
joblib.dump(le, "label_encoder.joblib")
joblib.dump(feature_cols, "feature_columns.joblib")

print("✅ Tube-aware models trained successfully")
print("Features used:", feature_cols)
print("Number of tubes (labelled):", labelled_df["Tube_ID"].nunique())
