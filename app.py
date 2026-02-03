import streamlit as st
import pandas as pd
import joblib
from collections import Counter

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="CT Tube Predictive Maintenance",
    layout="wide"
)

# ============================================================
# LOAD MODELS & ARTIFACTS
# ============================================================
anomaly_model = joblib.load("anomaly_model.joblib")
rul_model = joblib.load("rul_model.joblib")
failure_model = joblib.load("failure_model.joblib")
scaler = joblib.load("scaler.joblib")
le = joblib.load("label_encoder.joblib")
feature_cols = joblib.load("feature_columns.joblib")

# ============================================================
# HEADER
# ============================================================
st.title("🛠️ CT Tube Predictive Maintenance Dashboard")

st.markdown("""
This dashboard analyzes **individual CT tube lifecycles** detected automatically
from operational data.

⚠️ **Important interpretation note**  
Lifecycle position is inferred from **sensor behavior and accumulated operational stress**,  
**not from wall-clock time (seconds, hours, or days).**

The system provides:
- 📉 **Lifecycle progression estimation**
- 🚨 **Operational anomaly detection**
- 🧩 **Dominant failure risk patterns**
- 🚦 **Maintenance urgency recommendations**
""")

# ============================================================
# FILE UPLOAD
# ============================================================
uploaded_file = st.file_uploader(
    "Upload CT Tube Sensor Dataset (Excel)",
    type=["xlsx"]
)

if not uploaded_file:
    st.stop()

# ============================================================
# LOAD & CLEAN DATA
# ============================================================
df = pd.read_excel(uploaded_file)
df = df.dropna().copy()

# ============================================================
# DERIVE TUBE LIFECYCLES
# Each reset in Time_sec → new tube lifecycle
# ============================================================
df["Tube_ID"] = (df["Time_sec"].diff().fillna(0) < 0).cumsum()

# ============================================================
# TUBE SELECTION
# ============================================================
st.subheader("🔍 Select CT Tube Lifecycle")

tube_ids = df["Tube_ID"].unique()
selected_tube = st.selectbox(
    "CT Tube Lifecycle",
    tube_ids
)

tube_df = df[df["Tube_ID"] == selected_tube].copy()

# ============================================================
# FEATURE PREPARATION
# ============================================================
X = tube_df[[c for c in feature_cols if c in tube_df.columns]]
X_scaled = scaler.transform(X)

# ============================================================
# ANOMALY DETECTION (PER SNAPSHOT)
# ============================================================
tube_df["Anomaly_Score"] = anomaly_model.decision_function(X_scaled)
tube_df["Is_Anomaly"] = anomaly_model.predict(X_scaled) == -1

# ============================================================
# LIFECYCLE / RELATIVE RUL ESTIMATION
# ============================================================
tube_df["Lifecycle_Remaining"] = rul_model.predict(X_scaled)

# ============================================================
# FAILURE RISK AGGREGATION (PER TUBE)
# Only consider late-life or anomalous behavior
# ============================================================
max_lifecycle_index = tube_df["Time_sec"].max()

risky_mask = (
    (tube_df["Is_Anomaly"]) |
    (tube_df["Time_sec"] > 0.7 * max_lifecycle_index)
)

if risky_mask.sum() > 0:
    failure_preds = failure_model.predict(X_scaled[risky_mask])
    dominant_failure = Counter(failure_preds).most_common(1)[0][0]
    failure_mode = le.inverse_transform([dominant_failure])[0]
else:
    failure_mode = "No Dominant Failure Pattern"

# ============================================================
# MAINTENANCE URGENCY LOGIC
# ============================================================
latest_rul = tube_df["Lifecycle_Remaining"].iloc[-1]

if tube_df["Is_Anomaly"].any() and latest_rul < 0.2 * max_lifecycle_index:
    urgency = "🔴 CRITICAL"
elif tube_df["Is_Anomaly"].any():
    urgency = "🟠 MONITOR CLOSELY"
else:
    urgency = "🟢 ROUTINE OPERATION"

# ============================================================
# SUMMARY METRICS
# ============================================================
st.subheader(f"📌 Tube #{selected_tube} — Lifecycle Summary")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Operational Anomalies Detected",
        "YES 🚨" if tube_df["Is_Anomaly"].any() else "NO ✅",
        help=(
            "Indicates whether the tube exhibited statistically unusual operating "
            "behavior at any point in its lifecycle."
        )
    )

with col2:
    st.metric(
        "Remaining Lifecycle (Relative)",
        f"{latest_rul:.0f}",
        help=(
            "Relative position in the operational lifecycle inferred from sensor patterns. "
            "Lower values indicate proximity to end-of-life. "
            "This value has no physical time unit."
        )
    )

with col3:
    st.metric(
        "Dominant Failure Risk Pattern",
        failure_mode,
        help=(
            "Failure outcome most commonly associated with similar lifecycle trajectories. "
            "This represents a risk tendency, not a confirmed fault."
        )
    )

# ============================================================
# MAINTENANCE URGENCY DISPLAY
# ============================================================
st.subheader("🚦 Maintenance Urgency")

if urgency.startswith("🔴"):
    st.error(
        "Immediate maintenance recommended. "
        "This tube is late in its lifecycle and has shown abnormal operational behavior."
    )
elif urgency.startswith("🟠"):
    st.warning(
        "Monitor closely. Degradation indicators are present, but failure is not imminent."
    )
else:
    st.success(
        "Routine operation. Tube behavior is consistent with expected lifecycle patterns."
    )

# ============================================================
# PLOTS
# ============================================================
st.subheader("📉 Lifecycle Progression Trend")

st.caption(
    "Shows progression through the operational lifecycle under cumulative stress. "
    "Downward trends are expected as the tube ages."
)

st.line_chart(
    tube_df.set_index("Time_sec")["Lifecycle_Remaining"]
)

st.subheader("🚨 Operational Anomaly Score")

st.caption(
    "Measures how unusual operating behavior is compared to historical norms. "
    "Short-term fluctuations are normal."
)

st.line_chart(
    tube_df.set_index("Time_sec")["Anomaly_Score"]
)

# ============================================================
# LATEST SENSOR SNAPSHOT
# ============================================================
st.subheader("📊 Latest Sensor Snapshot")

st.caption(
    "Most recent operating parameters for the selected tube lifecycle."
)

st.dataframe(
    tube_df[feature_cols].tail(1),
    use_container_width=True
)
