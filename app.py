import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(page_title="AQI Predictor", page_icon="🌫️", layout="centered")

# ---------- Load model artifacts ----------
@st.cache_resource
def load_artifacts():
    base = os.path.dirname(__file__)
    reg_model = joblib.load(os.path.join(base, "aqi_model.pkl"))
    imputer = joblib.load(os.path.join(base, "aqi_imputer.pkl"))
    scaler = joblib.load(os.path.join(base, "aqi_scaler.pkl"))

    clf_model, label_encoder = None, None
    clf_path = os.path.join(base, "aqi_classifier.pkl")
    le_path = os.path.join(base, "aqi_label_encoder.pkl")
    if os.path.exists(clf_path) and os.path.exists(le_path):
        clf_model = joblib.load(clf_path)
        label_encoder = joblib.load(le_path)

    return reg_model, imputer, scaler, clf_model, label_encoder


reg_model, imputer, scaler, clf_model, label_encoder = load_artifacts()

POLLUTANT_COLS = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3",
                   "Benzene", "Toluene", "Xylene"]
# Only keep columns the imputer was actually fit on
POLLUTANT_COLS = [c for c in POLLUTANT_COLS if c in imputer.feature_names_in_] \
    if hasattr(imputer, "feature_names_in_") else POLLUTANT_COLS

REG_MODEL_NAME = type(reg_model).__name__
CLF_MODEL_NAME = type(clf_model).__name__ if clf_model is not None else None

# Rough AQI category color map (based on Indian CPCB AQI buckets)
AQI_COLORS = {
    "Good": "#4CAF50",
    "Satisfactory": "#8BC34A",
    "Moderate": "#FFC107",
    "Poor": "#FF9800",
    "Very Poor": "#F44336",
    "Severe": "#7B1FA2",
}


def category_from_value(aqi_value: float) -> str:
    """Fallback: derive a category from the numeric AQI using standard CPCB breakpoints."""
    if aqi_value <= 50:
        return "Good"
    elif aqi_value <= 100:
        return "Satisfactory"
    elif aqi_value <= 200:
        return "Moderate"
    elif aqi_value <= 300:
        return "Poor"
    elif aqi_value <= 400:
        return "Very Poor"
    else:
        return "Severe"


def predict(pollutant_values: dict):
    row = pd.DataFrame([{c: pollutant_values.get(c, np.nan) for c in POLLUTANT_COLS}])
    row_imputed = pd.DataFrame(imputer.transform(row), columns=POLLUTANT_COLS)

    # Regression prediction
    if REG_MODEL_NAME == "LinearRegression":
        reg_input = scaler.transform(row_imputed)
    else:
        reg_input = row_imputed
    aqi_value = float(reg_model.predict(reg_input)[0])

    # Classification prediction (if available), else fall back to rule-based bucket
    if clf_model is not None:
        if CLF_MODEL_NAME == "LogisticRegression":
            clf_input = scaler.transform(row_imputed)
        else:
            clf_input = row_imputed
        pred_idx = clf_model.predict(clf_input)[0]
        category = label_encoder.inverse_transform([pred_idx])[0]
    else:
        category = category_from_value(aqi_value)

    return aqi_value, category


# ---------- UI ----------
st.title("🌫️ AQI Predictor")
st.caption("Predicts Air Quality Index from pollutant concentrations, trained on the "
           "Air Quality Data in India dataset.")

with st.sidebar:
    st.header("About")
    st.write(
        f"**Regression model:** {REG_MODEL_NAME}\n\n"
        f"**Classification model:** {CLF_MODEL_NAME or 'Rule-based fallback'}\n\n"
        "Enter pollutant readings (µg/m³ for particulates, mg/m³ for CO) and get "
        "a predicted AQI value and category."
    )
    st.divider()
    st.write("Built for hackathon demo purposes. Not for real-world air quality decisions.")

st.subheader("Enter pollutant readings")
st.write("Leave a field at 0 if you don't have that reading — it'll be imputed.")

# Sensible default/example values so the demo works out of the box
defaults = {
    "PM2.5": 80.0, "PM10": 120.0, "NO": 10.0, "NO2": 30.0, "NOx": 35.0,
    "NH3": 15.0, "CO": 1.0, "SO2": 12.0, "O3": 25.0,
    "Benzene": 2.0, "Toluene": 5.0, "Xylene": 1.0,
}

col1, col2 = st.columns(2)
values = {}
for i, c in enumerate(POLLUTANT_COLS):
    target_col = col1 if i % 2 == 0 else col2
    values[c] = target_col.number_input(
        c, min_value=0.0, value=float(defaults.get(c, 0.0)), step=0.5
    )

if st.button("Predict AQI", type="primary", use_container_width=True):
    aqi_value, category = predict(values)
    color = AQI_COLORS.get(category, "#888888")

    st.divider()
    m1, m2 = st.columns(2)
    m1.metric("Predicted AQI", f"{aqi_value:.1f}")
    m2.markdown(
        f"<div style='padding:0.6rem 1rem;border-radius:8px;background:{color}22;"
        f"border:1px solid {color};text-align:center;font-weight:600;color:{color};'>"
        f"{category}</div>",
        unsafe_allow_html=True,
    )

st.divider()
st.caption("Model trained on historical Indian city AQI data (2015–2020). "
           "Predictions are illustrative and should not be used for real air quality decisions.")
