"""River water quality classifier app (SYNTHETIC data)."""

import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "src"))

from rules import classify, worst_parameters

FEATURES = ["bod", "dissolved_oxygen", "ph", "nitrates"]
LABELS = {
    "bod": "BOD (mg/L)",
    "dissolved_oxygen": "Dissolved oxygen (mg/L)",
    "ph": "pH",
    "nitrates": "Nitrates (mg/L)",
}


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models" / "model.joblib")


@st.cache_data
def load_data():
    return pd.read_csv(ROOT / "data" / "river_water_quality.csv")


st.set_page_config(page_title="River Water Quality")
st.title("River Water Quality Classifier")
st.warning("Synthetic data only. These are not real findings about any river.")

predict_tab, explore_tab, about_tab = st.tabs(["Predict", "Explore", "About"])

with predict_tab:
    bod = st.number_input(LABELS["bod"], 0.5, 80.0, 4.0)
    do = st.number_input(LABELS["dissolved_oxygen"], 0.0, 12.0, 6.5)
    ph = st.number_input(LABELS["ph"], 4.5, 10.5, 7.5)
    nitrates = st.number_input(LABELS["nitrates"], 0.0, 100.0, 8.0)

    if st.button("Predict", type="primary"):
        reading = pd.DataFrame([[bod, do, ph, nitrates]], columns=FEATURES)
        prediction = load_model().predict(reading)[0]
        st.subheader(f"Model prediction: {prediction}")
        st.write(f"Rule-based class: **{classify(bod, do, ph, nitrates)}**")

        worst = worst_parameters(bod, do, ph, nitrates)
        if worst:
            st.write("Worst parameters (by the rules): **" + ", ".join(worst) + "**")
        else:
            st.write("No parameter exceeds the Good limits.")

with explore_tab:
    data = load_data()
    river = st.selectbox("River", sorted(data["river"].unique()))
    stations = sorted(data.loc[data["river"] == river, "station"].unique())
    station = st.selectbox("Station", stations)
    selected = data[(data["river"] == river) & (data["station"] == station)].sort_values("year")
    by_year = selected.set_index(selected["year"].astype(str))

    for column in FEATURES:
        st.write(f"**{LABELS[column]} by year**")
        st.line_chart(by_year[column])

    st.dataframe(selected[["year", *FEATURES, "quality_class"]], hide_index=True)

with about_tab:
    st.markdown(
        """
**Method.** A Random Forest model uses BOD, dissolved oxygen, pH and nitrates.
It was tested on stations it had not seen during training.

**Results on synthetic test data (macro F1).** Random Forest 0.904,
Logistic Regression 0.845, rule baseline 0.924.

**Limitations.**
- The data is synthetic. River names are labels only.
- The classes are a simplified scheme for this project, not an official CPCB classification.
- The labels come from the rules, so the rule baseline has an advantage.
        """
    )