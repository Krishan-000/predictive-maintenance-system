import streamlit as st
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "models" / "model.pkl")
scaler = joblib.load(BASE_DIR / "models" / "scaler.pkl")

st.title("⚙️ Predictive Maintenance System")

st.caption(
    "Machine Failure Prediction using Machine Learning"
)
st.sidebar.header("Project Information")

st.sidebar.write("""
Model Used:
- Random Forest

Dataset:
- AI4I Predictive Maintenance Dataset

Purpose:
- Predict machine failures before breakdown.
""")

st.subheader("Quick Test Profiles")

if "sample" not in st.session_state:

    st.session_state.sample = {
        "type": 0,
        "air_temp": 298,
        "process_temp": 308,
        "rpm": 1500,
        "torque": 40,
        "wear": 50
    }

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("🟢 Healthy Machine"):

        st.session_state.sample = {
            "type": 0,
            "air_temp": 298,
            "process_temp": 308,
            "rpm": 1500,
            "torque": 40,
            "wear": 50
        }

with col2:
    if st.button("🟡 Warning Machine"):

        st.session_state.sample = {
            "type": 1,
            "air_temp": 305,
            "process_temp": 315,
            "rpm": 1800,
            "torque": 55,
            "wear": 180
        }

with col3:
    if st.button("🔴 High Risk Machine"):

        st.session_state.sample = {
            "type": 2,
            "air_temp": 320,
            "process_temp": 330,
            "rpm": 2500,
            "torque": 75,
            "wear": 250
        }

st.subheader("Machine Parameters")

machine_type = st.selectbox(
    "Machine Type",
    [0,1,2],
    index=st.session_state.sample["type"]
)

air_temp = st.number_input(
    "Air Temperature",
    value=float(st.session_state.sample["air_temp"])
)

process_temp = st.number_input(
    "Process Temperature",
    value=float(st.session_state.sample["process_temp"])
)

rpm = st.number_input(
    "Rotational Speed",
    value=float(st.session_state.sample["rpm"])
)

torque = st.number_input(
    "Torque",
    value=float(st.session_state.sample["torque"])
)

tool_wear = st.number_input(
    "Tool Wear",
    value=float(st.session_state.sample["wear"])
)

if st.button("Predict"):

    data = np.array([
        [
            machine_type,
            air_temp,
            process_temp,
            rpm,
            torque,
            tool_wear
        ]
    ])

    data = scaler.transform(data)

    prediction = model.predict(data)

    probability = model.predict_proba(data)[0][1]

    st.metric(
        "Failure Probability",
        f"{probability*100:.2f}%"
    )

    if probability < 0.30:

        st.success(
            "🟢 Low Risk Machine"
        )

    elif probability < 0.70:

        st.warning(
            "🟡 Medium Risk Machine"
        )

    else:

        st.error(
            "🔴 High Risk Machine"
        )

    if probability > 0.70:

        st.subheader(
            "Maintenance Recommendations"
        )

        st.write(
            "• Inspect machine bearings"
        )

        st.write(
            "• Check lubrication system"
        )

        st.write(
            "• Verify motor alignment"
        )

        st.write(
            "• Schedule preventive maintenance"
        )

st.markdown("---")

st.caption(
    "Predictive Maintenance System | Final Year Project"
)