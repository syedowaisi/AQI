import streamlit as st
import pandas as pd
import pickle
import numpy as np
import joblib
# ----------------------------
# Load model
# ----------------------------
# Replace 'aqi_model.pkl' with your trained model filename
model_path = "environmental_monitoring/notebook/data/best_tuned_model.pkl"
model = joblib.load(model_path)
# model = pickle.load(open('environmental_monitoring/notebook/data/best_tuned_model.pkl', 'rb'))

st.set_page_config(page_title="AQI Prediction App", layout="centered")
st.title("🌫️ Air Quality Index (AQI) Prediction App")
st.write("Enter the pollution parameters to predict the AQI and its category.")

# ----------------------------
# User Input Section
# ----------------------------
col1, col2 = st.columns(2)
with col1:
    pm25 = st.number_input("PM2.5", min_value=0.0, step=0.1)
    pm10 = st.number_input("PM10", min_value=0.0, step=0.1)
    no = st.number_input("NO", min_value=0.0, step=0.1)
    no2 = st.number_input("NO2", min_value=0.0, step=0.1)
    nox = st.number_input("NOx", min_value=0.0, step=0.1)
with col2:
    nh3 = st.number_input("NH3", min_value=0.0, step=0.1)
    co = st.number_input("CO", min_value=0.0, step=0.1)
    so2 = st.number_input("SO2", min_value=0.0, step=0.1)
    o3 = st.number_input("O3", min_value=0.0, step=0.1)
    benzene = st.number_input("Benzene", min_value=0.0, step=0.01)
    toluene = st.number_input("Toluene", min_value=0.0, step=0.01)
    xylene = st.number_input("Xylene", min_value=0.0, step=0.01)

# ----------------------------
# Predict Button
# ----------------------------
if st.button("🔍 Predict AQI"):
    try:
        features = np.array([[pm25, pm10, no, no2, nox, nh3, co, so2, o3, benzene, toluene, xylene]])
        predicted_aqi = model.predict(features)[0]

        # ----------------------------
        # AQI Category Logic
        # ----------------------------
        def get_aqi_category(aqi):
            if aqi <= 50:
                return "Good 😊", "green"
            elif aqi <= 100:
                return "Satisfactory 🙂", "lightgreen"
            elif aqi <= 200:
                return "Moderate 😐", "yellow"
            elif aqi <= 300:
                return "Poor 😷", "orange"
            elif aqi <= 400:
                return "Very Poor 🤢", "red"
            else:
                return "Severe ☠️", "darkred"

        category, color = get_aqi_category(predicted_aqi)

        # ----------------------------
        # Display Result
        # ----------------------------
        st.subheader("Predicted AQI:")
        st.markdown(f"<h2 style='color:{color}'>{predicted_aqi:.2f} ({category})</h2>", unsafe_allow_html=True)

    except Exception as e:
        st.error(f"⚠️ Error: {e}")
