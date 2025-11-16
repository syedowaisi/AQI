import streamlit as st
import pandas as pd
import joblib

# ----------------------------.py
# Load model and features
# ----------------------------
model = joblib.load("best_tuned_model.pkl")
feature_cols = joblib.load("feature_cols.pkl")

st.title("🌆 City Air Quality Index (AQI) Prediction App")

st.write("Enter the pollutant levels and select the city to predict the AQI value.")


# Input Fields

input_data = {}

numeric_features = [
    'PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3',
    'CO', 'SO2', 'O3', 'Benzene', 'Toluene', 'Xylene', 'AQI_Bucket'
]

for feature in numeric_features:
    input_data[feature] = st.number_input(f"{feature}", min_value=0.0, max_value=1000.0, value=0.0)

# City selection
cities = [
    'Aizawl', 'Amaravati', 'Amritsar', 'Bengaluru', 'Bhopal', 'Brajrajnagar',
    'Chandigarh', 'Chennai', 'Coimbatore', 'Delhi', 'Ernakulam', 'Gurugram',
    'Guwahati', 'Hyderabad', 'Jaipur', 'Jorapokhar', 'Kochi', 'Kolkata',
    'Lucknow', 'Mumbai', 'Patna', 'Shillong', 'Talcher',
    'Thiruvananthapuram', 'Visakhapatnam'
]

selected_city = st.selectbox("Select City", cities)

# One-hot encode cities
for city in cities:
    input_data[f"City_{city}"] = 1.0 if city == selected_city else 0.0


# Prepare DataFrame

input_df = pd.DataFrame([input_data])

missing_cols = set(feature_cols) - set(input_df.columns)
for col in missing_cols:
    input_df[col] = 0.0

input_df = input_df[feature_cols]


# Prediction

if st.button("🔮 Predict AQI"):
    prediction = model.predict(input_df)[0]
    st.success(f"Predicted AQI: {prediction:.2f}")

    # Categorize AQI based on standard ranges
    if prediction <= 50:
        category = "Good 😊"
        color = "green"
    elif prediction <= 100:
        category = "Satisfactory 🙂"
        color = "yellow"
    elif prediction <= 200:
        category = "Moderate 😐"
        color = "orange"
    elif prediction <= 300:
        category = "Poor 😷"
        color = "red"
    elif prediction <= 400:
        category = "Very Poor 🤢"
        color = "purple"
    else:
        category = "Severe ☠️"
        color = "black"

    st.markdown(f"### AQI Category: <span style='color:{color}'>{category}</span>", unsafe_allow_html=True)
