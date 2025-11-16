from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd

# Initialize Flask app
app = Flask(__name__)

# Load your main dataset (used only for city names)
df = pd.read_csv(r"D:\MinorProject-1\aqipr\data\city_day.csv")

# Extract unique city names
cities = sorted(df['City'].unique())

# Load trained model, scaler, and feature columns
model = joblib.load("best_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_cols = joblib.load("feature_cols.pkl")

def get_aqi_category(aqi):
    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Satisfactory"
    elif aqi <= 200:
        return "Moderate"
    elif aqi <= 300:
        return "Poor"
    elif aqi <= 400:
        return "Very Poor"
    else:
        return "Severe"


@app.route('/')
def home():
    # Pass the list of cities to HTML template
    return render_template('index.html', cities=cities)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Collect numeric inputs from form
        PM25 = float(request.form['PM25'])
        PM10 = float(request.form['PM10'])
        NO = float(request.form['NO'])
        NO2 = float(request.form['NO2'])
        NOx = float(request.form['NOx'])
        NH3 = float(request.form['NH3'])
        CO = float(request.form['CO'])
        SO2 = float(request.form['SO2'])
        O3 = float(request.form['O3'])
        Benzene = float(request.form['Benzene'])
        Toluene = float(request.form['Toluene'])
        Xylene = float(request.form['Xylene'])

        city = request.form['City']

        # Prepare input data
        input_data = np.zeros(len(feature_cols))
        input_df = pd.DataFrame([input_data], columns=feature_cols)

        # Fill numeric values
        input_df['PM2.5'] = PM25
        input_df['PM10'] = PM10
        input_df['NO'] = NO
        input_df['NO2'] = NO2
        input_df['NOx'] = NOx
        input_df['NH3'] = NH3
        input_df['CO'] = CO
        input_df['SO2'] = SO2
        input_df['O3'] = O3
        input_df['Benzene'] = Benzene
        input_df['Toluene'] = Toluene
        input_df['Xylene'] = Xylene

        # One-hot encode the selected city
        city_col = f"City_{city}"
        if city_col in input_df.columns:
            input_df[city_col] = 1

        # Scale numeric features
        num_cols = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 
                    'SO2', 'O3', 'Benzene', 'Toluene', 'Xylene']
        input_df[num_cols] = scaler.transform(input_df[num_cols])

        # Predict AQI
        prediction = model.predict(input_df)[0]
        prediction = round(prediction, 2)
        
        aqi_category = get_aqi_category(prediction)

        return render_template('index.html', prediction_text=f"Predicted AQI: {prediction} ({aqi_category})", cities=cities)

    except Exception as e:
        return render_template('index.html', prediction_text=f"Error: {str(e)}", cities=cities)

if __name__ == "__main__":
    app.run(debug=False, use_reloader=False)
