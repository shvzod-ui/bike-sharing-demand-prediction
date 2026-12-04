import streamlit as st
import pandas as pd
import pickle
import lzma
from pathlib import Path
from src.pipeline import load_dataset, clean_and_engineer, train_and_evaluate

st.set_page_config(page_title="Demand Predictor", layout="wide")
st.title("4. Demand Predictor")
st.write("Enter weather and calendar conditions to estimate the number of bike rentals in one hour.")

@st.cache_data
def get_data():
    return clean_and_engineer(load_dataset())[0]

@st.cache_resource
def get_best_model():
    compressed_path = Path("models/bike_demand_model.pkl.xz")
    artifact_path = Path("models/bike_demand_model.pkl")
    if compressed_path.exists():
        with lzma.open(compressed_path, "rb") as model_file:
            bundle = pickle.load(model_file)
        return bundle["model_name"], bundle["model"], "compressed saved model artifact"
    if artifact_path.exists():
        with artifact_path.open("rb") as model_file:
            bundle = pickle.load(model_file)
        return bundle["model_name"], bundle["model"], "saved model artifact"
    # Fallback keeps the app usable before the artifact has been exported.
    df = get_data()
    result = train_and_evaluate(df, test_fraction=0.20, numeric_scaling=True, tune=True)
    best_name = result["selected_model"]
    return best_name, result["models"][best_name], "trained in the application"

col1, col2 = st.columns(2)
with col1:
    season = st.selectbox("Season", [1, 2, 3, 4], format_func=lambda x: {1:"Winter",2:"Spring",3:"Summer",4:"Autumn"}[x])
    year = st.selectbox("Year", [0, 1], format_func=lambda x: "2011" if x == 0 else "2012")
    month = st.slider("Month", 1, 12, 6)
    hour = st.slider("Hour", 0, 23, 8)
    weekday = st.selectbox("Day of week", list(range(7)))
with col2:
    holiday = st.selectbox("Holiday", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
    workingday = st.selectbox("Working day", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
    weather = st.selectbox("Weather situation", [1, 2, 3, 4], format_func=lambda x: {1:"Clear / partly cloudy",2:"Mist / cloudy",3:"Light rain or snow",4:"Heavy rain / snow"}[x])
    temp = st.slider("Normalised temperature", 0.0, 1.0, 0.50)
    atemp = st.slider("Normalised feels-like temperature", 0.0, 1.0, 0.50)
    humidity = st.slider("Normalised humidity", 0.0, 1.0, 0.50)
    wind = st.slider("Normalised wind speed", 0.0, 1.0, 0.20)

if st.button("Estimate hourly rentals", type="primary"):
    with st.spinner("Preparing the model..."):
        try:
            name, model, model_source = get_best_model()
            x = pd.DataFrame([{
                "season": season, "yr": year, "holiday": holiday,
                "workingday": workingday, "weathersit": weather,
                "temp": temp, "atemp": atemp, "hum": humidity,
                "windspeed": wind,
                "hour_sin": __import__("math").sin(2 * __import__("math").pi * hour / 24),
                "hour_cos": __import__("math").cos(2 * __import__("math").pi * hour / 24),
                "month_sin": __import__("math").sin(2 * __import__("math").pi * (month - 1) / 12),
                "month_cos": __import__("math").cos(2 * __import__("math").pi * (month - 1) / 12),
                "weekday_sin": __import__("math").sin(2 * __import__("math").pi * weekday / 7),
                "weekday_cos": __import__("math").cos(2 * __import__("math").pi * weekday / 7),
            }])
            prediction = max(0, float(model.predict(x)[0]))
            st.metric("Estimated rentals in this hour", f"{prediction:.0f} bikes")
            st.caption(f"Prediction produced by {name} ({model_source}). This is an estimate, not a guarantee of actual demand.")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
