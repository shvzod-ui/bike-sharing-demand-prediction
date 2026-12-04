import streamlit as st
from src.pipeline import load_dataset, clean_and_engineer, split_data, FEATURES, TARGET

st.set_page_config(page_title="Data Preparation", layout="wide")
st.title("2. Data Preparation")

@st.cache_data
def get_data():
    raw = load_dataset()
    cleaned, report = clean_and_engineer(raw)
    return raw, cleaned, report

try:
    raw, df, report = get_data()
except Exception as exc:
    st.error(f"Dataset unavailable: {exc}")
    st.stop()

st.subheader("Cleaning checks")
st.json(report)
st.write("The pipeline removes duplicate rows, parses the date, checks required values and removes impossible hour, month, weekday, weather and negative-target values.")
st.subheader("Missing values")
missing = raw.isna().sum().to_frame("missing_count")
missing["missing_percent"] = (missing.missing_count / len(raw) * 100).round(2)
st.dataframe(missing, use_container_width=True)
st.write("The official UCI description reports no missing values. The modelling pipeline still uses median imputation for numeric fields and most-frequent imputation for categorical fields as a safe, reproducible fallback.")
st.subheader("Feature engineering")
st.write("Hour, month and weekday repeat in cycles. Sine and cosine features represent this wrap-around: for example, 23:00 is close to 00:00 rather than far away from it.")
st.code("hour_sin = sin(2π × hour / 24)\nhour_cos = cos(2π × hour / 24)", language="python")
st.write("The target is `cnt` (total rentals). The columns `casual` and `registered` are excluded because their sum equals `cnt`, which would reveal the answer to the model.")
st.subheader("Model input features")
st.dataframe({"Feature": FEATURES, "Role": ["Categorical" if f in ["season", "yr", "holiday", "workingday", "weathersit"] else "Numeric" for f in FEATURES]})
st.subheader("Chronological train/test split")
ratio = st.slider("Share of observations reserved for testing", min_value=10, max_value=40, value=20, step=5)
X_train, X_test, y_train, y_test, train_df, test_df = split_data(df, ratio / 100)
a, b = st.columns(2)
a.metric("Training observations", f"{len(X_train):,}")
b.metric("Test observations", f"{len(X_test):,}")
st.write(f"Training period: {train_df.dteday.min().date()} to {train_df.dteday.max().date()}")
st.write(f"Test period: {test_df.dteday.min().date()} to {test_df.dteday.max().date()}")
st.caption("The chronological split tests the model on later observations. This is more realistic than randomly mixing past and future rows for a time-ordered demand problem.")
