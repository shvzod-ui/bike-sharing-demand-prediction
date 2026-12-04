import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from src.pipeline import load_dataset, clean_and_engineer

st.set_page_config(page_title="Data Exploration", layout="wide")
st.title("1. Data Exploration")

@st.cache_data
def get_data():
    return clean_and_engineer(load_dataset())

try:
    df, cleaning = get_data()
except Exception as exc:
    st.error(f"Dataset unavailable: {exc}")
    st.stop()

st.subheader("Dataset overview")
st.write(f"After basic cleaning, the dataset contains **{len(df):,} rows** and **{df.shape[1]} columns**.")
col1, col2, col3 = st.columns(3)
col1.metric("Start date", df.dteday.min().strftime("%d %b %Y"))
col2.metric("End date", df.dteday.max().strftime("%d %b %Y"))
col3.metric("Average rentals per hour", f"{df.cnt.mean():.1f}")
with st.expander("Cleaning summary"):
    st.json(cleaning)
st.subheader("Column types and missing values")
profile = df.dtypes.astype(str).to_frame("data_type")
profile["missing_values"] = df.isna().sum()
st.dataframe(profile, use_container_width=True)
st.subheader("Summary statistics")
st.dataframe(df.describe().T, use_container_width=True)

left, right = st.columns(2)
with left:
    st.subheader("Hourly rental distribution")
    fig, ax = plt.subplots()
    ax.hist(df.cnt, bins=35)
    ax.set_xlabel("Hourly rentals")
    ax.set_ylabel("Number of hours")
    st.pyplot(fig)
    plt.close(fig)
with right:
    st.subheader("Average rentals by hour")
    hourly = df.groupby("hr", as_index=False).cnt.mean()
    fig, ax = plt.subplots()
    ax.plot(hourly.hr, hourly.cnt, marker="o")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Average rentals")
    st.pyplot(fig)
    plt.close(fig)

st.subheader("Correlation matrix")
num = df[["temp", "atemp", "hum", "windspeed", "cnt"]]
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(num.corr(method="pearson"), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
st.pyplot(fig)
plt.close(fig)

st.subheader("Average rentals by weather situation")
weather = df.groupby("weathersit", as_index=False).cnt.mean()
st.bar_chart(weather.set_index("weathersit"))
st.caption("The correlation matrix is descriptive. It does not prove that one variable causes rental demand to change.")
