import streamlit as st
from src.pipeline import load_dataset, clean_and_engineer

st.set_page_config(
    page_title="Bike Sharing ML Dashboard",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.set_option("client.showSidebarNavigation", True)

@st.cache_data(show_spinner="Loading the UCI dataset...")
def get_data():
    raw = load_dataset()
    return clean_and_engineer(raw)

st.title("Bike Sharing Demand: Machine Learning Dashboard")
st.write("This application explores hourly bike rentals and compares three regression models using weather and calendar information.")
try:
    df, cleaning = get_data()
    a, b, c = st.columns(3)
    a.metric("Hourly observations", f"{len(df):,}")
    b.metric("Features used", "15")
    c.metric("Duplicate records removed", f"{cleaning['duplicate_rows_removed']:,}")
    st.subheader("Project question")
    st.write("How accurately can hourly bike rental demand be estimated from calendar and weather conditions?")
    st.info("Use the pages in the left sidebar to explore the data, review preparation choices, compare models and test a prediction.")
    st.caption("Dataset: Fanaee-T (2013), UCI Machine Learning Repository. The model excludes casual and registered counts because they add up to the target (cnt).")
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.write("Check your internet connection or place the official UCI hour.csv file in the data/ folder.")
