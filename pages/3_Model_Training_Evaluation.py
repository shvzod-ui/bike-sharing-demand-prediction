import streamlit as st
import matplotlib.pyplot as plt
from src.pipeline import load_dataset, clean_and_engineer, train_and_evaluate

st.set_page_config(page_title="Model Training and Evaluation", layout="wide")
st.title("3. Model Training and Evaluation")

@st.cache_data
def get_data():
    return clean_and_engineer(load_dataset())[0]

@st.cache_resource
def fit_models(test_fraction, scaling):
    data = get_data()
    return train_and_evaluate(data, test_fraction=test_fraction, numeric_scaling=scaling, tune=True)

ratio = st.slider("Test-set size (%)", 10, 40, 20, 5)
scaling = st.checkbox("Standardise numeric features", value=True)
if st.button("Train and compare the three models", type="primary"):
    with st.spinner("Training and tuning models. This can take a few minutes..."):
        try:
            result = fit_models(ratio / 100, scaling)
            st.session_state["model_result"] = result
        except Exception as exc:
            st.error(f"Model training failed: {exc}")

if "model_result" in st.session_state:
    result = st.session_state["model_result"]
    st.subheader("Held-out test results")
    st.dataframe(result["metrics"].round(3), use_container_width=True)
    best = result["selected_model"]
    st.success(f"Selected by training-period validation RMSE: {best}")
    st.write("MAE is the average absolute prediction error. RMSE penalises larger errors more strongly. R² measures the share of variation explained by the model relative to predicting the test-set mean.")
    st.subheader("Tuning results")
    st.json(result["tuning"])
    st.subheader("Actual versus predicted rentals")
    fig, ax = plt.subplots()
    y_true = result["y_test"].to_numpy()
    for name, pred in result["predictions"].items():
        ax.scatter(y_true, pred, alpha=0.18, s=10, label=name)
    ax.set_xlabel("Actual rentals")
    ax.set_ylabel("Predicted rentals")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)
    st.subheader("Test-set residuals for the best model")
    pred = result["predictions"][best]
    residuals = y_true - pred
    fig, ax = plt.subplots()
    ax.hist(residuals, bins=35)
    ax.set_xlabel("Actual minus predicted rentals")
    ax.set_ylabel("Number of hours")
    st.pyplot(fig)
    plt.close(fig)
    st.caption("All reported metrics are calculated on the held-out chronological test period. Hyperparameter selection uses training-period time-series cross-validation.")
else:
    st.info("Choose the settings and press the training button to calculate metrics.")
