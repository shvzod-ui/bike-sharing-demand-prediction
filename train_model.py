"""Train the selected model and save a pickle artefact for Streamlit inference."""
from pathlib import Path
import json
import pickle
import lzma
from src.pipeline import load_dataset, clean_and_engineer, train_and_evaluate, FEATURES, TARGET

Path("models").mkdir(exist_ok=True)
Path("outputs").mkdir(exist_ok=True)
raw = load_dataset()
df, cleaning = clean_and_engineer(raw)
result = train_and_evaluate(df, test_fraction=0.20, numeric_scaling=True, tune=True)
name = result["selected_model"]
bundle = {
    "model_name": name,
    "model": result["models"][name],
    "features": FEATURES,
    "target": TARGET,
    "test_metrics": result["metrics"].loc[name].to_dict(),
}
with lzma.open("models/bike_demand_model.pkl.xz", "wb", preset=0) as f:
    pickle.dump(bundle, f)
summary = {
    "raw_shape": list(raw.shape),
    "clean_shape": list(df.shape),
    "cleaning": cleaning,
    "selected_model": name,
    "metrics": result["metrics"].to_dict(orient="index"),
    "tuning": result["tuning"],
}
with open("outputs/results_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, default=str)
print("Selected model:", name)
print(result["metrics"].round(3))
print("Saved models/bike_demand_model.pkl.xz and outputs/results_summary.json")
