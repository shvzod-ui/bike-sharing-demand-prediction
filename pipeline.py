"""Reproducible Bike Sharing machine-learning pipeline for MLDA CW1."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import requests
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

UCI_ARCHIVE_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
UCI_PAGE_URL = "https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset"
TARGET = "cnt"
CATEGORICAL_FEATURES = ["season", "yr", "holiday", "workingday", "weathersit"]
NUMERIC_FEATURES = [
    "temp", "atemp", "hum", "windspeed",
    "hour_sin", "hour_cos", "month_sin", "month_cos",
    "weekday_sin", "weekday_cos",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def load_dataset(data_path: str | Path | None = None) -> pd.DataFrame:
    """Load hour.csv from a local path, otherwise download the official UCI archive."""
    if data_path is not None and Path(data_path).exists():
        df = pd.read_csv(data_path)
    elif Path("data/hour.csv").exists():
        df = pd.read_csv("data/hour.csv")
    else:
        response = requests.get(UCI_ARCHIVE_URL, timeout=60)
        response.raise_for_status()
        try:
            with ZipFile(BytesIO(response.content)) as archive:
                with archive.open("hour.csv") as csv_file:
                    df = pd.read_csv(csv_file)
        except Exception as exc:
            raise RuntimeError("The official UCI download was received but hour.csv could not be read. Download the UCI archive manually and place hour.csv in data/.") from exc
        Path("data").mkdir(exist_ok=True)
        df.to_csv("data/hour.csv", index=False)
    required_cols = {"dteday", "hr", "mnth", "weekday", "cnt", "temp", "atemp", "hum", "windspeed", "season", "yr", "holiday", "workingday", "weathersit"}
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(f"The CSV is not the expected UCI hourly file. Missing columns: {sorted(missing)}")
    return df


def clean_and_engineer(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean records and add cyclical calendar features without using target leakage."""
    df = raw_df.copy()
    original_rows = len(df)
    duplicate_rows = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()

    required = {"dteday", "hr", "mnth", "weekday", "cnt"}
    missing_columns = required.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    df["dteday"] = pd.to_datetime(df["dteday"], errors="coerce")
    df["hr"] = pd.to_numeric(df["hr"], errors="coerce")
    df["mnth"] = pd.to_numeric(df["mnth"], errors="coerce")
    df["weekday"] = pd.to_numeric(df["weekday"], errors="coerce")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

    before_validity = len(df)
    df = df.dropna(subset=["dteday", "hr", "mnth", "weekday", TARGET]).copy()
    # Remove impossible values using the definitions in the UCI data dictionary.
    valid = (
        df[TARGET].ge(0)
        & df["hr"].between(0, 23)
        & df["mnth"].between(1, 12)
        & df["weekday"].between(0, 6)
    )
    if "weathersit" in df:
        valid &= pd.to_numeric(df["weathersit"], errors="coerce").between(1, 4)
    df = df.loc[valid].copy()

    # Identify target outliers for reporting. Do not automatically delete them:
    # genuine demand peaks are important observations for this forecasting task.
    q1, q3 = df[TARGET].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    target_iqr_outliers = int(((df[TARGET] < lower_fence) | (df[TARGET] > upper_fence)).sum())

    # Time-of-day, month and weekday are cyclical, so sine/cosine terms preserve wrap-around.
    df["hour_sin"] = np.sin(2 * np.pi * df["hr"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hr"] / 24)
    df["month_sin"] = np.sin(2 * np.pi * (df["mnth"] - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (df["mnth"] - 1) / 12)
    df["weekday_sin"] = np.sin(2 * np.pi * df["weekday"] / 7)
    df["weekday_cos"] = np.cos(2 * np.pi * df["weekday"] / 7)

    df = df.sort_values(["dteday", "hr"]).reset_index(drop=True)
    report = {
        "original_rows": int(original_rows),
        "duplicate_rows_removed": int(duplicate_rows),
        "rows_removed_invalid_or_missing_key_fields": int(before_validity - len(df)),
        "rows_after_cleaning": int(len(df)),
        "missing_cells_after_cleaning": int(df.isna().sum().sum()),
        "target_iqr_lower_fence": float(lower_fence),
        "target_iqr_upper_fence": float(upper_fence),
        "target_iqr_outliers_reviewed_not_automatically_removed": target_iqr_outliers,
    }
    return df, report


def split_data(df: pd.DataFrame, test_fraction: float = 0.20):
    """Chronological hold-out split; newest records are reserved for final testing."""
    if not 0.10 <= test_fraction <= 0.40:
        raise ValueError("test_fraction must be between 0.10 and 0.40")
    split_at = int(len(df) * (1 - test_fraction))
    train_df = df.iloc[:split_at].copy()
    test_df = df.iloc[split_at:].copy()
    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]
    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]
    return X_train, X_test, y_train, y_test, train_df, test_df


def build_preprocessor(numeric_scaling: bool = True):
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if numeric_scaling:
        numeric_steps.append(("scaler", StandardScaler()))
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    numeric_pipe = Pipeline(numeric_steps)
    return ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC_FEATURES),
        ("categorical", categorical_pipe, CATEGORICAL_FEATURES),
    ], remainder="drop")


def train_and_evaluate(df: pd.DataFrame, test_fraction: float = 0.20,
                       numeric_scaling: bool = True, tune: bool = True):
    """Train three regression models; tune tree ensembles only on the training period."""
    X_train, X_test, y_train, y_test, train_df, test_df = split_data(df, test_fraction)
    cv = TimeSeriesSplit(n_splits=3)
    results = {}
    fitted = {}

    # Linear regression is a simple, interpretable baseline.
    linear = Pipeline([
        ("preprocess", build_preprocessor(numeric_scaling)),
        ("model", LinearRegression()),
    ])
    linear_cv_scores = -cross_val_score(
        linear, X_train, y_train, scoring="neg_root_mean_squared_error",
        cv=cv, n_jobs=-1
    )
    linear_cv_rmse = float(np.mean(linear_cv_scores))
    linear.fit(X_train, y_train)
    fitted["Linear Regression"] = linear

    rf_pipe = Pipeline([
        ("preprocess", build_preprocessor(numeric_scaling)),
        ("model", RandomForestRegressor(random_state=42, n_jobs=1)),
    ])
    if tune:
        rf_search = GridSearchCV(
            rf_pipe,
            {
                "model__n_estimators": [100, 150],
                "model__max_depth": [None, 18],
                "model__min_samples_leaf": [1, 3],
            },
            scoring="neg_root_mean_squared_error",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        rf_search.fit(X_train, y_train)
        rf = rf_search.best_estimator_
        rf_best = rf_search.best_params_
        rf_cv_rmse = float(-rf_search.best_score_)
    else:
        rf_cv_scores = -cross_val_score(
            rf_pipe, X_train, y_train, scoring="neg_root_mean_squared_error",
            cv=cv, n_jobs=-1
        )
        rf_cv_rmse = float(np.mean(rf_cv_scores))
        rf = rf_pipe.fit(X_train, y_train)
        rf_best = {}
    fitted["Random Forest"] = rf

    gb_pipe = Pipeline([
        ("preprocess", build_preprocessor(numeric_scaling)),
        ("model", GradientBoostingRegressor(random_state=42)),
    ])
    if tune:
        gb_search = GridSearchCV(
            gb_pipe,
            {
                "model__n_estimators": [100, 150],
                "model__learning_rate": [0.05, 0.10],
                "model__max_depth": [2, 3],
            },
            scoring="neg_root_mean_squared_error",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        gb_search.fit(X_train, y_train)
        gb = gb_search.best_estimator_
        gb_best = gb_search.best_params_
        gb_cv_rmse = float(-gb_search.best_score_)
    else:
        gb_cv_scores = -cross_val_score(
            gb_pipe, X_train, y_train, scoring="neg_root_mean_squared_error",
            cv=cv, n_jobs=-1
        )
        gb_cv_rmse = float(np.mean(gb_cv_scores))
        gb = gb_pipe.fit(X_train, y_train)
        gb_best = {}
    fitted["Gradient Boosting"] = gb

    predictions = {}
    validation_scores = {
        "Linear Regression": linear_cv_rmse,
        "Random Forest": rf_cv_rmse,
        "Gradient Boosting": gb_cv_rmse,
    }
    for name, model in fitted.items():
        pred = np.maximum(0, model.predict(X_test))
        predictions[name] = pred
        results[name] = {
            "Validation_RMSE": validation_scores[name],
            "MAE": float(mean_absolute_error(y_test, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
            "R2": float(r2_score(y_test, pred)),
        }
    tuning = {
        "Linear Regression": {"validation_RMSE": linear_cv_rmse},
        "Random Forest": {"best_params": rf_best, "validation_RMSE": rf_cv_rmse},
        "Gradient Boosting": {"best_params": gb_best, "validation_RMSE": gb_cv_rmse},
    }
    # Select the model using training-period validation only, not the held-out test set.
    selected_model = min(validation_scores, key=validation_scores.get)
    metrics = pd.DataFrame(results).T.sort_values("Validation_RMSE")
    return {
        "metrics": metrics,
        "selected_model": selected_model,
        "models": fitted,
        "predictions": predictions,
        "y_test": y_test,
        "test_df": test_df,
        "train_df": train_df,
        "tuning": tuning,
    }
