import numpy as np
import pandas as pd
from src.pipeline import clean_and_engineer, FEATURES, TARGET, train_and_evaluate


def synthetic_hourly_data(n=180):
    rng = np.random.default_rng(42)
    dates = pd.date_range('2011-01-01', periods=n, freq='h')
    hour = dates.hour
    temp = rng.uniform(0.1, 0.9, n)
    return pd.DataFrame({
        'instant': np.arange(1, n + 1),
        'dteday': dates.strftime('%Y-%m-%d'),
        'season': ((dates.month % 12) // 3 + 1).astype(int),
        'yr': np.zeros(n, dtype=int),
        'mnth': dates.month,
        'hr': hour,
        'holiday': np.zeros(n, dtype=int),
        'weekday': dates.dayofweek,
        'workingday': (dates.dayofweek < 5).astype(int),
        'weathersit': rng.integers(1, 4, n),
        'temp': temp,
        'atemp': np.clip(temp + rng.normal(0, .05, n), 0, 1),
        'hum': rng.uniform(.2, .9, n),
        'windspeed': rng.uniform(0, .7, n),
        'casual': np.zeros(n, dtype=int),
        'registered': np.zeros(n, dtype=int),
        'cnt': np.maximum(0, (100 + 70 * np.sin(2*np.pi*hour/24) + 80*temp + rng.normal(0, 10, n))).astype(int),
    })


def test_features_exclude_leakage_columns():
    assert 'casual' not in FEATURES
    assert 'registered' not in FEATURES
    assert TARGET == 'cnt'


def test_pipeline_trains_three_regressors():
    cleaned, report = clean_and_engineer(synthetic_hourly_data())
    result = train_and_evaluate(cleaned, test_fraction=.2, numeric_scaling=True, tune=False)
    assert set(result['models']) == {'Linear Regression', 'Random Forest', 'Gradient Boosting'}
    assert set(['MAE', 'RMSE', 'R2', 'Validation_RMSE']).issubset(result['metrics'].columns)
    assert len(result['y_test']) > 0
