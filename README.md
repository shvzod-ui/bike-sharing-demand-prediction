# Hourly Bike Sharing Demand Prediction

**Module:** Machine Learning and Data Analytics (6COSC017C-n)

## Project overview

This project examines how accurately hourly bike rental demand can be estimated from weather and calendar information. It is a supervised regression task. The target variable, `cnt`, records the total number of rentals in an hour.

The analysis uses the hourly Bike Sharing dataset from the UCI Machine Learning Repository. The original file contains 17,379 observations and 17 columns, covering 2011 and 2012.

## Dataset

- **Source:** [UCI Machine Learning Repository — Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset)
- **Data file:** `data/hour.csv`
- **Period:** 2011–2012
- **Target:** `cnt` (total hourly rentals)
- **Dataset licence:** [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)

The variables `casual` and `registered` are excluded from model predictors because their sum equals `cnt`. Including either would expose information that directly determines the target. The record identifier and raw date are also excluded from the model inputs.

## Methodology

The project follows an end-to-end machine learning workflow:

1. Exploratory data analysis using descriptive statistics and visualisations of rental demand, hourly patterns, weather measurements and variable relationships.
2. Data validation, including checks for missing values, duplicate rows, invalid values and potential outliers.
3. Feature engineering using sine and cosine transformations to represent the cyclical nature of hour, month and weekday.
4. Chronological train/test split, with 80% of observations used for training and the later 20% held out for final evaluation.
5. Model development using Linear Regression, Random Forest Regression and Gradient Boosting Regression.
6. Time-series cross-validation and hyperparameter tuning on the training period.
7. Model comparison using mean absolute error (MAE), root mean squared error (RMSE) and R-squared.

The data preparation review identified 505 target observations outside the IQR fences. These observations were reviewed and retained rather than automatically removed, because high-demand periods are valid observations for the prediction task.

## Model results

All three models were evaluated on the same chronological hold-out test set. Hyperparameter selection was based on time-ordered cross-validation within the training period.

| Model | Validation RMSE | Test MAE | Test RMSE | Test R-squared |
|---|---:|---:|---:|---:|
| Linear Regression | 136.328 | 120.709 | 164.405 | 0.444 |
| Random Forest | **81.376** | **50.897** | **76.381** | **0.880** |
| Gradient Boosting | 93.983 | 66.992 | 95.881 | 0.811 |

Random Forest achieved the lowest training-period validation RMSE and was selected as the final model. Its test R-squared of 0.880 indicates that it explains approximately 88% of the variation in hourly rentals in the held-out period. Its test MAE was approximately 51 rentals per hour.

## Application

The project includes a multi-page Streamlit application. Its pages present the dataset, data preparation process, regression model comparison and an interactive hourly-demand estimate based on selected calendar and weather conditions.

## Project contents

- `MLDA_CW1.ipynb` — executed Jupyter notebook containing the analysis and outputs.
- `MLDA_CW1_Report_18301.docx` — coursework report.
- `app.py` and `pages/` — Streamlit application and its pages.
- `src/pipeline.py` — shared data preparation, feature engineering, training and evaluation functions.
- `train_model.py` — model training script.
- `data/hour.csv` — hourly UCI dataset.
- `models/` — compressed saved model artefact used by the demand predictor.
- `outputs/` — analysis figures, model metrics and tuning summaries.
- `tests/` — automated tests for the modelling pipeline.
- `requirements.txt` and `requirements-notebook.txt` — Python dependencies.
- `Dockerfile` — container configuration.
- `LICENSE` — licence for the project code. The dataset retains its original CC BY 4.0 licence.

## References

Fanaee-T, H. (2013) *Bike Sharing*. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894.

Fanaee-T, H. and Gama, J. (2013) 'Event labeling combining ensemble detectors and background knowledge', *Progress in Artificial Intelligence*, 2, pp. 113–127. https://doi.org/10.1007/s13748-013-0040-3.
