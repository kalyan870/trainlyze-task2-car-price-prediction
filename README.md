# Trainlyze Task 2 — Project 1: Car Price Prediction

An educational used-car resale price regression project. It compares ordinary Linear Regression with Lasso Regression using the CarDekho vehicle dataset. It is a learning example; its predictions are not a market appraisal or guaranteed offer.

## Model workflow

```mermaid
flowchart LR
  D[CarDekho vehicle data] --> C[Remove exact duplicate rows]
  C --> S[Stratified 80/20 split by price quantiles]
  S --> P[Fold-local imputation, scaling, and one-hot encoding]
  P --> L[Linear Regression]
  P --> A[Five-fold CV selects Lasso alpha]
  L --> E[Held-out R², MAE, RMSE, residual plots]
  A --> E
  A --> M[Export fitted pipeline and prediction helper]
```

## Visual results

The charts below are generated from the executed notebook and saved evaluation outputs.

### Price distribution

![Car price distribution from the Trainlyze dataset](results/eda_price_distribution.png)

### Held-out predictions

![Predicted versus actual car prices and residuals](results/predicted_vs_actual_and_residuals.png)

## Assignment requirements covered

- Inspect and explore the car dataset, including missing values, duplicate listings, categories, and feature correlations.
- Encode categorical features and scale numeric features inside a Scikit-learn preprocessing pipeline.
- Split the data into training and test sets (80/20), with price-quantile stratification for a more representative small test split.
- Train Linear Regression and tune Lasso regularization using five-fold cross-validation on training data only.
- Compare training and held-out test performance with R², MAE, and RMSE; examine residual variance and plots.
- Provide a reusable raw-input prediction function and a Joblib-exported fitted pipeline.
- Include the executed notebook, a dataset sample, evaluation charts, metrics, and this README.

## Dataset

The raw file is `data/raw/car_data.csv`, the 301-row CarDekho `car data.csv` dataset. The source dataset lists car name, year, selling price, present price, kilometers driven, fuel, seller type, transmission, and owner count. The source is the [Vehicle Dataset from CarDekho on Kaggle](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho); the file used here is a public mirror of the tutorial dataset ([reference video](https://www.youtube.com/watch?v=BkR5UTfudUE)). Prices are represented in lakh INR in this dataset.

The raw CSV is kept unchanged. EDA found two exact duplicate rows; training removes those exact duplicates from its working copy, leaving 299 rows. No other row is removed. `data/sample/car_data_sample.csv` is a deterministic 30-row subset drawn from that duplicate-cleaned working copy.

## Project layout

```text
data/raw/car_data.csv
data/sample/car_data_sample.csv
notebooks/car_price_prediction.ipynb
src/preprocessing.py
src/train.py
src/evaluate.py
src/predict.py
models/car_price_pipeline.joblib
models/car_price_model_comparison.joblib
results/evaluation_metrics.json
results/training_summary.json
results/test_predictions.csv
results/*.png
docs/Trainlyze_Task_2_Project_1_Car_Price_Report.pdf
docs/Trainlyze_Task_2_Project_1_Car_Price_Report.docx
requirements.txt
README.md
```

## Run locally

Use Python 3.10 or newer. From the repository root, create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Train both models and save the selected pipeline:

```bash
python -m src.train
```

Generate evaluation metrics and charts:

```bash
python -m src.evaluate
```

Open and run the notebook from the repository root:

```bash
jupyter notebook notebooks/car_price_prediction.ipynb
```

Run input-validation checks:

```bash
python -m unittest discover -s tests -v
```

## Model and evaluation choices

`Selling_Price` is the target. Inputs are `Car_Name`, `Year`, `Present_Price`, `Kms_Driven`, `Fuel_Type`, `Seller_Type`, `Transmission`, and `Owner`. Numeric imputation/scaling and categorical imputation/one-hot encoding are fitted inside each pipeline and each CV fold, preventing preprocessing leakage. One-hot encoding drops a reference category to reduce exact dummy-variable collinearity and ignores categories not seen during training.

The fixed random seed is 42. A stratified 80/20 split uses quantile bins of the continuous target. Lasso alpha is selected from the documented grid by mean absolute error across five shuffled folds on training data. The final selected model is the one with lower training-only CV MAE; the held-out test set is not used for model selection. The raw target scale is retained so metrics and predictions are in dataset price units (lakh INR).

See `results/evaluation_metrics.json` for the executed scores. The dataset is small and includes many car names with few examples, so the metrics are an educational split-specific estimate and should not be treated as a guaranteed market price.

### Executed evaluation (seed 42)

| Model | Training R² | Test R² | Test MAE | Test RMSE | Training-fold CV MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear Regression | 0.9585 | -0.9076 | 3.3185 | 5.3513 | 3.0890 |
| Lasso (alpha 0.01) | 0.9270 | 0.7885 | 1.1723 | 1.7819 | 1.2158 |

All error metrics use the dataset's lakh INR units. Linear Regression's negative held-out R² indicates that this fit did not generalize well to this split; the comparison and limitation are retained rather than hidden.

## Predict one car

```python
from src.predict import predict_price

car = {
    "Car_Name": "ritz",
    "Year": 2014,
    "Present_Price": 5.59,
    "Kms_Driven": 27000,
    "Fuel_Type": "Petrol",
    "Seller_Type": "Dealer",
    "Transmission": "Manual",
    "Owner": 0,
}
price_lakh = predict_price(car, "models/car_price_pipeline.joblib")
print(f"Estimated price: ₹{price_lakh:.2f} lakh")
```

## Submission

The Task 2 brief asks for a public GitHub repository with an executed notebook, dataset sample, evaluation charts, README, and `requirements.txt`, followed by submission of the public repository URL through the official Week 2 form. The public repository is available for that submission.

The submission report is available as [PDF](docs/Trainlyze_Task_2_Project_1_Car_Price_Report.pdf) and [editable Word document](docs/Trainlyze_Task_2_Project_1_Car_Price_Report.docx).
