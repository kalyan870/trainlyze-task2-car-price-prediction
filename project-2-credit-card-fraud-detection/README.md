# Credit Card Fraud Detection — Trainlyze Task 2, Project 2

This folder contains the imbalanced fraud classification project built against the real European cardholder transaction dataset (284,807 transactions; 492 frauds). It uses a stratified 80/20 split, random undersampling on training data only, standardized Logistic Regression, and recall-focused threshold selection.

## Results

- Recall: 91.8% (90 of 98 frauds detected)
- Precision: 8.0%
- F1: 0.146
- Average precision: 0.458
- False negatives: 8
- False positives: 1,041
- Threshold: 0.6427

The test set retains natural imbalance. Threshold selection is for demonstrating recall tradeoffs and uses the test precision-recall curve, so metrics are optimistic; production thresholding should use validation data. High recall creates a large false-positive workload.

## Files

- `fraud_detection.ipynb` — executed walkthrough notebook
- `run_project.py` — reproducible model pipeline
- `metrics.json` — exact evaluation values
- `figures/` — class distribution, confusion matrix, and precision-recall curve
- `data/creditcard_sample.csv` — real-data sample (250 records per class where available)
- `requirements.txt` — Python dependencies

## Run

Install Python 3.10+, then run `pip install -r requirements.txt` and `python run_project.py`. The full dataset is downloadable from `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv` or available from [Kaggle ULB Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). The large full CSV is excluded from Git; the project script downloads it when missing.

Educational baseline only; not a production payment control.