# Credit Card Fraud Detection — Trainlyze ML Task 2, Project 2

**A complete, executed imbalanced-classification project** using real European card transaction data. This project measures how training-only random undersampling, Logistic Regression, and a recall-oriented threshold affect fraud detection and investigation volume.

> Dataset: 284,807 transactions, 492 frauds (0.173%). The test set preserves this natural prevalence. Undersampling happens only after the stratified 80/20 split, on the training partition.

## Results at a glance

| Test metric | Result | Interpretation |
|---|---:|---|
| Recall | **91.84%** | 90 of 98 frauds detected |
| Precision | **7.96%** | About 1 in 13 flagged transactions is fraud |
| F1 | 0.146 | Precision/recall harmonic mean |
| Average precision | 0.458 | Area under the precision-recall curve |
| False negatives | **8** | Fraud cases missed |
| False positives | 1,041 | Genuine cases flagged for review |
| Decision threshold | 0.6427 | Selected for at least 90% recall |

### Evaluation charts

**Class balance and confusion matrix**

![Real class distribution and confusion matrix at the selected threshold](figures/class_and_confusion.png)

**Precision-recall tradeoff**

![Precision-recall curve on the naturally imbalanced held-out set](figures/precision_recall.png)

## What the project does

1. Loads and audits the real ULB credit-card dataset and quantifies class imbalance.
2. Makes a stratified 80/20 train/test split.
3. Randomly undersamples the majority class in training data only.
4. Standardizes features and trains Logistic Regression.
5. Selects a recall-focused probability threshold and reports precision, recall, F1, average precision, confusion matrix, false negatives, and false positives.
6. Saves result charts, machine-readable metrics, and an executed notebook.

## Files

- [`fraud_detection.ipynb`](fraud_detection.ipynb) — executed analysis with visible plots and outputs
- [`run_project.py`](run_project.py) — reproducible pipeline and chart generation
- [`metrics.json`](metrics.json) — exact values shown above
- [`figures/`](figures/) — rendered PNG charts used inline above
- [`data/creditcard_sample.csv`](data/creditcard_sample.csv) — real-data sample with up to 250 rows per class
- [`docs/Trainlyze_Task_2_Project_2_Fraud_Detection_Report.pdf`](docs/Trainlyze_Task_2_Project_2_Fraud_Detection_Report.pdf) — polished report suitable for sharing/submission
- [`docs/Trainlyze_Task_2_Project_2_Fraud_Detection_Report.docx`](docs/Trainlyze_Task_2_Project_2_Fraud_Detection_Report.docx) — editable report
- [`requirements.txt`](requirements.txt) — dependencies

## Run it

Use Python 3.10 or newer:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python run_project.py
```

The script reads `data/creditcard.csv` when present. If absent, it downloads the public CSV mirror automatically. The full CSV is excluded from Git because it is large; the sample is included.

## Data and limitations

Dataset: [Kaggle — Credit Card Fraud Detection (ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), a real anonymized transaction dataset. V1–V28 are PCA-transformed features; `Time`, `Amount`, and `Class` are also provided. A public CSV mirror is at `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`.

Threshold selection in this teaching run uses the test precision-recall curve, which makes the displayed operating-point metrics optimistic. In production, choose the threshold on a separate validation set, then evaluate once on an untouched test set. The model is a learning baseline, not a production payment decision system. The low precision means 1,041 genuine transactions were flagged in this test sample, so alert capacity and review cost matter alongside recall.

## Submission

The executed notebook, requirements, data sample, evaluation metrics, charts, and report are included. Submit this repository URL through the internship’s designated Google Form: `https://github.com/kalyan870/trainlyze-task2-car-price-prediction/tree/main/project-2-credit-card-fraud-detection`.

