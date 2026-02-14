# Breast Cancer Wisconsin Classification - ML Assignment Submission

This repository contains an end-to-end machine learning workflow for binary tumor classification (Benign vs Malignant) using the Breast Cancer Wisconsin (Diagnostic) dataset, plus an interactive Streamlit app for inference and model comparison.

## 1. Problem Statement
Build and compare multiple supervised classification models to predict whether a tumor is malignant (`M`) or benign (`B`) from diagnostic features, then expose the trained models through a user-friendly web interface.

## 2. Dataset
- Source: Kaggle - [Breast Cancer Wisconsin (Diagnostic)](https://www.kaggle.com/datasets/abhinavmangalore/breast-cancer-dataset-wisconsin-diagnostic-uci)
- Records: 569
- Features: 30 numeric predictors
- Target: `diagnosis` (`M`/`B` mapped to `1`/`0`)
- Split strategy: Stratified train/test split (80/20), `random_state=42`

## 3. Models Implemented
1. Logistic Regression
2. Decision Tree
3. K-Nearest Neighbors (kNN)
4. Naive Bayes
5. Random Forest
6. XGBoost

## 4. Repository Structure
```text
ml-assignment/
|- app.py
|- requirements.txt
|- README.md
|- data/
|  |- breast-cancer-wisconsin-data.csv
|- src/
|  |- train_models.py
|- model/
|  |- *.joblib
|- artifacts/
|  |- metrics.csv
|  |- metrics.json
|  |- confusion_matrix_*.csv
|  |- feature_columns.json
|  |- label_map.json
|  |- test_split.csv
|- tests/
|  |- test_metrics.py
```

## 5. Setup and Run
### Prerequisites
- Python 3.10+

### Installation
```bash
pip install -r requirements.txt
```

### Train all models
```bash
python src/train_models.py --require-xgboost
```

### Launch Streamlit app
```bash
streamlit run app.py
```

### Run tests
```bash
pytest -q
```

## 6. Evaluation Metrics (Test Set)
Metrics below are taken from `artifacts/metrics.csv`.

| Model | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.965 | 0.996 | 0.975 | 0.929 | 0.951 | 0.925 |
| Decision Tree | 0.930 | 0.925 | 0.905 | 0.905 | 0.905 | 0.849 |
| kNN | 0.956 | 0.982 | 0.974 | 0.905 | 0.938 | 0.906 |
| Naive Bayes | 0.921 | 0.989 | 0.923 | 0.857 | 0.889 | 0.829 |
| Random Forest | 0.974 | 0.994 | 1.000 | 0.929 | 0.963 | 0.944 |
| XGBoost | 0.974 | 0.993 | 1.000 | 0.929 | 0.963 | 0.944 |

## 7. Key Observations
- Best overall performance is shared by Random Forest and XGBoost (highest MCC and F1).
- Logistic Regression performs strongly, indicating good class separability in this dataset.
- Decision Tree and Naive Bayes are simpler baselines but comparatively weaker on balanced performance (MCC/F1).

## 8. Streamlit App Features
- Model selection across all trained classifiers
- CSV upload for custom inference
- Adjustable decision threshold (for probability-based models)
- On-the-fly metrics (Accuracy, Precision, Recall, F1)
- Confusion matrix and ROC visualization
- Downloadable predictions
- Feature-importance view for tree-based models

## 9. Submission Contents
This submission includes:
- Training pipeline (`src/train_models.py`)
- Trained model artifacts (`model/*.joblib`)
- Evaluation outputs (`artifacts/*`)
- Interactive app (`app.py`)
- Regression test (`tests/test_metrics.py`)
- Dependency manifest (`requirements.txt`)
- Documentation (`README.md`)

## 10. Reproducibility Notes
- All experiments use deterministic splitting with `random_state=42`.
- Re-running training regenerates artifacts in `artifacts/` and serialized models in `model/`.
- If metrics change across environments, verify package versions in `requirements.txt` and Python version.
