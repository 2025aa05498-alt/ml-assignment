# Breast Cancer Wisconsin Classifiers

An end-to-end Machine Learning workflow that trains six classification algorithms on the Kaggle *Breast Cancer Wisconsin (Diagnostic)* dataset, evaluates them with common metrics, and exposes the models through an interactive Streamlit application ready for deployment on Streamlit Community Cloud.

## 1. Problem Statement
Detect whether a tumor is benign or malignant using diagnostic measurements of cell nuclei. The goal is to compare multiple classification models, analyze their performance using standard evaluation metrics (Accuracy, AUC, Precision, Recall, F1, MCC), and provide an interactive UI for stakeholders to explore predictions on new patient records.

## 2. Dataset Description
- **Source:** Kaggle – [Breast Cancer Wisconsin (Diagnostic) Dataset](https://www.kaggle.com/datasets/abhinavmangalore/breast-cancer-dataset-wisconsin-diagnostic-uci) (mirrors the classic UCI dataset).
- **Size:** 569 instances, 30 numeric predictive features, 1 target label (`diagnosis` with values `M`/`B`).
- **Pre-processing:**
  - Dropped identifier columns (`id`, unnamed columns).
  - Mapped diagnosis to binary labels (`M` → 1, `B` → 0).
  - Standardization applied for algorithms sensitive to feature scale (Logistic Regression, kNN, Naive Bayes).
  - Train/Test split: 80/20 with stratification.

## 3. Repository Layout
```
project-root/
├── app.py                    # Streamlit UI
├── requirements.txt          # Deployment dependencies
├── README.md                 # Assignment documentation
├── data/
│   └── breast-cancer-wisconsin-data.csv
├── src/
│   └── train_models.py       # Training + evaluation pipeline
├── model/                    # Serialized pipelines (*.joblib)
├── artifacts/
│   ├── metrics.(csv|json)    # Evaluation results
│   ├── confusion_matrix_*.csv
│   ├── feature_columns.json
│   ├── label_map.json
│   └── test_split.csv        # Default dataset for app demo
├── tests/
│   └── test_metrics.py       # Regression test for metric coverage
└── notebooks/ (optional EDA)
```

## 4. Environment Setup
1. Create and activate a virtual environment (Python 3.10+).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. (If running inside a restricted environment) install `xgboost` separately when internet access is available:
   ```bash
   pip install xgboost
   ```

## 5. Training the Models
Run the training pipeline from the repo root:
```bash
python src/train_models.py
```
Outputs:
- Saves all fitted pipelines into `model/`.
- Generates evaluation metrics, confusion matrices, feature metadata, and the held-out test split in `artifacts/`.
- Prints metric summaries to the console.

To enforce the presence of XGBoost during training:
```bash
python src/train_models.py --require-xgboost
```

## 6. Streamlit Application
Launch locally:
```bash
streamlit run app.py
```
Features:
- Dataset preview, global stats (class balance), and leaderboard of pre-computed metrics.
- Sidebar with CSV uploader, model selector, and adjustable decision threshold for probability-based models.
- Live metrics (Accuracy/Precision/Recall/F1), confusion matrix, ROC curve tab, and downloadable prediction CSV.
- Feature-importance visualization for tree ensembles plus a “Model Insights” narrative to aid interpretation.

For deployment on Streamlit Community Cloud:
1. Push the repository to GitHub.
2. Sign in to [streamlit.io/cloud](https://streamlit.io/cloud) with GitHub.
3. Click **New app** → select the repo + branch → choose `app.py` → Deploy.
4. Set the following secrets/config (optional): none required.

## 7. Results – Metric Comparison
| ML Model Name       | Accuracy | AUC  | Precision | Recall | F1 Score | MCC |
|---------------------|----------|------|-----------|--------|----------|-----|
| Logistic Regression | 0.965 | 0.996 | 0.975 | 0.929 | 0.951 | 0.925 |
| Decision Tree       | 0.930 | 0.925 | 0.905 | 0.905 | 0.905 | 0.849 |
| k-Nearest Neighbor  | 0.956 | 0.982 | 0.974 | 0.905 | 0.938 | 0.906 |
| Naive Bayes         | 0.921 | 0.989 | 0.923 | 0.857 | 0.889 | 0.829 |
| Random Forest       | 0.974 | 0.994 | 1.000 | 0.929 | 0.963 | 0.944 |
| XGBoost             | _Pending – install `xgboost` and rerun training to populate metrics_ |

> Metrics computed on the 20% stratified test split (114 records). Random Forest currently leads with the highest MCC and F1.

## 8. Observations on Model Performance
| ML Model Name       | Observation |
|---------------------|-------------|
| Logistic Regression | Strong baseline with near-perfect AUC; benefits from standardized inputs and handles class balance well. |
| Decision Tree       | Slightly overfits (lower AUC/MCC) but remains interpretable; pruning or depth constraints can improve generalization. |
| k-Nearest Neighbor  | Competitive performance; sensitive to scaling, hence the dedicated StandardScaler in the pipeline. |
| Naive Bayes         | Fast and lightweight; precision comparable to others but recall drops because Gaussian assumptions are violated. |
| Random Forest       | Best overall performer thanks to ensemble averaging; stable MCC indicates balanced handling of both classes. |
| XGBoost             | Expected to match or exceed Random Forest once the official `xgboost` package is installed and the pipeline is retrained. |

## 9. Deployment & Submission Checklist
- [x] Source code pushed to GitHub with `requirements.txt` and README.
- [x] Streamlit app ready for deployment (see Section 6).
- [ ] Live Streamlit URL (deploy and paste here once hosted).
- [ ] Screenshot from BITS Virtual Lab (capture after running `streamlit run app.py`).

## 10. Testing
- Training script tested locally (excluding XGBoost in offline mode).
- Streamlit app executed with the generated `artifacts/test_split.csv`.
- `pytest` suite includes a regression test (`tests/test_metrics.py`) that confirms all six model names appear in `artifacts/metrics.csv`; rerun it after installing `xgboost` and regenerating metrics.
- Install the dev dependency and run: `pip install pytest` then `pytest`.
- Additional manual test recommended after deployment: upload `artifacts/test_split.csv` to the hosted app to verify metrics/plots.
