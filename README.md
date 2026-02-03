# Titan Cloud DS Intern Technical Assessment

## Assessment Brief
Build software that ingests fuel tank inspection and related parquet records and trains a predictive model for tank leaks. Leaks are rare events (prevalence was intentionally increased in this dataset). The solution must run from the command line, avoid questionable dependencies, and be implemented in Python (shell scripts allowed). Provide a repo link and a README with runnable commands (not a notebook).

## Project Overview
This project implements an end-to-end machine learning pipeline to predict **fuel tank leaks** using inspection history, tank metadata, and site/client context. The goal is to maximize early leak detection while minimizing unnecessary inspections.

Included components:
- Parquet ingestion
- Forward-horizon leak labeling
- Feature engineering across inspections, tanks, sites, and leak history
- Multiple model families and tuning
- Imbalance-aware evaluation (PR AUC primary)
- Cost-based threshold optimization
- Reproducible training, testing, and prediction

---

## Problem Definition
Each inspection record is treated as a prediction point:

Will this tank leak within the next **120 days**?

This is a rare-event classification task (~0.5 to 0.6% positive rate), so evaluation focuses on:
- Precision-Recall AUC (primary)
- Recall vs false positive tradeoff
- Cost-weighted threshold selection

---

## Data Used
Input parquet tables:
- `tank_inspection_history`
- `tank_leaks_training`
- `tank_master`
- `site_master`
- `client_master`
- `inspector_master`
- `enum lookup tables`

---

## Label Construction (Forward Leak Horizon)
Labels are built using a forward time window:
- Sort inspections by date per tank
- Find the **next leak date**
- Label = 1 if leak occurs within next 120 days
- Else label = 0

Implementation uses forward `merge_asof`, ensuring:
- No future leakage into features
- Strict temporal correctness

---

## Feature Engineering
Inspection features:
- `air_temp_f`
- `ground_temp_f`
- `inventory_variance_gpd`
- `corrosion severity`
- `ATG test result`
- `inspection result`
- `containment compromised`
- `leak detection functional`
- `corrective action required`

Tank features:
- `product_code`
- `material_code`
- `double_walled`
- `has_automatic_tank_gauge`
- `install_date`

Engineered time features:
- `tank_age_days`
- `days_since_last_inspection`
- `days_since_last_leak`
- `effective_install_date` (reset after leak)


Cleaning steps:
- numeric coercion
- IQR outlier capping
- median imputation
- categorical casting
- boolean normalization

---

## Models Trained
Four model families were trained and tuned:
- Logistic Regression (baseline)
- Random Forest
- Gradient Boosting
- XGBoost

Hyperparameter tuning used:
- `RandomizedSearchCV`
- stratified CV
- PR AUC scoring
- controlled search budget

---

## Evaluation Metrics
Primary:
- **Average Precision (PR AUC)**

Secondary:
- ROC AUC
- Precision
- Recall
- F1

PR AUC is prioritized due to class imbalance.

---

## Cost-Based Threshold Optimization
Prediction thresholds are chosen using a business cost model:

| Case | Cost |
| --- | --- |
| True Negative | 0 |
| False Positive | `inspection_cost` |
| True Positive | `inspection_cost + planned_repair_cost` |
| False Negative | `failure_cost` |

Default values:
- `inspection_cost = 500`
- `planned_repair_cost = 7000`
- `failure_cost = 25000`

Threshold is selected to **minimize total expected cost** on validation data.

---

## Tuned Model Comparison (Test Split)

| Model | PR AUC | ROC AUC | Cost | Precision | Recall |
| --- | --- | --- | --- | --- | --- |
| Logistic | 0.065 | 0.897 | 1,939,500 | 0.067 | 0.376 |
| Random Forest | 0.080 | 0.921 | 1,801,000 | 0.053 | 0.624 |
| Gradient Boosting | 0.176 | 0.931 | **1,724,000** | 0.092 | 0.495 |
| **XGBoost** | **0.198** | **0.935** | 1,726,500 | **0.182** | 0.409 |

---

## Final Model Selection
**XGBoost** selected because:
- highest PR AUC
- best precision
- low false positives
- near-minimum cost
- strong ROC AUC
- stable CV vs test performance

Gradient Boosting had slightly lower cost but worse precision and PR AUC.

---

## Repository Structure
```
titan-ds-assessment/
|-- data/
|   |-- parquet files
|-- src/
|   |-- components/
|   |   |-- data_ingestion.py
|   |   |-- data_transformation.py
|   |-- train_baseline.py
|   |-- train_tuned.py
|   |-- testing.py
|   |-- predict.py
|-- models/
|-- outputs/
|-- README.md
```

---

## Environment Setup
Create an environment and install dependencies:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

---

## How To Run The Pipeline
Run all commands from the repository root.

### Data Ingestion Check
Verify all required parquet files are present and loadable:

```powershell
python -c "from src.components.data_ingestion import load_tables; load_tables('data')"
```

Expected output: a list of loaded tables with shapes.

---

### Build Training Frame Only (Optional)
Use this to validate feature engineering and label construction without training:

```powershell
python -c "from src.components.data_transformation import build_training_frame; build_training_frame(data_dir='data', horizon_days=120)"
```

---

### Train Baseline Model
```powershell
python -m src.train_baseline
```

Outputs:
- `models/baseline_model.pkl`
- `outputs/baseline_metrics.json`

---

### Train Tuned Multi-Model Comparison
Includes Logistic, Random Forest, Gradient Boosting, and XGBoost.

```powershell
python -m src.train_tuned --models logreg,rf,gb,xgb --max_rows 80000 --n_iter 6 --cv 2 --n_jobs 2
```

Outputs:
- `outputs/model_comparison.csv`
- `outputs/tuning_results.csv`
- `outputs/best_metrics.json`
- `models/best_model.pkl`

---

### Test Saved Best Model
```powershell
python -m src.testing --bundle best
```

Outputs:
- `outputs/test_metrics_.json`
- `outputs/test_confusion_matrix_.csv`

---

### Generate Predictions
```powershell
python -m src.predict --bundle best
```

Outputs:
- `outputs/predictions_.csv`
- `outputs/prediction_summary_.json`

---

## Key Outputs Produced
- `outputs/model_comparison.csv`
- `outputs/model_comparison.json`
- `outputs/tuning_results.csv`
- `outputs/best_metrics.json`
- `outputs/test_metrics_.json`
- `outputs/test_confusion_matrix_.csv`
- `outputs/predictions_.csv`
- `outputs/prediction_summary_.json`

---

## Notes
- All provided datasets and generated artifacts are stored in parquet or CSV with accompanying JSON summaries.
- The pipeline is designed to run without notebooks and supports reproducible CLI execution.
