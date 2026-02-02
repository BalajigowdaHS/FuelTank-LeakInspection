# file: train_baseline.py
import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer


TEST_WINDOW_DAYS = 180


def pick_col(df: pd.DataFrame, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"None of these columns exist: {candidates}")


def main():
    df = pd.read_parquet("outputs/training_events.parquet").copy()
    df["inspection_date"] = pd.to_datetime(df["inspection_date"])

    # Auto-detect product/material column names
    product_col = pick_col(df, ["product", "product_code"])
    material_col = pick_col(df, ["material", "material_code"])

    cutoff = df["inspection_date"].max() - pd.Timedelta(days=TEST_WINDOW_DAYS)
    train = df[df["inspection_date"] <= cutoff].copy()
    test = df[df["inspection_date"] > cutoff].copy()

    y_train = train["label"].astype(int)
    y_test = test["label"].astype(int)

    numeric = [
        "air_temp_f", "ground_temp_f", "inventory_variance_gpd",
        "tank_age_days", "days_since_last_leak", "days_since_last_inspection",
    ]
    categorical = [
        "corrosion_severity_code",
        "atg_test_result_code",
        "secondary_containment_compromised",
        "inspection_result_code",
        "corrective_action_required",
        "double_walled",
        "has_automatic_tank_gauge",
        product_col,
        material_col,
    ]

    # Guardrails
    missing = [c for c in numeric + categorical if c not in train.columns]
    if missing:
        raise KeyError(f"Missing required columns in training_events.parquet: {missing}")

    X_train = train[numeric + categorical]
    X_test = test[numeric + categorical]

    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("impute", SimpleImputer(strategy="median"))]), numeric),
            ("cat", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore")),
            ]), categorical),
        ]
    )

    model = LogisticRegression(max_iter=2000, class_weight="balanced")

    clf = Pipeline(steps=[("pre", pre), ("model", model)])
    clf.fit(X_train, y_train)

    p_test = clf.predict_proba(X_test)[:, 1]

    k = max(1, int(0.05 * len(p_test)))
    top_idx = np.argsort(-p_test)[:k]
    recall_at_k = y_test.iloc[top_idx].sum() / max(1, y_test.sum())

    ap = average_precision_score(y_test, p_test)
    ra = roc_auc_score(y_test, p_test) if y_test.nunique() > 1 else float("nan")

    print(f"Using product column: {product_col} | material column: {material_col}")
    print(f"Time cutoff: {cutoff.date()}")
    print(f"Train rows: {len(train)} | Test rows: {len(test)}")
    print(f"Test positives: {int(y_test.sum())} (rate={y_test.mean():.4%})")
    print(f"PR-AUC: {ap:.4f}")
    print(f"ROC-AUC: {ra:.4f}")
    print(f"Recall@Top5%: {recall_at_k:.3f}")

    joblib.dump(clf, "outputs/baseline_model.joblib")
    print("Saved model to outputs/baseline_model.joblib")


if __name__ == "__main__":
    main()
