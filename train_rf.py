# file: train_rf.py
import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier


TEST_WINDOW_DAYS = 180


def metrics_at_topk(y_true: pd.Series, y_score: np.ndarray, frac: float):
    k = max(1, int(frac * len(y_score)))
    top_idx = np.argsort(-y_score)[:k]
    total_pos = int(y_true.sum())
    top_pos = int(y_true.iloc[top_idx].sum())
    recall = top_pos / max(1, total_pos)
    top_rate = top_pos / k
    base_rate = float(y_true.mean())
    lift = (top_rate / base_rate) if base_rate > 0 else float("nan")
    return {"k": k, "top_pos": top_pos, "total_pos": total_pos, "recall": recall, "lift": lift}


def main():
    df = pd.read_parquet("outputs/training_events.parquet").copy()
    df["inspection_date"] = pd.to_datetime(df["inspection_date"])

    cutoff = df["inspection_date"].max() - pd.Timedelta(days=TEST_WINDOW_DAYS)
    train = df[df["inspection_date"] <= cutoff].copy()
    test = df[df["inspection_date"] > cutoff].copy()

    y_train = train["label"].astype(int)
    y_test = test["label"].astype(int)

    numeric = [
        "air_temp_f",
        "ground_temp_f",
        "inventory_variance_gpd",
        "tank_age_days",
        "days_since_last_leak",
        "days_since_last_inspection",
    ]
    categorical = [
        "corrosion_severity_code",
        "atg_test_result_code",
        "secondary_containment_compromised",
        "inspection_result_code",
        "corrective_action_required",
        "double_walled",
        "has_automatic_tank_gauge",
        "product_code",
        "material_code",
    ]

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
        ],
        remainder="drop",
    )

    model = RandomForestClassifier(
        n_estimators=600,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=42,
        class_weight="balanced_subsample",
    )

    clf = Pipeline(steps=[("pre", pre), ("model", model)])
    clf.fit(X_train, y_train)

    p_test = clf.predict_proba(X_test)[:, 1]

    ap = average_precision_score(y_test, p_test)
    ra = roc_auc_score(y_test, p_test) if y_test.nunique() > 1 else float("nan")

    m1 = metrics_at_topk(y_test, p_test, 0.01)
    m5 = metrics_at_topk(y_test, p_test, 0.05)
    m10 = metrics_at_topk(y_test, p_test, 0.10)

    print(f"Time cutoff: {cutoff.date()}")
    print(f"Train rows: {len(train)} | Test rows: {len(test)}")
    print(f"Test positives: {int(y_test.sum())} (rate={y_test.mean():.4%})")
    print(f"PR-AUC: {ap:.4f}")
    print(f"ROC-AUC: {ra:.4f}")
    print(f"Recall@Top1%:  {m1['recall']:.3f} (captured {m1['top_pos']}/{m1['total_pos']} in top {m1['k']})  Lift: {m1['lift']:.1f}x")
    print(f"Recall@Top5%:  {m5['recall']:.3f} (captured {m5['top_pos']}/{m5['total_pos']} in top {m5['k']})  Lift: {m5['lift']:.1f}x")
    print(f"Recall@Top10%: {m10['recall']:.3f} (captured {m10['top_pos']}/{m10['total_pos']} in top {m10['k']})  Lift: {m10['lift']:.1f}x")

    train_tanks = set(train["tank_id"].unique())
    test_tanks = set(test["tank_id"].unique())
    print("Unique tanks train:", len(train_tanks))
    print("Unique tanks test:", len(test_tanks))
    print("Overlap tanks:", len(train_tanks & test_tanks))

    joblib.dump(clf, "outputs/rf_model.joblib")
    print("Saved model to outputs/rf_model.joblib")


if __name__ == "__main__":
    main()
