from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
import joblib
from xgboost import XGBClassifier


@dataclass
class TrainingArtifacts:
    model_path: Path
    metrics_path: Path
    metrics: dict


def _time_split(df: pd.DataFrame, time_col: str, test_size: float = 0.2):
    df = df.sort_values(time_col).copy()
    split_idx = int(len(df) * (1 - test_size))
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    return train_df, test_df


def train_model(
    features: pd.DataFrame,
    labels: pd.Series,
    full_frame: pd.DataFrame,
    categorical_columns: list,
    numeric_columns: list,
    output_dir: Path,
    time_col: str = "inspection_date",
    model_names: list[str] | None = None,
) -> TrainingArtifacts:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = full_frame.copy()
    df["label"] = labels.values
    df = df.dropna(subset=[time_col])

    train_df, test_df = _time_split(df, time_col=time_col, test_size=0.2)

    X_train = train_df[features.columns]
    y_train = train_df["label"]
    X_test = test_df[features.columns]
    y_test = test_df["label"]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_columns),
            ("cat", categorical_transformer, categorical_columns),
        ],
        remainder="drop",
    )

    pos = int(y_train.sum())
    neg = int(len(y_train) - pos)
    scale_pos_weight = (neg / pos) if pos > 0 else 1.0

    models = {
        "logreg": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="saga",
            n_jobs=-1,
        ),
        "rf": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "gb": GradientBoostingClassifier(random_state=42),
        "xgb": XGBClassifier(
            n_estimators=300,
            learning_rate=0.1,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
    }

    if model_names is not None:
        models = {k: v for k, v in models.items() if k in model_names}
        if not models:
            raise ValueError(f"No matching models found for: {model_names}")

    metrics = {"per_model": {}}
    best_name = None
    best_score = -1.0
    best_clf = None

    for name, model in models.items():
        clf = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])
        clf.fit(X_train, y_train)

        proba = clf.predict_proba(X_test)[:, 1]
        preds = (proba >= 0.5).astype(int)

        m = {
            "roc_auc": float(roc_auc_score(y_test, proba)),
            "average_precision": float(average_precision_score(y_test, proba)),
            "f1": float(f1_score(y_test, preds)),
            "precision": float(precision_score(y_test, preds, zero_division=0)),
            "recall": float(recall_score(y_test, preds)),
            "test_size": int(len(y_test)),
            "positive_rate_test": float(y_test.mean()),
        }
        metrics["per_model"][name] = m
        if m["average_precision"] > best_score:
            best_score = m["average_precision"]
            best_name = name
            best_clf = clf

    metrics["best_model"] = best_name

    model_path = output_dir / "model.joblib"
    metrics_path = output_dir / "metrics.json"

    joblib.dump(best_clf, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return TrainingArtifacts(model_path=model_path, metrics_path=metrics_path, metrics=metrics)
