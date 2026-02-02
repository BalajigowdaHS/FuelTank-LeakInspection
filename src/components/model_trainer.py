from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
import joblib

from src.exception import CustomException
from src.logger import logging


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
) -> TrainingArtifacts:
    try:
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
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, numeric_columns),
                ("cat", categorical_transformer, categorical_columns),
            ],
            remainder="drop",
        )

        model = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            n_jobs=None,
        )

        clf = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])
        clf.fit(X_train, y_train)

        proba = clf.predict_proba(X_test)[:, 1]
        preds = (proba >= 0.5).astype(int)

        metrics = {
            "roc_auc": float(roc_auc_score(y_test, proba)),
            "average_precision": float(average_precision_score(y_test, proba)),
            "f1": float(f1_score(y_test, preds)),
            "precision": float(precision_score(y_test, preds, zero_division=0)),
            "recall": float(recall_score(y_test, preds)),
            "test_size": int(len(y_test)),
            "positive_rate_test": float(y_test.mean()),
        }

        model_path = output_dir / "model.joblib"
        metrics_path = output_dir / "metrics.json"

        joblib.dump(clf, model_path)
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        logging.info("Model saved to %s", model_path)
        return TrainingArtifacts(model_path=model_path, metrics_path=metrics_path, metrics=metrics)
    except Exception as exc:
        logging.exception("Failed to train model")
        raise CustomException(exc, error_detail=sys)
