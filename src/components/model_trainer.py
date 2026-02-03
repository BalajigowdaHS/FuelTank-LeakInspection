from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_fscore_support,
    confusion_matrix,
)


# These are included in features for traceability, but must NOT be fed directly to the model.
ID_COLS = ["inspection_event_id", "inspection_date", "client_id", "site_id", "tank_id"]


@dataclass
class TrainConfig:
    model_name: str = "logreg"  # "logreg" | "rf"
    test_size: float = 0.2
    random_state: int = 42

    # ✅ Cost parameters (your business logic)
    inspection_cost: float = 500.0        # FP
    planned_repair_cost: float = 7000.0   # TP
    failure_cost: float = 25000.0         # FN

    threshold_grid_size: int = 201


@dataclass
class TrainArtifacts:
    model: Pipeline
    metrics: dict
    confusion_df: pd.DataFrame
    threshold: float
    cost_params: dict


def _build_preprocessor(X: pd.DataFrame, categorical_columns: list[str], numeric_columns: list[str]) -> ColumnTransformer:
    cat_cols = [c for c in categorical_columns if c in X.columns]
    num_cols = [c for c in numeric_columns if c in X.columns]

    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ])

    cat_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


def _build_model(model_name: str):
    model_name = model_name.lower()
    if model_name == "logreg":
        return LogisticRegression(
            solver="liblinear",
            class_weight="balanced",
            max_iter=400
        )
    if model_name == "rf":
        return RandomForestClassifier(
            n_estimators=500,
            random_state=42,
            class_weight="balanced_subsample",
            n_jobs=-1
        )
    raise ValueError("model_name must be one of: logreg, rf")


def _predict_proba(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(X)[:, 1]
    s = pipe.decision_function(X)
    return (s - s.min()) / (s.max() - s.min() + 1e-9)


def _confusion_from_probs(y_true: np.ndarray, y_prob: np.ndarray, threshold: float):
    y_pred = (y_prob >= threshold).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return tp, fp, tn, fn


def total_cost(tp: int, fp: int, tn: int, fn: int,
               inspection_cost: float,
               planned_repair_cost: float,
               failure_cost: float) -> float:
    """
    Cost model:
      TN: 0
      FP: inspection_cost
      TP: planned_repair_cost
      FN: failure_cost
    """
    return (fp * inspection_cost) + (tp * planned_repair_cost) + (fn * failure_cost)


def _best_threshold_by_cost(y_true: np.ndarray, y_prob: np.ndarray, cfg: TrainConfig) -> dict:
    thresholds = np.linspace(0.0, 1.0, cfg.threshold_grid_size)
    best = None

    for t in thresholds:
        tp, fp, tn, fn = _confusion_from_probs(y_true, y_prob, float(t))
        c = total_cost(
            tp, fp, tn, fn,
            inspection_cost=cfg.inspection_cost,
            planned_repair_cost=cfg.planned_repair_cost,
            failure_cost=cfg.failure_cost,
        )
        if best is None or c < best["total_cost"]:
            best = {
                "threshold": float(t),
                "total_cost": float(c),
                "tp": tp, "fp": fp, "tn": tn, "fn": fn
            }
    return best


def train_and_evaluate(
    features: pd.DataFrame,
    labels: pd.Series,
    categorical_columns: list[str],
    numeric_columns: list[str],
    cfg: TrainConfig = TrainConfig(),
) -> TrainArtifacts:

    y = labels.astype(int).values
    X = features.drop(columns=[c for c in ID_COLS if c in features.columns]).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=cfg.test_size,
        random_state=cfg.random_state,
        stratify=y if len(np.unique(y)) > 1 else None,
    )

    preprocess = _build_preprocessor(X_train, categorical_columns, numeric_columns)
    model = _build_model(cfg.model_name)

    pipe = Pipeline(steps=[
        ("preprocess", preprocess),
        ("model", model),
    ])
    pipe.fit(X_train, y_train)

    p_test = _predict_proba(pipe, X_test)

    metrics = {
        "model": cfg.model_name,
        "test_size": cfg.test_size,
        "n_test": int(len(y_test)),
        "pos_rate_test": float(y_test.mean()) if len(y_test) else float("nan"),
    }

    if len(np.unique(y_test)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_test, p_test))
        metrics["average_precision"] = float(average_precision_score(y_test, p_test))
    else:
        metrics["roc_auc"] = float("nan")
        metrics["average_precision"] = float("nan")

    # Choose threshold by minimizing total cost
    best = _best_threshold_by_cost(y_test, p_test, cfg)
    thr = best["threshold"]

    y_pred = (p_test >= thr).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="binary", zero_division=0)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    confusion_df = pd.DataFrame(cm, index=["true_0", "true_1"], columns=["pred_0", "pred_1"])

    # Per-row average cost (nice KPI for slides)
    avg_cost = best["total_cost"] / max(1, len(y_test))

    cost_params = {
        "inspection_cost": float(cfg.inspection_cost),
        "planned_repair_cost": float(cfg.planned_repair_cost),
        "failure_cost": float(cfg.failure_cost),
    }

    metrics.update({
        "best_threshold": float(thr),
        "total_cost_test": float(best["total_cost"]),
        "avg_cost_per_inspection_test": float(avg_cost),
        "tp": int(best["tp"]),
        "fp": int(best["fp"]),
        "tn": int(best["tn"]),
        "fn": int(best["fn"]),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        **cost_params,
    })

    return TrainArtifacts(
        model=pipe,
        metrics=metrics,
        confusion_df=confusion_df,
        threshold=thr,
        cost_params=cost_params,
    )


def save_artifacts(
    art: TrainArtifacts,
    models_dir: str | Path = "models",
    outputs_dir: str | Path = "outputs",
) -> None:
    models_dir = Path(models_dir)
    outputs_dir = Path(outputs_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # Save ONE joblib that contains model + threshold + cost params
    bundle = {
        "model": art.model,
        "threshold": art.threshold,
        "cost_params": art.cost_params,
        "id_cols": ID_COLS,
    }
    joblib.dump(bundle, models_dir / "model.pkl")

    # Save metrics.json (includes cost)
    with (outputs_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(art.metrics, f, indent=2)

    # Save confusion matrix
    art.confusion_df.to_csv(outputs_dir / "confusion_matrix.csv", index=True)

