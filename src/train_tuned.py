from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

from src.components.data_transformation import build_training_frame
from src.metrics import CostParams, compute_metrics


ID_COLS = ["inspection_event_id", "inspection_date", "client_id", "site_id", "tank_id"]


def build_preprocessor(X, cat_cols, num_cols, force_dense=False):
    cat_cols = [c for c in cat_cols if c in X.columns]
    num_cols = [c for c in num_cols if c in X.columns]

    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median"))])
    cat_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=not force_dense)),
    ])

    return ColumnTransformer(
        [("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)],
        remainder="drop",
        sparse_threshold=0.0 if force_dense else 0.3,
    )


def build_model_and_space(name: str):
    name = name.lower()

    if name == "logreg":
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(
            solver="liblinear",
            class_weight="balanced",
            max_iter=500
        )
        space = {"model__C": np.logspace(-3, 2, 12)}
        force_dense = False
        return model, space, force_dense

    elif name == "rf":
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(
            n_estimators=400,
            random_state=42,
            class_weight="balanced_subsample",
            n_jobs=1,   # ✅ keep model itself single-threaded (safer on Windows)
        )
        space = {
            "model__n_estimators": [300, 500, 800],
            "model__max_depth": [None, 6, 10, 14],
            "model__min_samples_leaf": [1, 2, 5, 10],
        }
        force_dense = False
        return model, space, force_dense

    elif name == "gb":
        from sklearn.ensemble import GradientBoostingClassifier
        model = GradientBoostingClassifier(random_state=42)
        space = {
            "model__n_estimators": [200, 400, 700],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__max_depth": [2, 3, 4],
        }
        force_dense = True   # ✅ GB can be sensitive to sparse matrices
        return model, space, force_dense

    elif name == "xgb":
        from xgboost import XGBClassifier
        model = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=1,        # ✅ keep model single-threaded; let CV handle parallelism
            random_state=42,
        )
        space = {
            "model__n_estimators": [300, 600],
            "model__max_depth": [3, 5, 7],
            "model__learning_rate": [0.03, 0.1],
            "model__subsample": [0.8, 1.0],
            "model__colsample_bytree": [0.8, 1.0],
        }
        force_dense = False
        return model, space, force_dense

    else:
        raise ValueError("model must be one of: logreg, rf, gb, xgb")



def build_parser():
    p = argparse.ArgumentParser(description="Train tuned models + select best (evidence)")
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--models_dir", type=str, default="models")
    p.add_argument("--outputs_dir", type=str, default="outputs")
    p.add_argument("--models", type=str, default="logreg,rf,gb,xgb")

    p.add_argument("--horizon_days", type=int, default=120)
    p.add_argument("--no_censor", action="store_true")
    p.add_argument("--sample_frac", type=float, default=None)
    p.add_argument("--max_rows", type=int, default=None)

    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--random_state", type=int, default=42)

    # cost
    p.add_argument("--inspection_cost", type=float, default=500.0)
    p.add_argument("--planned_repair_cost", type=float, default=7000.0)
    p.add_argument("--failure_cost", type=float, default=25000.0)

    # tuning budget
    p.add_argument("--n_iter", type=int, default=12)
    p.add_argument("--cv", type=int, default=2)
    p.add_argument("--n_jobs", type=int, default=-1)
    return p


def pick_threshold_by_cost(y_true, y_prob, cost: CostParams, grid=201):
    thresholds = np.linspace(0, 1, grid)
    best = None
    for t in thresholds:
        m, _ = compute_metrics(y_true, y_prob, threshold=float(t), cost=cost, prefix="")
        c = m["total_cost"]
        if best is None or c < best["total_cost"]:
            best = {"threshold": float(t), "total_cost": float(c), **m}
    return best


def main():
    args = build_parser().parse_args()
    data_dir = Path(args.data_dir)
    models_dir = Path(args.models_dir)
    outputs_dir = Path(args.outputs_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    out = build_training_frame(
        data_dir=data_dir,
        horizon_days=args.horizon_days,
        sample_frac=args.sample_frac,
        max_rows=args.max_rows,
        censor_unlabelable=not args.no_censor,
    )

    X_full = out.features.drop(columns=[c for c in ID_COLS if c in out.features.columns]).copy()
    y = out.labels.astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X_full, y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    cost = CostParams(
        inspection_cost=args.inspection_cost,
        planned_repair_cost=args.planned_repair_cost,
        failure_cost=args.failure_cost,
    )

    model_list = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    tuning_rows = []
    final_rows = []
    best_choice = None
    best_bundle = None

    for name in model_list:
        try:
            base_model, space, force_dense = build_model_and_space(name)
        except Exception as e:
            final_rows.append({"model": name, "status": "failed", "error": str(e)})
            continue

        preprocess = build_preprocessor(X_train, out.categorical_columns, out.numeric_columns, force_dense=force_dense)
        pipe = Pipeline([("preprocess", preprocess), ("model", base_model)])

        # Tune on PR AUC (average_precision)
        search = RandomizedSearchCV(
            pipe,
            param_distributions=space,
            n_iter=args.n_iter,
            scoring="average_precision",
            cv=args.cv,
            n_jobs=args.n_jobs,
            random_state=42,
            verbose=2,
        )
        search.fit(X_train, y_train)

        best_pipe = search.best_estimator_
        best_params = search.best_params_
        best_cv_score = float(search.best_score_)

        # Evaluate on test
        p_test = best_pipe.predict_proba(X_test)[:, 1]
        best_thr = pick_threshold_by_cost(y_test, p_test, cost=cost, grid=201)

        row = {
            "model": name,
            "status": "ok",
            "cv_average_precision": best_cv_score,
            "test_average_precision": float(best_thr["average_precision"]),
            "test_roc_auc": float(best_thr["roc_auc"]),
            "best_threshold": float(best_thr["threshold"]),
            "total_cost_test": float(best_thr["total_cost"]),
            "precision": float(best_thr["precision"]),
            "recall": float(best_thr["recall"]),
            "f1": float(best_thr["f1"]),
            "tp": int(best_thr["tp"]),
            "fp": int(best_thr["fp"]),
            "tn": int(best_thr["tn"]),
            "fn": int(best_thr["fn"]),
            "best_params": json.dumps(best_params),
        }
        final_rows.append(row)

        tuning_rows.append({
            "model": name,
            "best_cv_average_precision": best_cv_score,
            "best_params": best_params,
        })

        # Choose best model: PR AUC primary, cost secondary
        key = (row["test_average_precision"], -row["total_cost_test"])
        if best_choice is None:
            best_choice = key
            best_bundle = {
                "model": best_pipe,
                "threshold": float(best_thr["threshold"]),
                "cost_params": {
                    "inspection_cost": float(cost.inspection_cost),
                    "planned_repair_cost": float(cost.planned_repair_cost),
                    "failure_cost": float(cost.failure_cost),
                },
                "id_cols": ID_COLS,
                "tag": f"tuned_{name}",
            }
        else:
            # compare (PR AUC higher better; cost lower better)
            if (row["test_average_precision"] > best_choice[0]) or (
                row["test_average_precision"] == best_choice[0] and row["total_cost_test"] < (-best_choice[1])
            ):
                best_choice = (row["test_average_precision"], -row["total_cost_test"])
                best_bundle = {
                    "model": best_pipe,
                    "threshold": float(best_thr["threshold"]),
                    "cost_params": {
                        "inspection_cost": float(cost.inspection_cost),
                        "planned_repair_cost": float(cost.planned_repair_cost),
                        "failure_cost": float(cost.failure_cost),
                    },
                    "id_cols": ID_COLS,
                    "tag": f"tuned_{name}",
                }

    # Save evidence tables
    comp_df = pd.DataFrame(final_rows)
    comp_df.to_csv(outputs_dir / "model_comparison.csv", index=False)
    with (outputs_dir / "model_comparison.json").open("w", encoding="utf-8") as f:
        json.dump(final_rows, f, indent=2)

    tune_df = pd.DataFrame(tuning_rows)
    tune_df.to_csv(outputs_dir / "tuning_results.csv", index=False)

    if best_bundle is None:
        raise RuntimeError("All tuned models failed. Check outputs/model_comparison.csv")

    # Save best tuned model separately
    best_path = models_dir / "best_model.pkl"
    joblib.dump(best_bundle, best_path)

    # Save best metrics summary
    best_row = comp_df[comp_df["status"] == "ok"].sort_values(
        by=["test_average_precision", "total_cost_test"], ascending=[False, True]
    ).iloc[0].to_dict()

    with (outputs_dir / "best_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(best_row, f, indent=2)

    print("\n=== TUNED TRAIN DONE ===")
    print(f"Saved comparison: {(outputs_dir / 'model_comparison.csv').resolve()}")
    print(f"Saved tuning: {(outputs_dir / 'tuning_results.csv').resolve()}")
    print(f"Saved best model: {best_path.resolve()}")
    print("Best summary:")
    print(best_row)


if __name__ == "__main__":
    main()
