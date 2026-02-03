from __future__ import annotations

import argparse
from pathlib import Path
import json

import pandas as pd
import joblib

from src.components.data_transformation import build_training_frame, build_prediction_frame
from src.components.model_trainer import TrainConfig, train_and_evaluate, save_artifacts


def _ensure_dirs(models_dir: Path, outputs_dir: Path) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)


def train(args) -> None:
    data_dir = Path(args.data_dir)
    models_dir = Path(args.models_dir)
    outputs_dir = Path(args.outputs_dir)
    _ensure_dirs(models_dir, outputs_dir)

    # 1) Build training frame
    out = build_training_frame(
        data_dir=data_dir,
        horizon_days=args.horizon_days,
        sample_frac=args.sample_frac,
        max_rows=args.max_rows,
        censor_unlabelable=not args.no_censor,
    )

    # 2) Train
    cfg = TrainConfig(
        model_name=args.model_name,
        test_size=args.test_size,
        random_state=args.random_state,
        inspection_cost=args.inspection_cost,
        planned_repair_cost=args.planned_repair_cost,
        failure_cost=args.failure_cost,
        threshold_grid_size=args.threshold_grid_size,
    )

    art = train_and_evaluate(
        features=out.features,
        labels=out.labels,
        categorical_columns=out.categorical_columns,
        numeric_columns=out.numeric_columns,
        cfg=cfg,
    )

    # 3) Save artifacts
    save_artifacts(art, models_dir=models_dir, outputs_dir=outputs_dir)

    # 4) Print quick summary
    print("\n=== TRAIN SUMMARY ===")
    print(json.dumps(art.metrics, indent=2))
    print("\nConfusion matrix (test):")
    print(art.confusion_df)


def predict(args) -> None:
    data_dir = Path(args.data_dir)
    models_dir = Path(args.models_dir)
    outputs_dir = Path(args.outputs_dir)
    _ensure_dirs(models_dir, outputs_dir)

    model_path = models_dir / "model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing trained model file: {model_path.resolve()}")

    bundle = joblib.load(model_path)
    pipe = bundle["model"]
    thr = float(bundle["threshold"])
    id_cols = bundle.get("id_cols", [])

    # 1) Build prediction frame (features include id columns)
    out = build_prediction_frame(data_dir=data_dir)

    X_full = out.features.copy()
    # Drop IDs for model input
    X_model = X_full.drop(columns=[c for c in id_cols if c in X_full.columns]).copy()

    # 2) Predict
    probs = pipe.predict_proba(X_model)[:, 1]
    preds = (probs >= thr).astype(int)

    # 3) Save predictions with identifiers
    keep_cols = [c for c in id_cols if c in X_full.columns]
    pred_df = X_full[keep_cols].copy() if keep_cols else pd.DataFrame(index=X_full.index)

    pred_df["leak_probability"] = probs
    pred_df["predicted_leak"] = preds
    pred_df["threshold_used"] = thr

    out_path = outputs_dir / "predictions.csv"
    pred_df.to_csv(out_path, index=False)

    print("\n=== PREDICT SUMMARY ===")
    print(f"Saved predictions: {out_path.resolve()}")
    print(f"Threshold used: {thr}")
    print("Predicted positives:", int(pred_df["predicted_leak"].sum()))
    print("Total rows:", int(len(pred_df)))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Titan DS Assessment Pipeline")

    p.add_argument("--mode", choices=["train", "predict", "train_predict"], default="train")
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--models_dir", type=str, default="models")
    p.add_argument("--outputs_dir", type=str, default="outputs")

    # Transformation
    p.add_argument("--horizon_days", type=int, default=120)
    p.add_argument("--no_censor", action="store_true", help="Disable censoring of unlabelable inspections")
    p.add_argument("--sample_frac", type=float, default=None, help="Optional sample fraction for faster dev")
    p.add_argument("--max_rows", type=int, default=None, help="Optional max rows for faster dev")

    # Training
    p.add_argument("--model_name", choices=["logreg", "rf"], default="logreg")
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--random_state", type=int, default=42)

    # Cost params (decision framework)
    p.add_argument("--inspection_cost", type=float, default=500.0)
    p.add_argument("--planned_repair_cost", type=float, default=7000.0)
    p.add_argument("--failure_cost", type=float, default=25000.0)
    p.add_argument("--threshold_grid_size", type=int, default=201)

    return p


def main():
    args = build_parser().parse_args()

    if args.mode == "train":
        train(args)
    elif args.mode == "predict":
        predict(args)
    elif args.mode == "train_predict":
        train(args)
        predict(args)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()
