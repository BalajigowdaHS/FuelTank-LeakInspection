from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from src.components.data_transformation import build_training_frame
from src.components.model_trainer import TrainConfig, train_and_evaluate


ID_COLS = ["inspection_event_id", "inspection_date", "client_id", "site_id", "tank_id"]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train BASELINE model (fixed Logistic Regression, no hyperparameter tuning)")

    # Paths
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--models_dir", type=str, default="models")
    p.add_argument("--outputs_dir", type=str, default="outputs")

    # Transformation options (✅ permanent parity with other scripts)
    p.add_argument("--horizon_days", type=int, default=120)
    p.add_argument("--no_censor", action="store_true", help="Disable censoring of unlabelable inspections")
    p.add_argument("--sample_frac", type=float, default=None, help="Sample fraction for faster dev (e.g., 0.2)")
    p.add_argument("--max_rows", type=int, default=None, help="Hard cap rows for faster dev (e.g., 50000)")

    # Split options
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--random_state", type=int, default=42)

    # Cost params (decision framework)
    p.add_argument("--inspection_cost", type=float, default=500.0)
    p.add_argument("--planned_repair_cost", type=float, default=7000.0)
    p.add_argument("--failure_cost", type=float, default=25000.0)

    # Threshold search
    p.add_argument("--threshold_grid_size", type=int, default=201)

    return p


def main() -> None:
    args = build_parser().parse_args()

    data_dir = Path(args.data_dir)
    models_dir = Path(args.models_dir)
    outputs_dir = Path(args.outputs_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # 1) Build training frame
    out = build_training_frame(
        data_dir=data_dir,
        horizon_days=args.horizon_days,
        sample_frac=args.sample_frac,
        max_rows=args.max_rows,
        censor_unlabelable=not args.no_censor,
    )

    # 2) Baseline model config (fixed Logistic Regression; no tuning)
    cfg = TrainConfig(
        model_name="logreg",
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

    # 3) Save baseline bundle with stable name
    baseline_bundle = {
        "model": art.model,
        "threshold": float(art.threshold),
        "cost_params": art.cost_params,
        "id_cols": ID_COLS,
        "tag": "baseline_logreg_fixed",
    }
    joblib.dump(baseline_bundle, models_dir / "baseline_model.pkl")

    # 4) Save baseline metrics + confusion matrix with stable names
    with (outputs_dir / "baseline_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(art.metrics, f, indent=2)

    art.confusion_df.to_csv(outputs_dir / "baseline_confusion_matrix.csv", index=True)

    print("\n=== BASELINE TRAIN DONE ===")
    print(f"Saved baseline bundle: {(models_dir / 'baseline_model.pkl').resolve()}")
    print(f"Saved baseline metrics: {(outputs_dir / 'baseline_metrics.json').resolve()}")
    print(f"Saved baseline CM: {(outputs_dir / 'baseline_confusion_matrix.csv').resolve()}")
    print(json.dumps(art.metrics, indent=2))


if __name__ == "__main__":
    main()
