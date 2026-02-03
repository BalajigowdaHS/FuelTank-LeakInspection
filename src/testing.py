from __future__ import annotations

import argparse
from pathlib import Path
import json
import joblib
import numpy as np

from src.components.data_transformation import build_training_frame
from src.metrics import CostParams, compute_metrics


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate saved model on a fresh train/test split")
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--models_dir", type=str, default="models")
    p.add_argument("--outputs_dir", type=str, default="outputs")
    p.add_argument("--horizon_days", type=int, default=120)
    p.add_argument("--no_censor", action="store_true")
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--random_state", type=int, default=42)
    return p


def main():
    args = build_parser().parse_args()

    model_path = Path(args.models_dir) / "model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model bundle: {model_path.resolve()}")

    bundle = joblib.load(model_path)
    pipe = bundle["model"]
    thr = float(bundle["threshold"])
    cost_params = bundle["cost_params"]
    id_cols = bundle.get("id_cols", [])

    cost = CostParams(
        inspection_cost=float(cost_params["inspection_cost"]),
        planned_repair_cost=float(cost_params["planned_repair_cost"]),
        failure_cost=float(cost_params["failure_cost"]),
    )

    # Build labeled frame (same transformation logic)
    out = build_training_frame(
        data_dir=Path(args.data_dir),
        horizon_days=args.horizon_days,
        censor_unlabelable=not args.no_censor,
    )

    # Drop IDs to match training input
    X = out.features.drop(columns=[c for c in id_cols if c in out.features.columns]).copy()
    y = out.labels.astype(int).values

    # Simple deterministic split (for testing repeatability)
    from sklearn.model_selection import train_test_split
    _, X_test, _, y_test = train_test_split(
        X, y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y if len(np.unique(y)) > 1 else None,
    )

    p_test = pipe.predict_proba(X_test)[:, 1]
    metrics, cm_df = compute_metrics(y_test, p_test, threshold=thr, cost=cost, prefix="test_")

    outputs_dir = Path(args.outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    with (outputs_dir / "test_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    cm_df.to_csv(outputs_dir / "test_confusion_matrix.csv", index=True)

    print("\n=== TEST EVAL DONE ===")
    print(json.dumps(metrics, indent=2))
    print("\nConfusion matrix (test):")
    print(cm_df)


if __name__ == "__main__":
    main()
