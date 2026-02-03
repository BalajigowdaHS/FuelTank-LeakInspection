from __future__ import annotations

import argparse
from pathlib import Path
import json

from src.components.data_transformation import build_training_frame
from src.components.model_trainer import TrainConfig, train_and_evaluate, save_artifacts


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train Titan leak model")
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--models_dir", type=str, default="models")
    p.add_argument("--outputs_dir", type=str, default="outputs")

    p.add_argument("--horizon_days", type=int, default=120)
    p.add_argument("--no_censor", action="store_true")
    p.add_argument("--sample_frac", type=float, default=None)
    p.add_argument("--max_rows", type=int, default=None)

    p.add_argument("--model_name", choices=["logreg", "rf"], default="logreg")
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--random_state", type=int, default=42)

    # cost params
    p.add_argument("--inspection_cost", type=float, default=500.0)
    p.add_argument("--planned_repair_cost", type=float, default=7000.0)
    p.add_argument("--failure_cost", type=float, default=25000.0)
    p.add_argument("--threshold_grid_size", type=int, default=201)
    return p


def main():
    args = build_parser().parse_args()

    out = build_training_frame(
        data_dir=Path(args.data_dir),
        horizon_days=args.horizon_days,
        sample_frac=args.sample_frac,
        max_rows=args.max_rows,
        censor_unlabelable=not args.no_censor,
    )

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

    save_artifacts(art, models_dir=args.models_dir, outputs_dir=args.outputs_dir)

    print("\n=== TRAIN DONE ===")
    print(json.dumps(art.metrics, indent=2))
    print("\nConfusion matrix (test):")
    print(art.confusion_df)


if __name__ == "__main__":
    main()
