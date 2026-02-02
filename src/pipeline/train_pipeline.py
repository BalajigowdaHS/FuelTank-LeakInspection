from __future__ import annotations

from pathlib import Path
import argparse

from src.components.data_transformation import build_training_frame
from src.components.model_trainer import train_model
from src.logger import logging


def run_train(data_dir: Path, output_dir: Path, horizon_days: int) -> int:
    output = build_training_frame(data_dir=data_dir, horizon_days=horizon_days)

    artifacts = train_model(
        features=output.features,
        labels=output.labels,
        full_frame=output.full_frame,
        categorical_columns=output.categorical_columns,
        numeric_columns=output.numeric_columns,
        output_dir=output_dir,
        time_col="inspection_date",
    )

    logging.info("Training complete. Metrics: %s", artifacts.metrics)
    print("Training complete.")
    print(f"Model: {artifacts.model_path}")
    print(f"Metrics: {artifacts.metrics_path}")
    print(artifacts.metrics)
    return 0


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train leak prediction model.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Path to data directory containing parquet files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts"),
        help="Where to save model artifacts.",
    )
    parser.add_argument(
        "--horizon-days",
        type=int,
        default=120,
        help="Prediction horizon in days.",
    )
    return parser


def main():
    parser = _build_arg_parser()
    args = parser.parse_args()
    run_train(args.data_dir, args.output_dir, args.horizon_days)


if __name__ == "__main__":
    main()
