from __future__ import annotations

import argparse
from pathlib import Path

from src.pipeline.train_pipeline import run_train
from src.pipeline.predict_pipeline import run_predict


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Titan DS assessment CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="Train model and save artifacts.")
    train.add_argument("--data-dir", type=Path, default=Path("data"))
    train.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    train.add_argument("--horizon-days", type=int, default=120)

    predict = sub.add_parser("predict", help="Generate predictions.")
    predict.add_argument("--data-dir", type=Path, default=Path("data"))
    predict.add_argument("--model-path", type=Path, default=Path("artifacts/model.joblib"))
    predict.add_argument("--output-path", type=Path, default=Path("artifacts/predictions.parquet"))
    predict.add_argument("--inspection-file", type=str, default="tank_inspection_history.parquet")

    return parser


def main():
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "train":
        run_train(args.data_dir, args.output_dir, args.horizon_days)
    elif args.command == "predict":
        run_predict(args.data_dir, args.model_path, args.output_path, args.inspection_file)


if __name__ == "__main__":
    main()
