from __future__ import annotations

from pathlib import Path
import argparse
import json

import joblib

from src.components.data_transformation import build_prediction_frame


def run_predict(
    data_dir: Path,
    model_path: Path,
    output_path: Path,
    inspection_file: str,
) -> int:
    output = build_prediction_frame(data_dir=data_dir, inspection_file=inspection_file)
    model = joblib.load(model_path)

    proba = model.predict_proba(output.features)[:, 1]
    preds = (proba >= 0.5).astype(int)

    out = output.full_frame.copy()
    out["risk_score"] = proba
    out["predicted_label"] = preds

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output_path, index=False)

    summary = {
        "rows": int(len(out)),
        "positive_rate_pred": float(out["predicted_label"].mean()),
    }
    print("Predictions saved:", output_path)
    print(json.dumps(summary, indent=2))
    return 0


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate leak risk predictions.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Path to data directory containing parquet files.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("artifacts/model.joblib"),
        help="Path to trained model.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("artifacts/predictions.parquet"),
        help="Where to save predictions parquet.",
    )
    parser.add_argument(
        "--inspection-file",
        type=str,
        default="tank_inspection_history.parquet",
        help="Inspection parquet file to score.",
    )
    return parser


def main():
    parser = _build_arg_parser()
    args = parser.parse_args()
    run_predict(
        data_dir=args.data_dir,
        model_path=args.model_path,
        output_path=args.output_path,
        inspection_file=args.inspection_file,
    )


if __name__ == "__main__":
    main()
