from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.components.data_transformation import build_prediction_frame


DEFAULT_ID_COLS = ["inspection_event_id", "inspection_date", "client_id", "site_id", "tank_id"]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate leak predictions using a saved model bundle")

    # Paths
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--models_dir", type=str, default="models")
    p.add_argument("--outputs_dir", type=str, default="outputs")

    # Which model to use
    p.add_argument(
        "--bundle",
        choices=["baseline", "best", "custom"],
        default="best",
        help="Which model bundle to load: baseline_model.pkl, best_model.pkl, or custom path.",
    )
    p.add_argument(
        "--bundle_path",
        type=str,
        default=None,
        help="Used only when --bundle custom. Example: models/model.pkl",
    )

    # Optional: override inspection file (if you ever have a different parquet)
    p.add_argument("--inspection_file", type=str, default="tank_inspection_history.parquet")

    # Performance options
    p.add_argument("--sample_frac", type=float, default=None, help="Sample fraction for faster dev (e.g., 0.1)")
    p.add_argument("--max_rows", type=int, default=None, help="Hard cap rows for faster dev (e.g., 50000)")

    return p


def resolve_bundle_path(args) -> Path:
    models_dir = Path(args.models_dir)
    if args.bundle == "baseline":
        return models_dir / "baseline_model.pkl"
    if args.bundle == "best":
        return models_dir / "best_model.pkl"
    if args.bundle == "custom":
        if not args.bundle_path:
            raise ValueError("When --bundle custom, you must provide --bundle_path")
        return Path(args.bundle_path)
    raise ValueError(f"Unknown bundle choice: {args.bundle}")


def main() -> None:
    args = build_parser().parse_args()

    data_dir = Path(args.data_dir)
    outputs_dir = Path(args.outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    bundle_path = resolve_bundle_path(args)
    if not bundle_path.exists():
        raise FileNotFoundError(f"Missing model bundle: {bundle_path.resolve()}")

    bundle = joblib.load(bundle_path)
    pipe = bundle["model"]
    thr = float(bundle["threshold"])
    id_cols = bundle.get("id_cols", DEFAULT_ID_COLS)
    tag = bundle.get("tag", bundle_path.stem)

    # Build features for prediction
    out = build_prediction_frame(
        data_dir=data_dir,
        inspection_file=args.inspection_file,
    )

    X_full = out.features.copy()

    # Optional sampling
    if args.sample_frac is not None and 0 < args.sample_frac < 1:
        X_full = X_full.sample(frac=args.sample_frac, random_state=42).copy()

    if args.max_rows is not None and args.max_rows > 0 and len(X_full) > args.max_rows:
        X_full = X_full.sample(n=args.max_rows, random_state=42).copy()

    X_model = X_full.drop(columns=[c for c in id_cols if c in X_full.columns]).copy()

    # Predict probabilities + decisions
    probs = pipe.predict_proba(X_model)[:, 1]
    preds = (probs >= thr).astype(int)

    # Assemble output
    keep_cols = [c for c in id_cols if c in X_full.columns]
    pred_df = X_full[keep_cols].copy() if keep_cols else pd.DataFrame(index=X_full.index)

    pred_df["leak_probability"] = probs
    pred_df["predicted_leak"] = preds
    pred_df["threshold_used"] = thr

    out_csv = outputs_dir / f"predictions_{tag}.csv"
    pred_df.to_csv(out_csv, index=False)

    summary = {
        "bundle": str(bundle_path),
        "tag": tag,
        "threshold_used": thr,
        "n_rows_scored": int(len(pred_df)),
        "n_predicted_leak": int(pred_df["predicted_leak"].sum()),
        "predicted_leak_rate": float(pred_df["predicted_leak"].mean()) if len(pred_df) else float("nan"),
        "prob_min": float(np.min(probs)) if len(probs) else float("nan"),
        "prob_mean": float(np.mean(probs)) if len(probs) else float("nan"),
        "prob_max": float(np.max(probs)) if len(probs) else float("nan"),
        "output_csv": str(out_csv),
    }

    out_json = outputs_dir / f"prediction_summary_{tag}.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== PREDICT DONE ===")
    print(f"Bundle: {bundle_path.resolve()}")
    print(f"Saved:  {out_csv.resolve()}")
    print(f"Saved:  {out_json.resolve()}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
