# file: predict.py
import argparse
import pandas as pd
import joblib

KEYS = ["client_id", "site_id", "tank_id"]


def main(
    data_dir: str,
    model_path: str,
    out_path: str,
    as_of_date: pd.Timestamp,
    horizon_days: int,
):
    inspections = pd.read_parquet(f"{data_dir}/tank_inspection_history.parquet").copy()
    tanks = pd.read_parquet(f"{data_dir}/tank_master.parquet").copy()
    leaks = pd.read_parquet(f"{data_dir}/tank_leaks_training.parquet").copy()

    inspections["inspection_date"] = pd.to_datetime(inspections["inspection_date"], errors="coerce")
    tanks["install_date"] = pd.to_datetime(tanks["install_date"], errors="coerce")
    leaks["leak_date"] = pd.to_datetime(leaks["leak_date"], errors="coerce")

    inspections = inspections.dropna(subset=["inspection_date"]).copy()
    leaks = leaks.dropna(subset=["leak_date"]).copy()

    # As-of filtering
    inspections = inspections[inspections["inspection_date"] <= as_of_date].copy()
    leaks = leaks[leaks["leak_date"] <= as_of_date].copy()

    if len(inspections) == 0:
        raise ValueError(f"No inspections found on or before as_of_date={as_of_date.date()}")

    # Sort inspections and compute prev inspection date
    inspections = inspections.sort_values(KEYS + ["inspection_date"], kind="mergesort")
    inspections["prev_inspection_date"] = inspections.groupby(KEYS)["inspection_date"].shift(1)

    # Latest inspection per tank as-of
    latest = inspections.groupby(KEYS, as_index=False).tail(1).copy()

    # Compute last leak date as-of INSPECTION DATE (no leakage)
    leaks = leaks.drop_duplicates(subset=KEYS + ["leak_date"])
    leaks_sorted = (
        leaks.rename(columns={"leak_date": "last_leak_date"})
            .sort_values(["last_leak_date"] + KEYS, kind="mergesort")
            .reset_index(drop=True)
    )

    latest = (
        latest.sort_values(["inspection_date"] + KEYS, kind="mergesort")
              .reset_index(drop=True)
    )

    latest = pd.merge_asof(
        latest,
        leaks_sorted,
        left_on="inspection_date",
        right_on="last_leak_date",
        by=KEYS,
        direction="backward",
        allow_exact_matches=True,
    )

    # Join tank metadata
    df = latest.merge(
        tanks,
        on=KEYS,
        how="left",
        validate="m:1",
    )

    # Features
    df["tank_age_days"] = (df["inspection_date"] - df["install_date"]).dt.days

    df["days_since_last_leak"] = (df["inspection_date"] - df["last_leak_date"]).dt.days
    df["days_since_last_leak"] = df["days_since_last_leak"].fillna(df["tank_age_days"])

    df["days_since_last_inspection"] = (df["inspection_date"] - df["prev_inspection_date"]).dt.days
    df["days_since_last_inspection"] = df["days_since_last_inspection"].fillna(df["tank_age_days"])

    features = [
        # numeric
        "air_temp_f",
        "ground_temp_f",
        "inventory_variance_gpd",
        "tank_age_days",
        "days_since_last_leak",
        "days_since_last_inspection",
        # categorical
        "corrosion_severity_code",
        "atg_test_result_code",
        "secondary_containment_compromised",
        "inspection_result_code",
        "corrective_action_required",
        "double_walled",
        "has_automatic_tank_gauge",
        "product_code",
        "material_code",
    ]

    missing = [c for c in features if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns for prediction: {missing}")

    model = joblib.load(model_path)
    df["risk_score"] = model.predict_proba(df[features])[:, 1]

    out = df[["client_id", "site_id", "tank_id", "inspection_event_id", "inspection_date"]].copy()
    out["as_of_date"] = as_of_date
    out["horizon_days"] = horizon_days
    out["risk_score"] = df["risk_score"]
    out["risk_percent"] = out["risk_score"] * 100.0

    out.to_parquet(out_path, index=False)

    print(f"As-of date: {as_of_date.date()}")
    print(f"Tanks scored: {len(out)}")
    print(out["risk_score"].describe())
    print(f"Wrote predictions to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--as-of-date", required=True)
    parser.add_argument("--horizon-days", type=int, default=120)
    args = parser.parse_args()

    main(
        data_dir=args.data_dir,
        model_path=args.model_path,
        out_path=args.out,
        as_of_date=pd.to_datetime(args.as_of_date),
        horizon_days=args.horizon_days,
    )
