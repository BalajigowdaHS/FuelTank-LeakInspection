# file: build_training_events.py
import pandas as pd

HORIZON_DAYS = 120
KEYS = ["client_id", "site_id", "tank_id"]


def main(
    data_dir: str = "data",
    out_path: str = "outputs/training_events.parquet",
):
    inspections = pd.read_parquet(f"{data_dir}/tank_inspection_history.parquet").copy()
    leaks = pd.read_parquet(f"{data_dir}/tank_leaks_training.parquet").copy()
    tanks = pd.read_parquet(f"{data_dir}/tank_master.parquet").copy()

    # --- Dates ---
    inspections["inspection_date"] = pd.to_datetime(inspections["inspection_date"], errors="coerce")
    leaks["leak_date"] = pd.to_datetime(leaks["leak_date"], errors="coerce")
    tanks["install_date"] = pd.to_datetime(tanks["install_date"], errors="coerce")

    # Drop invalid dates if any (rare, but avoids merge_asof crashes)
    inspections = inspections.dropna(subset=["inspection_date"]).copy()
    leaks = leaks.dropna(subset=["leak_date"]).copy()

    # Deduplicate leaks
    leaks = leaks.drop_duplicates(subset=KEYS + ["leak_date"])

    # --- Right-censoring / labelability filter ---
    max_leak_date = leaks["leak_date"].max()
    labelable_cutoff = max_leak_date - pd.Timedelta(days=HORIZON_DAYS)
    inspections = inspections[inspections["inspection_date"] <= labelable_cutoff].copy()

    if len(inspections) == 0:
        raise ValueError("No labelable inspections after censoring filter. Check leak date range.")

    # Previous inspection date — needs per-tank sorting, but not for merge_asof
    inspections = inspections.sort_values(KEYS + ["inspection_date"], kind="mergesort")
    inspections["prev_inspection_date"] = inspections.groupby(KEYS)["inspection_date"].shift(1)

    # --- Prepare globally-sorted frames for merge_asof ---
    # IMPORTANT: merge_asof needs the ON key to be globally sorted.
    left = inspections.sort_values(["inspection_date"] + KEYS, kind="mergesort").reset_index(drop=True)

    right_back = (
        leaks.rename(columns={"leak_date": "last_leak_date"})
            .sort_values(["last_leak_date"] + KEYS, kind="mergesort")
            .reset_index(drop=True)
    )

    # Last leak date as-of inspection
    left = pd.merge_asof(
        left,
        right_back,
        left_on="inspection_date",
        right_on="last_leak_date",
        by=KEYS,
        direction="backward",
        allow_exact_matches=True,
    )

    right_fwd = (
        leaks.rename(columns={"leak_date": "next_leak_date"})
            .sort_values(["next_leak_date"] + KEYS, kind="mergesort")
            .reset_index(drop=True)
    )

    # Next leak date after inspection (forward) for labeling
    left = left.sort_values(["inspection_date"] + KEYS, kind="mergesort").reset_index(drop=True)

    df = pd.merge_asof(
        left,
        right_fwd,
        left_on="inspection_date",
        right_on="next_leak_date",
        by=KEYS,
        direction="forward",
        allow_exact_matches=False,  
    )

    # --- Join tank metadata ---
    df = df.merge(
        tanks,
        on=KEYS,
        how="left",
        validate="m:1",
    )

    # --- Features ---
    df["tank_age_days"] = (df["inspection_date"] - df["install_date"]).dt.days

    df["days_since_last_leak"] = (df["inspection_date"] - df["last_leak_date"]).dt.days
    df["days_since_last_leak"] = df["days_since_last_leak"].fillna(df["tank_age_days"])

    df["days_since_last_inspection"] = (df["inspection_date"] - df["prev_inspection_date"]).dt.days
    df["days_since_last_inspection"] = df["days_since_last_inspection"].fillna(df["tank_age_days"])

    # --- Label ---
    df["label"] = (
        df["next_leak_date"].notna()
        & (df["next_leak_date"] <= df["inspection_date"] + pd.Timedelta(days=HORIZON_DAYS))
    ).astype(int)

    # One row per inspection event
    df = df.drop_duplicates(subset=["inspection_event_id"]).copy()

    df.to_parquet(out_path, index=False)
    print(f"Wrote {out_path}")
    print("Positive rate:", df["label"].mean())
    print("Rows:", len(df))


if __name__ == "__main__":
    main()
