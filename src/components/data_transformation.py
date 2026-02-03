from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.components.data_ingestion import load_tables as load_raw_tables


LEAK_KEYS = ["client_id", "site_id", "tank_id"]
INSPECTION_KEYS = ["inspection_event_id", "tank_id"]


@dataclass
class TransformationOutput:
    features: pd.DataFrame
    labels: pd.Series
    full_frame: pd.DataFrame
    feature_columns: list
    categorical_columns: list
    numeric_columns: list


def _coerce_dates(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    for col in cols:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def _coerce_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    for col in cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _cap_outliers_iqr(df: pd.DataFrame, cols: list[str], k: float = 1.5) -> pd.DataFrame:
    df = df.copy()
    for col in cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lo = q1 - k * iqr
        hi = q3 + k * iqr
        df[col] = df[col].clip(lo, hi)
    return df


def _fill_median(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    for col in cols:
        df[col] = df[col].fillna(df[col].median())
    return df


def _engineer_features(
    df: pd.DataFrame,
    leaks: pd.DataFrame,
    tanks: pd.DataFrame,
    sites: pd.DataFrame,
    clients: pd.DataFrame,
) -> tuple[pd.DataFrame, list, list, list, list]:
    df = df.copy()
    leaks = leaks.copy()
    tanks = tanks.copy()

    # Ensure keys align as objects
    for col in LEAK_KEYS:
        df[col] = df[col].astype("object")
        leaks[col] = leaks[col].astype("object")
        tanks[col] = tanks[col].astype("object")

    df["inspection_date"] = pd.to_datetime(df["inspection_date"], errors="coerce")
    tanks["install_date"] = pd.to_datetime(tanks["install_date"], errors="coerce")

    # Merge static tank attributes
    df = df.merge(
        tanks,
        on=LEAK_KEYS,
        how="left",
        validate="m:1",
    )
    # Merge site + client attributes
    df = df.merge(
        sites[["site_id", "site_state", "latitude", "longitude"]],
        on="site_id",
        how="left",
    )
    df = df.merge(
        clients[["client_id", "company_state"]],
        on="client_id",
        how="left",
    )

    # Previous inspection date
    df = df.sort_values(LEAK_KEYS + ["inspection_date"], kind="mergesort").copy()
    df["prev_inspection_date"] = df.groupby(LEAK_KEYS)["inspection_date"].shift(1)

    # Last leak date (backward asof)
    left = df.sort_values(["inspection_date"] + LEAK_KEYS, kind="mergesort").reset_index(drop=True)
    right = (
        leaks.rename(columns={"leak_date": "last_leak_date"})
        .sort_values(["last_leak_date"] + LEAK_KEYS, kind="mergesort")
        .reset_index(drop=True)
    )

    left = pd.merge_asof(
        left,
        right,
        left_on="inspection_date",
        right_on="last_leak_date",
        by=LEAK_KEYS,
        direction="backward",
        allow_exact_matches=True,
    )

    df = left.copy()

    # Effective install date: if last leak is after install, treat "age since last leak"
    df["install_date"] = pd.to_datetime(df["install_date"], errors="coerce")
    df["effective_install_date"] = df["install_date"]
    mask = df["last_leak_date"].notna() & (df["last_leak_date"] > df["install_date"])
    df.loc[mask, "effective_install_date"] = df.loc[mask, "last_leak_date"]

    df["tank_age_days"] = (df["inspection_date"] - df["effective_install_date"]).dt.days
    df["tank_age_days"] = df["tank_age_days"].clip(lower=0)

    df["days_since_last_leak"] = (df["inspection_date"] - df["last_leak_date"]).dt.days
    df["days_since_last_leak"] = df["days_since_last_leak"].fillna(df["tank_age_days"])

    df["days_since_last_inspection"] = (df["inspection_date"] - df["prev_inspection_date"]).dt.days
    df["days_since_last_inspection"] = df["days_since_last_inspection"].fillna(df["tank_age_days"])

    # Numeric / boolean / categorical features
    num_cols = [
        "air_temp_f",
        "ground_temp_f",
        "inventory_variance_gpd",
        "tank_age_days",
        "days_since_last_inspection",
        "days_since_last_leak",
        "latitude",
        "longitude",
    ]
    bool_cols = [
        "double_walled",
        "has_automatic_tank_gauge",
        "secondary_containment_compromised",
        "leak_detection_functional",
        "corrective_action_required",
    ]
    cat_cols = [
        "product_code",
        "material_code",
        "corrosion_severity_code",
        "atg_test_result_code",
        "inspection_result_code",
        "site_state",
        "company_state",
    ]

    for col in num_cols:
        df[col] = df[col].astype(float)

    for col in bool_cols:
        # Booleans: fill missing as False and cast to int (0/1)
        df[col] = df[col].fillna(False).astype(int)

    for col in cat_cols:
        df[col] = df[col].astype("object")

    feature_columns = num_cols + bool_cols + cat_cols

    return df, feature_columns, cat_cols, num_cols, bool_cols


def build_training_frame(
    data_dir: Path,
    horizon_days: int = 120,
    sample_frac: float | None = None,
    max_rows: int | None = None,
    censor_unlabelable: bool = True,
) -> TransformationOutput:
    """
    Build labeled training frame:
      - label=1 if leak occurs within horizon_days after inspection_date
      - optional censoring to avoid labeling inspections that can't observe full horizon window
    """
    tables = load_raw_tables(data_dir)

    clients = tables["clients"].drop_duplicates(subset=["client_id"]).copy()
    sites = tables["sites"].drop_duplicates(subset=["site_id"]).copy()
    tanks = tables["tanks"].copy()
    inspections = tables["inspections"].copy()
    leaks = tables["leaks"].copy()

    # Ensure some tank cols are categorical objects
    for col in ["client_id", "site_id", "tank_id", "product_code", "material_code"]:
        if col in tanks.columns:
            tanks[col] = tanks[col].astype("object")

    # Ensure inspection codes are categorical
    for c in ["corrosion_severity_code", "atg_test_result_code", "inspection_result_code"]:
        if c in inspections.columns:
            inspections[c] = inspections[c].astype("object")

    if "leak_detection_functional" in inspections.columns:
        inspections["leak_detection_functional"] = inspections["leak_detection_functional"].astype("boolean")

    # Clean inspection dates + numeric fields
    inspections = _coerce_dates(inspections, ["inspection_date"])
    num_cols_raw = ["air_temp_f", "ground_temp_f", "inventory_variance_gpd"]
    inspections = _coerce_numeric(inspections, num_cols_raw)
    inspections = _cap_outliers_iqr(inspections, num_cols_raw, k=1.5)
    inspections = _fill_median(inspections, num_cols_raw)

    inspections = inspections.dropna(subset=["inspection_event_id", "inspection_date"]).copy()
    inspections = inspections.drop_duplicates(subset=INSPECTION_KEYS).copy()

    # Clean leaks
    leaks = _coerce_dates(leaks, ["leak_date"])
    leaks = leaks.dropna(subset=["leak_date"]).copy()
    leaks = leaks.drop_duplicates(subset=LEAK_KEYS + ["leak_date"]).copy()

    # Censor inspections that can't "see" full horizon into the future
    if censor_unlabelable and len(leaks) > 0:
        max_leak_date = leaks["leak_date"].max()
        labelable_cutoff = max_leak_date - pd.Timedelta(days=horizon_days)
        inspections = inspections[inspections["inspection_date"] <= labelable_cutoff].copy()

    # Keep only tanks that exist in tank_master
    inspections = inspections[inspections["tank_id"].isin(tanks["tank_id"])].copy()

    # Optional sampling
    if sample_frac is not None and 0 < sample_frac < 1:
        inspections = inspections.sample(frac=sample_frac, random_state=42)

    if max_rows is not None and max_rows > 0 and len(inspections) > max_rows:
        inspections = inspections.sample(n=max_rows, random_state=42)

    # Forward asof join to get next leak date per inspection
    left = inspections.sort_values(["inspection_date"] + LEAK_KEYS, kind="mergesort").reset_index(drop=True)
    right_fwd = (
        leaks.rename(columns={"leak_date": "next_leak_date"})
        .sort_values(["next_leak_date"] + LEAK_KEYS, kind="mergesort")
        .reset_index(drop=True)
    )

    df = pd.merge_asof(
        left,
        right_fwd,
        left_on="inspection_date",
        right_on="next_leak_date",
        by=LEAK_KEYS,
        direction="forward",
        allow_exact_matches=False,
    )

    df["leak"] = (
        df["next_leak_date"].notna()
        & (df["next_leak_date"] <= df["inspection_date"] + pd.Timedelta(days=horizon_days))
    ).astype(int)

    # Feature engineering (adds last leak date, tank age, etc.)
    df, feature_columns, cat_cols, num_cols, bool_cols = _engineer_features(
        df=df,
        leaks=leaks,
        tanks=tanks,
        sites=sites,
        clients=clients,
    )

    df = df.drop_duplicates(subset=INSPECTION_KEYS).copy()

    # Include identifiers in features for traceability
    id_cols = ["inspection_event_id", "inspection_date"] + LEAK_KEYS
    features = df[id_cols + feature_columns].copy()
    labels = df["leak"].copy()

    return TransformationOutput(
        features=features,
        labels=labels,
        full_frame=df,
        feature_columns=feature_columns,
        categorical_columns=cat_cols,
        numeric_columns=(num_cols + bool_cols),
    )


def build_prediction_frame(
    data_dir: Path,
    inspection_file: str = "tank_inspection_history.parquet",
) -> TransformationOutput:
    """
    Build features for prediction (no labels).
    """
    tables = load_raw_tables(data_dir)

    clients = tables["clients"].drop_duplicates(subset=["client_id"]).copy()
    sites = tables["sites"].drop_duplicates(subset=["site_id"]).copy()
    tanks = tables["tanks"].copy()
    leaks = tables["leaks"].copy()

    inspections = pd.read_parquet(Path(data_dir) / inspection_file)

    for col in ["client_id", "site_id", "tank_id", "product_code", "material_code"]:
        if col in tanks.columns:
            tanks[col] = tanks[col].astype("object")

    for c in ["corrosion_severity_code", "atg_test_result_code", "inspection_result_code"]:
        if c in inspections.columns:
            inspections[c] = inspections[c].astype("object")

    if "leak_detection_functional" in inspections.columns:
        inspections["leak_detection_functional"] = inspections["leak_detection_functional"].astype("boolean")

    inspections = _coerce_dates(inspections, ["inspection_date"])
    num_cols_raw = ["air_temp_f", "ground_temp_f", "inventory_variance_gpd"]
    inspections = _coerce_numeric(inspections, num_cols_raw)
    inspections = _cap_outliers_iqr(inspections, num_cols_raw, k=1.5)
    inspections = _fill_median(inspections, num_cols_raw)

    inspections = inspections.dropna(subset=["inspection_event_id", "inspection_date"]).copy()
    inspections = inspections.drop_duplicates(subset=INSPECTION_KEYS).copy()

    leaks = _coerce_dates(leaks, ["leak_date"])
    leaks = leaks.dropna(subset=["leak_date"]).copy()
    leaks = leaks.drop_duplicates(subset=LEAK_KEYS + ["leak_date"]).copy()

    df = inspections.copy()
    df, feature_columns, cat_cols, num_cols, bool_cols = _engineer_features(
        df=df,
        leaks=leaks,
        tanks=tanks,
        sites=sites,
        clients=clients,
    )

    # Include identifiers here too, so predictions can be traced back
    id_cols = ["inspection_event_id", "inspection_date"] + LEAK_KEYS
    features = df[id_cols + feature_columns].copy()
    labels = pd.Series(np.zeros(len(df), dtype=int))

    return TransformationOutput(
        features=features,
        labels=labels,
        full_frame=df,
        feature_columns=feature_columns,
        categorical_columns=cat_cols,
        numeric_columns=(num_cols + bool_cols),
    )
