from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.components.data_ingestion import load_raw_tables


KEYS = ["client_id", "site_id", "tank_id"]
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
    for col in cols:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def _coerce_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for col in cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _cap_outliers_iqr(df: pd.DataFrame, cols: list[str], k: float = 1.5) -> pd.DataFrame:
    for col in cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lo = q1 - k * iqr
        hi = q3 + k * iqr
        df[col] = df[col].clip(lo, hi)
    return df


def _fill_median(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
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
    for col in KEYS:
        df[col] = df[col].astype("object")
        leaks[col] = leaks[col].astype("object")
        tanks[col] = tanks[col].astype("object")

    df["inspection_date"] = pd.to_datetime(df["inspection_date"], errors="coerce")
    tanks["install_date"] = pd.to_datetime(tanks["install_date"], errors="coerce")

    df = df.merge(
        tanks,
        on=KEYS,
        how="left",
        validate="m:1",
    )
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

    df = df.sort_values(KEYS + ["inspection_date"], kind="mergesort").copy()
    df["prev_inspection_date"] = df.groupby(KEYS)["inspection_date"].shift(1)
    left = df.sort_values(["inspection_date"] + KEYS, kind="mergesort").reset_index(
        drop=True
    )
    right = (
        leaks.rename(columns={"leak_date": "last_leak_date"})
        .sort_values(["last_leak_date"] + KEYS, kind="mergesort")
        .reset_index(drop=True)
    )

    left = pd.merge_asof(
        left,
        right,
        left_on="inspection_date",
        right_on="last_leak_date",
        by=KEYS,
        direction="backward",
        allow_exact_matches=True,
    )

    df = left.copy()

    df["install_date"] = pd.to_datetime(df["install_date"], errors="coerce")
    df["effective_install_date"] = df["install_date"]
    mask = df["last_leak_date"].notna() & (df["last_leak_date"] > df["install_date"])
    df.loc[mask, "effective_install_date"] = df.loc[mask, "last_leak_date"]
    df["tank_age_days"] = (df["inspection_date"] - df["effective_install_date"]).dt.days
    df["tank_age_days"] = df["tank_age_days"].clip(lower=0)

    df["days_since_last_leak"] = (
        df["inspection_date"] - df["last_leak_date"]
    ).dt.days
    df["days_since_last_leak"] = df["days_since_last_leak"].fillna(df["tank_age_days"])
    df["days_since_last_inspection"] = (
        df["inspection_date"] - df["prev_inspection_date"]
    ).dt.days
    df["days_since_last_inspection"] = df["days_since_last_inspection"].fillna(
        df["tank_age_days"]
    )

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
) -> TransformationOutput:
    tables = load_raw_tables(data_dir)

    clients = tables["clients"].drop_duplicates(subset=["client_id"]).copy()
    sites = tables["sites"].drop_duplicates(subset=["site_id"]).copy()
    tanks = tables["tanks"].copy()
    inspections = tables["inspections"].copy()
    leaks = tables["leaks"].copy()

    for col in ["client_id", "site_id", "tank_id", "product_code", "material_code"]:
        tanks[col] = tanks[col].astype("object")

    if "corrosion_severity_code" in inspections.columns:
        inspections["corrosion_severity_code"] = inspections[
            "corrosion_severity_code"
        ].astype("object")
    if "atg_test_result_code" in inspections.columns:
        inspections["atg_test_result_code"] = inspections[
            "atg_test_result_code"
        ].astype("object")
    if "inspection_result_code" in inspections.columns:
        inspections["inspection_result_code"] = inspections[
            "inspection_result_code"
        ].astype("object")
    if "leak_detection_functional" in inspections.columns:
        inspections["leak_detection_functional"] = inspections[
            "leak_detection_functional"
        ].astype("boolean")

    inspections = _coerce_dates(inspections, ["inspection_date"])
    num_cols = ["air_temp_f", "ground_temp_f", "inventory_variance_gpd"]
    inspections = _coerce_numeric(inspections, num_cols)
    inspections = _cap_outliers_iqr(inspections, num_cols, k=1.5)
    inspections = _fill_median(inspections, num_cols)
    inspections = inspections.dropna(
        subset=["inspection_event_id", "inspection_date"]
    ).copy()
    inspections = inspections.drop_duplicates(subset=INSPECTION_KEYS).copy()

    leaks = _coerce_dates(leaks, ["leak_date"])
    leaks = leaks.dropna(subset=["leak_date"]).copy()
    leaks = leaks.drop_duplicates(subset=KEYS + ["leak_date"]).copy()

    inspections = inspections[
        inspections["tank_id"].isin(tanks["tank_id"])
    ].copy()

    if sample_frac is not None and 0 < sample_frac < 1:
        inspections = inspections.sample(frac=sample_frac, random_state=42)

    if max_rows is not None and max_rows > 0 and len(inspections) > max_rows:
        inspections = inspections.sample(n=max_rows, random_state=42)

    left = inspections.sort_values(["inspection_date"] + KEYS, kind="mergesort").reset_index(
        drop=True
    )
    right_fwd = (
        leaks.rename(columns={"leak_date": "next_leak_date"})
        .sort_values(["next_leak_date"] + KEYS, kind="mergesort")
        .reset_index(drop=True)
    )

    df = pd.merge_asof(
        left,
        right_fwd,
        left_on="inspection_date",
        right_on="next_leak_date",
        by=KEYS,
        direction="forward",
        allow_exact_matches=False,
    )
    df["leak"] = (
        df["next_leak_date"].notna()
        & (df["next_leak_date"] <= df["inspection_date"] + pd.Timedelta(days=horizon_days))
    ).astype(int)

    df, feature_columns, cat_cols, num_cols, bool_cols = _engineer_features(
        df=df,
        leaks=leaks,
        tanks=tanks,
        sites=sites,
        clients=clients,
    )

    df = df.drop_duplicates(subset=INSPECTION_KEYS).copy()

    features = df[feature_columns].copy()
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
    tables = load_raw_tables(data_dir)

    clients = tables["clients"].drop_duplicates(subset=["client_id"]).copy()
    sites = tables["sites"].drop_duplicates(subset=["site_id"]).copy()
    tanks = tables["tanks"].copy()
    leaks = tables["leaks"].copy()

    inspections = pd.read_parquet(Path(data_dir) / inspection_file)

    for col in ["client_id", "site_id", "tank_id", "product_code", "material_code"]:
        tanks[col] = tanks[col].astype("object")

    if "corrosion_severity_code" in inspections.columns:
        inspections["corrosion_severity_code"] = inspections[
            "corrosion_severity_code"
        ].astype("object")
    if "atg_test_result_code" in inspections.columns:
        inspections["atg_test_result_code"] = inspections[
            "atg_test_result_code"
        ].astype("object")
    if "inspection_result_code" in inspections.columns:
        inspections["inspection_result_code"] = inspections[
            "inspection_result_code"
        ].astype("object")
    if "leak_detection_functional" in inspections.columns:
        inspections["leak_detection_functional"] = inspections[
            "leak_detection_functional"
        ].astype("boolean")

    inspections = _coerce_dates(inspections, ["inspection_date"])
    num_cols = ["air_temp_f", "ground_temp_f", "inventory_variance_gpd"]
    inspections = _coerce_numeric(inspections, num_cols)
    inspections = _cap_outliers_iqr(inspections, num_cols, k=1.5)
    inspections = _fill_median(inspections, num_cols)
    inspections = inspections.dropna(
        subset=["inspection_event_id", "inspection_date"]
    ).copy()
    inspections = inspections.drop_duplicates(subset=INSPECTION_KEYS).copy()

    leaks = _coerce_dates(leaks, ["leak_date"])
    leaks = leaks.dropna(subset=["leak_date"]).copy()
    leaks = leaks.drop_duplicates(subset=KEYS + ["leak_date"]).copy()

    df = inspections.copy()
    df, feature_columns, cat_cols, num_cols, bool_cols = _engineer_features(
        df=df,
        leaks=leaks,
        tanks=tanks,
        sites=sites,
        clients=clients,
    )

    features = df[feature_columns].copy()
    labels = pd.Series(np.zeros(len(df), dtype=int))

    return TransformationOutput(
        features=features,
        labels=labels,
        full_frame=df,
        feature_columns=feature_columns,
        categorical_columns=cat_cols,
        numeric_columns=(num_cols + bool_cols),
    )
