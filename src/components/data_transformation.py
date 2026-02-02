from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from src.components.data_ingestion import load_raw_tables
from src.exception import CustomException
from src.logger import logging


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


def _add_missing_flags(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for col in cols:
        df[f"{col}_missing"] = df[col].isna().astype(int)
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

    df["install_date"] = pd.to_datetime(df["install_date"], errors="coerce")
    df["tank_age_days"] = (df["inspection_date"] - df["install_date"]).dt.days

    df = df.sort_values(KEYS + ["inspection_date"], kind="mergesort").copy()
    df["prev_inspection_date"] = df.groupby(KEYS)["inspection_date"].shift(1)
    df["days_since_last_inspection"] = (
        df["inspection_date"] - df["prev_inspection_date"]
    ).dt.days
    df["prev_inspection_missing"] = df["prev_inspection_date"].isna().astype(int)
    df["days_since_last_inspection"] = df["days_since_last_inspection"].fillna(365)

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
    df["days_since_last_leak"] = (
        df["inspection_date"] - df["last_leak_date"]
    ).dt.days
    df["last_leak_missing"] = df["last_leak_date"].isna().astype(int)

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
        "prev_inspection_missing",
        "last_leak_missing",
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

    df = _add_missing_flags(df, num_cols)
    df = _add_missing_flags(df, bool_cols)

    for col in num_cols:
        df[col] = df[col].astype(float)

    for col in bool_cols:
        df[col] = df[col].fillna(False).astype(int)

    for col in cat_cols:
        df[col] = df[col].astype("object")

    feature_columns = (
        num_cols
        + [f"{c}_missing" for c in num_cols]
        + bool_cols
        + [f"{c}_missing" for c in bool_cols]
        + cat_cols
    )

    return df, feature_columns, cat_cols, num_cols, bool_cols


def build_training_frame(
    data_dir: Path,
    horizon_days: int = 120,
    sample_frac: float | None = None,
) -> TransformationOutput:
    try:
        tables = load_raw_tables(data_dir)

        clients = tables["clients"].drop_duplicates(subset=["client_id"]).copy()
        sites = tables["sites"].drop_duplicates(subset=["site_id"]).copy()
        tanks = tables["tanks"].copy()
        inspections = tables["inspections"].copy()
        leaks = tables["leaks"].copy()

        for col in ["client_id", "site_id", "tank_id", "product_code", "material_code"]:
            tanks[col] = tanks[col].astype("object")

        inspections = _coerce_dates(inspections, ["inspection_date"])
        inspections = _coerce_numeric(
            inspections, ["air_temp_f", "ground_temp_f", "inventory_variance_gpd"]
        )
        inspections = inspections.dropna(
            subset=["inspection_event_id", "inspection_date"]
        ).copy()
        dup_inspections = inspections.duplicated(subset=INSPECTION_KEYS).sum()
        logging.info("Duplicate inspections on %s: %d", INSPECTION_KEYS, dup_inspections)
        inspections = inspections.drop_duplicates(subset=INSPECTION_KEYS).copy()

        leaks = _coerce_dates(leaks, ["leak_date"])
        leaks = leaks.dropna(subset=["leak_date"]).copy()
        dup_leaks = leaks.duplicated(subset=KEYS + ["leak_date"]).sum()
        logging.info("Duplicate leaks on %s: %d", KEYS + ["leak_date"], dup_leaks)
        leaks = leaks.drop_duplicates(subset=KEYS + ["leak_date"]).copy()

        inspections = inspections[
            inspections["tank_id"].isin(tanks["tank_id"])
        ].copy()

        max_leak_date = leaks["leak_date"].max()
        labelable_cutoff = max_leak_date - pd.Timedelta(days=horizon_days)
        ins_lab = inspections[inspections["inspection_date"] <= labelable_cutoff].copy()

        if ins_lab.empty:
            raise ValueError("No inspections left after right-censoring.")

        ins_lab["horizon_end"] = ins_lab["inspection_date"] + pd.Timedelta(
            days=horizon_days
        )

        merge_base = ins_lab[
            ["client_id", "site_id", "tank_id", "inspection_event_id", "inspection_date", "horizon_end"]
        ]
        merge_leaks = leaks[KEYS + ["leak_date"]]

        joined = merge_base.merge(merge_leaks, on=KEYS, how="left")
        joined["in_window"] = (
            (joined["leak_date"] > joined["inspection_date"])
            & (joined["leak_date"] <= joined["horizon_end"])
        )

        hits = joined[joined["in_window"]].copy()
        first_hit = (
            hits.sort_values("leak_date")
            .groupby(INSPECTION_KEYS, as_index=False)
            .first()[INSPECTION_KEYS + ["leak_date"]]
            .rename(columns={"leak_date": "leak_date_in_window"})
        )

        df = ins_lab.merge(first_hit, on=INSPECTION_KEYS, how="left")
        df["label"] = df["leak_date_in_window"].notna().astype(int)

        df, feature_columns, cat_cols, num_cols, bool_cols = _engineer_features(
            df=df,
            leaks=leaks,
            tanks=tanks,
            sites=sites,
            clients=clients,
        )

        df = df.drop_duplicates(subset=INSPECTION_KEYS).copy()

        if sample_frac is not None and 0 < sample_frac < 1:
            df = df.sample(frac=sample_frac, random_state=42)

        features = df[feature_columns].copy()
        labels = df["label"].copy()

        logging.info("Built training frame with %d rows", len(df))
        return TransformationOutput(
            features=features,
            labels=labels,
            full_frame=df,
            feature_columns=feature_columns,
            categorical_columns=cat_cols,
            numeric_columns=(
                num_cols
                + [f"{c}_missing" for c in num_cols]
                + bool_cols
                + [f"{c}_missing" for c in bool_cols]
            ),
        )
    except Exception as exc:
        logging.exception("Failed to build training frame")
        raise CustomException(exc, error_detail=sys)


def build_prediction_frame(
    data_dir: Path,
    inspection_file: str = "tank_inspection_history.parquet",
) -> TransformationOutput:
    try:
        tables = load_raw_tables(data_dir)

        clients = tables["clients"].drop_duplicates(subset=["client_id"]).copy()
        sites = tables["sites"].drop_duplicates(subset=["site_id"]).copy()
        tanks = tables["tanks"].copy()
        leaks = tables["leaks"].copy()

        inspections = pd.read_parquet(Path(data_dir) / inspection_file)

        for col in ["client_id", "site_id", "tank_id", "product_code", "material_code"]:
            tanks[col] = tanks[col].astype("object")

        inspections = _coerce_dates(inspections, ["inspection_date"])
        inspections = _coerce_numeric(
            inspections, ["air_temp_f", "ground_temp_f", "inventory_variance_gpd"]
        )
        inspections = inspections.dropna(
            subset=["inspection_event_id", "inspection_date"]
        ).copy()
        dup_inspections = inspections.duplicated(subset=INSPECTION_KEYS).sum()
        logging.info("Duplicate inspections on %s: %d", INSPECTION_KEYS, dup_inspections)
        inspections = inspections.drop_duplicates(subset=INSPECTION_KEYS).copy()

        leaks = _coerce_dates(leaks, ["leak_date"])
        leaks = leaks.dropna(subset=["leak_date"]).copy()
        dup_leaks = leaks.duplicated(subset=KEYS + ["leak_date"]).sum()
        logging.info("Duplicate leaks on %s: %d", KEYS + ["leak_date"], dup_leaks)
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
            numeric_columns=(
                num_cols
                + [f"{c}_missing" for c in num_cols]
                + bool_cols
                + [f"{c}_missing" for c in bool_cols]
            ),
        )
    except Exception as exc:
        logging.exception("Failed to build prediction frame")
        raise CustomException(exc, error_detail=sys)
