from pathlib import Path
import pandas as pd


REQUIRED_FILES = [
    "client_master.parquet",
    "site_master.parquet",
    "tank_master.parquet",
    "inspector_master.parquet",
    "tank_inspection_history.parquet",
    "tank_leaks_training.parquet",
    "product_enum.parquet",
    "material_enum.parquet",
    "inspection_result_enum.parquet",
    "atg_test_result_enum.parquet",
    "corrosion_severity_enum.parquet",
]


def load_tables(data_dir: Path | str) -> dict[str, pd.DataFrame]:
    """
    Load all required Titan assessment parquet tables.

    Returns dict of DataFrames keyed by logical table name.
    Fails fast if any required file is missing.
    """
    data_dir = Path(data_dir)

    missing = [f for f in REQUIRED_FILES if not (data_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing data files: {missing}")

    tables = {
        "clients": pd.read_parquet(data_dir / "client_master.parquet"),
        "sites": pd.read_parquet(data_dir / "site_master.parquet"),
        "tanks": pd.read_parquet(data_dir / "tank_master.parquet"),
        "inspectors": pd.read_parquet(data_dir / "inspector_master.parquet"),
        "inspections": pd.read_parquet(data_dir / "tank_inspection_history.parquet"),
        "leaks": pd.read_parquet(data_dir / "tank_leaks_training.parquet"),
        "products": pd.read_parquet(data_dir / "product_enum.parquet"),
        "materials": pd.read_parquet(data_dir / "material_enum.parquet"),
        "inspection_results": pd.read_parquet(data_dir / "inspection_result_enum.parquet"),
        "atg_tests": pd.read_parquet(data_dir / "atg_test_result_enum.parquet"),
        "corrosions": pd.read_parquet(data_dir / "corrosion_severity_enum.parquet"),
    }

    print("\nLoaded tables:")
    for name, df in tables.items():
        print(f"{name:20s} {df.shape}")

    return tables

