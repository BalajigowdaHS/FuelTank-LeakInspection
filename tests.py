import os
import subprocess
import pandas as pd

OUTPUTS_DIR = "outputs"

def run(cmd):
    print(f"Running: {cmd}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed: {cmd}")

def test_build_training_events():
    run("python build_training_events.py")

    path = os.path.join(OUTPUTS_DIR, "training_events.parquet")
    assert os.path.exists(path), "training_events.parquet was not created"

    df = pd.read_parquet(path)

    assert "label" in df.columns, "label column missing"
    assert set(df["label"].unique()).issubset({0, 1}), "label must be 0 or 1"
    assert df["inspection_event_id"].is_unique, "inspection_event_id must be unique"

    print("✓ build_training_events passed")

def test_train_rf():
    run("python train_rf.py")

    model_path = os.path.join(OUTPUTS_DIR, "rf_model.joblib")
    assert os.path.exists(model_path), "rf_model.joblib was not created"

    print("✓ train_rf passed")

def test_predict():
    run(
        "python predict.py "
        "--data-dir data "
        "--model-path outputs/rf_model.joblib "
        "--out outputs/predictions.parquet "
        "--as-of-date 2025-10-01 "
        "--horizon-days 120"
    )

    path = os.path.join(OUTPUTS_DIR, "predictions.parquet")
    assert os.path.exists(path), "predictions.parquet was not created"

    df = pd.read_parquet(path)

    assert "risk_score" in df.columns, "risk_score missing"
    assert ((df["risk_score"] >= 0) & (df["risk_score"] <= 1)).all(), "risk_score must be in [0,1]"

    print("✓ predict passed")

if __name__ == "__main__":
    print("Running smoke tests...\n")
    test_build_training_events()
    test_train_rf()
    test_predict()
    print("\nAll smoke tests passed ✓")
