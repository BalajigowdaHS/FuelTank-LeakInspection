import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.components.data_transformation import build_training_frame
from src.components.model_trainer import train_model


def _synthetic_frame(n: int = 200):
    df = pd.DataFrame(
        {
            "inspection_date": pd.date_range("2024-01-01", periods=n, freq="D"),
            "num_feature": np.random.randn(n),
            "bool_feature": np.random.randint(0, 2, size=n),
            "cat_feature": np.random.choice(["a", "b", "c"], size=n),
        }
    )
    features = df[["num_feature", "bool_feature", "cat_feature"]].copy()
    labels = (df["num_feature"] > 0).astype(int)
    categorical_columns = ["cat_feature"]
    numeric_columns = ["num_feature", "bool_feature"]
    return df, features, labels, categorical_columns, numeric_columns


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.data_dir = Path("data")

    @unittest.skipUnless(os.getenv("RUN_SLOW_TESTS") == "1", "slow data IO")
    def test_build_training_frame(self):
        output = build_training_frame(
            self.data_dir,
            horizon_days=120,
            sample_frac=0.02,
            max_rows=2000,
        )
        self.assertGreater(len(output.features), 0)
        self.assertEqual(len(output.features), len(output.labels))
        self.assertTrue(set(output.labels.unique()).issubset({0, 1}))

    def test_train_model(self):
        full_frame, features, labels, cat_cols, num_cols = _synthetic_frame()
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifacts = train_model(
                features=features,
                labels=labels,
                full_frame=full_frame,
                categorical_columns=cat_cols,
                numeric_columns=num_cols,
                output_dir=Path(tmp_dir),
                time_col="inspection_date",
                model_names=["logreg"],
            )
            self.assertTrue(artifacts.model_path.exists())
            self.assertTrue(artifacts.metrics_path.exists())


if __name__ == "__main__":
    unittest.main()
