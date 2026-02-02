import tempfile
import unittest
from pathlib import Path

from src.components.data_transformation import build_training_frame
from src.components.model_trainer import train_model


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.data_dir = Path("data")

    def test_build_training_frame(self):
        output = build_training_frame(self.data_dir, horizon_days=120, sample_frac=0.1)
        self.assertGreater(len(output.features), 0)
        self.assertEqual(len(output.features), len(output.labels))
        self.assertTrue(set(output.labels.unique()).issubset({0, 1}))

    def test_train_model(self):
        output = build_training_frame(self.data_dir, horizon_days=120, sample_frac=0.1)
        with tempfile.TemporaryDirectory() as tmp_dir:
            artifacts = train_model(
                features=output.features,
                labels=output.labels,
                full_frame=output.full_frame,
                categorical_columns=output.categorical_columns,
                numeric_columns=output.numeric_columns,
                output_dir=Path(tmp_dir),
                time_col="inspection_date",
            )
            self.assertTrue(artifacts.model_path.exists())
            self.assertTrue(artifacts.metrics_path.exists())


if __name__ == "__main__":
    unittest.main()
