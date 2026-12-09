import unittest

import numpy as np

from src.data.clean_dataset import build_cleaning_rows
from src.data.load_dataset import CLASS_NAMES, DATASET_ROOT, load_records
from src.evaluation.evaluate import evaluate_predictions


class PipelineTests(unittest.TestCase):
    def test_dataset_has_every_supported_class(self) -> None:
        records = load_records()
        labels = {record.label for record in records}
        self.assertEqual(labels, set(CLASS_NAMES))
        self.assertGreater(len(records), 1000)

    def test_cleaning_manifest_has_unique_decoded_pixels(self) -> None:
        records = load_records()
        manifest, _ = build_cleaning_rows(records, DATASET_ROOT)
        hashes = [row["sha256_pixels"] for row in manifest]
        self.assertEqual(len(hashes), len(set(hashes)))

    def test_evaluation_returns_expected_accuracy_and_malignant_recall(self) -> None:
        y_true = np.array([0, 1, 2, 2])
        probabilities = np.array(
            [
                [0.8, 0.1, 0.1],
                [0.1, 0.8, 0.1],
                [0.1, 0.1, 0.8],
                [0.1, 0.1, 0.8],
            ]
        )
        metrics = evaluate_predictions(y_true, probabilities, tuple(CLASS_NAMES))
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["per_class"]["Malignant"]["recall"], 1.0)


if __name__ == "__main__":
    unittest.main()
