import unittest

import numpy as np
import csv

from src.data.clean_dataset import ARTIFACT_ROOT
from src.data.load_dataset import CLASS_INDEX
from src.data.preprocess import preprocess_image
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

    def test_split_manifest_integrity(self) -> None:
        path = ARTIFACT_ROOT / "split_manifest.csv"

        with path.open(
            newline="", encoding="utf-8"
        ) as file:
            rows = list(csv.DictReader(file))

        self.assertGreater(len(rows), 0)

        paths = set()
        hashes = set()
        groups = {}
        split_labels = {}

        for row in rows:
            relative_path = row["relative_path"]
            digest = row["sha256_pixels"]
            group = row["candidate_group_id"]
            split = row["split"]
            label = row["label"]

            self.assertNotIn(relative_path, paths)
            self.assertNotIn(digest, hashes)

            paths.add(relative_path)
            hashes.add(digest)

            self.assertTrue(
                (DATASET_ROOT / relative_path).is_file()
            )

            self.assertEqual(
                int(row["label_index"]),
                CLASS_INDEX[label]
            )

            groups.setdefault(group, set()).add(split)
            split_labels.setdefault(split, set()).add(label)

        for partitions in groups.values():
            self.assertEqual(len(partitions), 1)

        self.assertEqual(
            set(split_labels),
            {"train", "validation", "test"}
        )

        for labels in split_labels.values():
            self.assertEqual(labels, set(CLASS_NAMES))

    def test_baseline_preprocessing(self) -> None:
        records = load_records()

        for label in CLASS_NAMES:
            record = next(
                r for r in records
                if r.label == label
            )

            image = preprocess_image(
                record.path,
                model_input="baseline"
            )

            self.assertEqual(
                image.shape, (224, 224, 3)
            )

            self.assertEqual(image.dtype, np.float32)

            self.assertTrue(np.isfinite(image).all())

            self.assertGreaterEqual(image.min(), 0.0)
            self.assertLessEqual(image.max(), 1.0)

            np.testing.assert_array_equal(
                image[:, :, 0], image[:, :, 1]
            )

            np.testing.assert_array_equal(
                image[:, :, 1], image[:, :, 2]
            )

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
