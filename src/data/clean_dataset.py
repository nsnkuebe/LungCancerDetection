import csv
import hashlib
from collections import defaultdict
from pathlib import Path

from PIL import Image

from src.data.load_dataset import DATASET_ROOT, ImageRecord, load_records


ARTIFACT_ROOT = DATASET_ROOT.parent / (
    "artifacts"
)


def image_digest(path: Path) -> str:
    """Hash image dimensions and decoded RGB pixels to detect exact pixel duplicates without relying on file metadata."""
    try:
        with Image.open(path) as source:
            image = source.convert("RGB")
            digest = hashlib.sha256()
            digest.update(f"{image.width}x{image.height}:".encode("ascii"))
            digest.update(image.tobytes())
            return digest.hexdigest()
    except OSError as error:
        raise OSError(f"Could not decode image {path}: {error}") from error


def build_cleaning_rows(
    records: list[ImageRecord], dataset_root: Path
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    grouped: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        grouped[image_digest(record.path)].append(record)

    manifest_rows: list[dict[str, str]] = []
    duplicate_rows: list[dict[str, str]] = []
    for digest, group in sorted(grouped.items()):
        labels = {record.label for record in group}
        label_conflict = len(labels) > 1
        retained = group if label_conflict else group[:1]

        for record in retained:
            manifest_rows.append(
                {
                    "relative_path": record.path.relative_to(dataset_root).as_posix(),
                    "label": record.label,
                    "label_index": str(record.label_index),
                    "sha256_pixels": digest,
                }
            )

        if len(group) > 1:
            for index, record in enumerate(group):
                duplicate_rows.append(
                    {
                        "duplicate_group": digest,
                        "relative_path": record.path.relative_to(dataset_root).as_posix(),
                        "label": record.label,
                        "action": (
                            "retain_label_conflict"
                            if label_conflict
                            else "retain"
                            if index == 0
                            else "exclude_duplicate"
                        ),
                        "label_conflict": str(label_conflict).lower(),
                    }
                )

    manifest_rows.sort(key=lambda row: (row["label"], row["relative_path"]))
    duplicate_rows.sort(key=lambda row: (row["duplicate_group"], row["relative_path"]))
    return manifest_rows, duplicate_rows


def write_cleaning_artifacts(
    dataset_root: Path = DATASET_ROOT,
    output_dir: Path = ARTIFACT_ROOT,
) -> tuple[Path, Path]:
    dataset_root = Path(dataset_root)
    output_dir = Path(output_dir)
    records = load_records(dataset_root)
    manifest_rows, duplicate_rows = build_cleaning_rows(records, dataset_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = output_dir / "deduplicated_manifest.csv"
    duplicates_path = output_dir / "duplicate_review.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=("relative_path", "label", "label_index", "sha256_pixels")
        )
        writer.writeheader()
        writer.writerows(manifest_rows)
    with duplicates_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=(
                "duplicate_group",
                "relative_path",
                "label",
                "action",
                "label_conflict",
            ),
        )
        writer.writeheader()
        writer.writerows(duplicate_rows)

    return manifest_path, duplicates_path


if __name__ == "__main__":
    manifest, review = write_cleaning_artifacts()
    print(f"Deduplicated manifest: {manifest}")
    print(f"Duplicate review: {review}")
