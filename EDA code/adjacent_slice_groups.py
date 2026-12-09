import argparse
import csv
import math
import re
from collections import Counter
from pathlib import Path

from PIL import Image


DATASET_ROOT = (
    Path(__file__).resolve().parent.parent
    / "Dataset"
    / "The IQ-OTHNCCD lung cancer dataset"
)
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parent.parent
    / "Dataset"
    / "artifacts"
    / "candidate_case_groups.csv"
)
CLASS_FOLDERS = ("Bengin cases", "Malignant cases", "Normal cases")
IMAGE_SIZE = (32, 32)
CASE_NUMBER = re.compile(r"case \((\d+)\)$", re.IGNORECASE)


def image_index(path: Path) -> int:
    match = CASE_NUMBER.search(path.stem)
    if match is None:
        raise ValueError(f"Filename does not contain a case image number: {path}")
    return int(match.group(1))


def downsampled_pixels(path: Path) -> list[int]:
    try:
        with Image.open(path) as source:
            image = source.convert("L").resize(
                IMAGE_SIZE, Image.Resampling.BILINEAR
            )
            return list(image.tobytes())
    except OSError as error:
        raise OSError(f"Could not read image {path}: {error}") from error


def pearson_correlation(first: list[int], second: list[int]) -> float | None:
    if len(first) != len(second) or not first:
        raise ValueError("Correlation inputs must have the same nonzero length.")

    first_mean = sum(first) / len(first)
    second_mean = sum(second) / len(second)
    first_centered = [value - first_mean for value in first]
    second_centered = [value - second_mean for value in second]
    first_sum_squares = sum(value * value for value in first_centered)
    second_sum_squares = sum(value * value for value in second_centered)
    denominator = math.sqrt(first_sum_squares * second_sum_squares)
    if denominator == 0:
        return None

    covariance = sum(
        first_value * second_value
        for first_value, second_value in zip(first_centered, second_centered)
    )
    return covariance / denominator


def build_group_rows(threshold: float) -> tuple[list[dict[str, object]], int]:
    rows: list[dict[str, object]] = []

    for folder_name in CLASS_FOLDERS:
        class_dir = DATASET_ROOT / folder_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Class folder not found: {class_dir}")

        images = sorted(
            (
                path
                for path in class_dir.iterdir()
                if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg")
            ),
            key=image_index,
        )
        if not images:
            raise ValueError(f"No JPEG images found in class folder: {class_dir}")

        previous_pixels: list[int] | None = None
        previous_index: int | None = None
        group_number = 0
        accepted_links = 0

        for path in images:
            current_index = image_index(path)
            current_pixels = downsampled_pixels(path)
            correlation = (
                pearson_correlation(previous_pixels, current_pixels)
                if previous_pixels is not None
                else None
            )
            linked = correlation is not None and correlation >= threshold
            if not linked:
                group_number += 1
            else:
                accepted_links += 1

            group_id = f"{folder_name.replace(' ', '_')}_{group_number:04d}"
            rows.append(
                {
                    "class_folder": folder_name,
                    "candidate_group_id": group_id,
                    "filename": path.name,
                    "image_index": current_index,
                    "previous_image_index": (
                        previous_index if previous_index is not None else ""
                    ),
                    "index_gap": (
                        current_index - previous_index
                        if previous_index is not None
                        else ""
                    ),
                    "pearson_r_to_previous": (
                        f"{correlation:.6f}" if correlation is not None else ""
                    ),
                    "linked_to_previous": linked,
                    "threshold": threshold,
                }
            )
            previous_pixels = current_pixels
            previous_index = current_index

        group_sizes = Counter(
            str(row["candidate_group_id"])
            for row in rows
            if row["class_folder"] == folder_name
        )
        for row in rows:
            if row["class_folder"] == folder_name:
                row["candidate_group_size"] = group_sizes[
                    str(row["candidate_group_id"])
                ]

        largest_group_size = max(group_sizes.values())
        print(
            f"{folder_name}: {len(images)} images, {len(group_sizes)} candidate "
            f"groups, {accepted_links} linked adjacent pairs, "
            f"largest group {largest_group_size}"
        )
        if largest_group_size == len(images):
            print(
                f"WARNING: the threshold links every {folder_name} image into one "
                "group; do not treat these as verified case groups."
            )

    return rows, len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Infer candidate slice groups from Pearson correlation between "
            "neighboring numbered JPEGs."
        )
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.90,
        help="minimum Pearson correlation for linking adjacent available slices (default: 0.90)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="CSV output path (default: artifacts/candidate_case_groups.csv)",
    )
    args = parser.parse_args()

    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    if not DATASET_ROOT.is_dir():
        parser.error(f"Dataset directory not found: {DATASET_ROOT}")

    output_path = args.output.resolve()
    try:
        output_path.relative_to(DATASET_ROOT.resolve())
    except ValueError:
        pass
    else:
        parser.error("CSV output must not be written inside the dataset directory")

    rows, image_count = build_group_rows(args.threshold)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = (
        "class_folder",
        "candidate_group_id",
        "candidate_group_size",
        "filename",
        "image_index",
        "previous_image_index",
        "index_gap",
        "pearson_r_to_previous",
        "linked_to_previous",
        "threshold",
    )
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {image_count} image assignments to {output_path}")
    print(
        "These are similarity-inferred candidate groups, not verified patient "
        "or case IDs."
    )


if __name__ == "__main__":
    main()
