import argparse
import csv
from collections import Counter
from pathlib import Path

from src.data.clean_dataset import ARTIFACT_ROOT
from src.data.load_dataset import CLASS_NAMES


def _label_from_candidate_folder(folder: str) -> str:
    labels = {
        "Normal": "Normal",
        "Normal cases": "Normal",
        "Benign": "Benign",
        "Bengin cases": "Benign",
        "Malignant": "Malignant",
        "Malignant cases": "Malignant",
    }
    try:
        return labels[folder]
    except KeyError as error:
        raise ValueError(f"Unknown class folder in group manifest: {folder}") from error


def _score_split(
    indices: list[int],
    labels: list[str],
    target_fraction: float,
    class_totals: Counter[str],
) -> float:
    actual = Counter(labels[index] for index in indices)
    target_size = len(labels) * target_fraction
    size_error = abs(len(indices) - target_size) / max(target_size, 1)
    class_error = sum(
        abs(actual[label] - class_totals[label] * target_fraction)
        / max(class_totals[label] * target_fraction, 1)
        for label in CLASS_NAMES
    ) / len(CLASS_NAMES)
    return size_error + class_error


def _best_group_holdout(
    labels: list[str],
    groups: list[str],
    candidate_fraction: float,
    target_fraction: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    from sklearn.model_selection import GroupShuffleSplit

    splitter = GroupShuffleSplit(
        n_splits=100,
        test_size=candidate_fraction,
        random_state=seed,
    )
    class_totals = Counter(labels)
    indices = list(range(len(labels)))
    best: tuple[float, list[int], list[int]] | None = None
    for keep_indices, holdout_indices in splitter.split(indices, labels, groups):
        score = _score_split(
            list(holdout_indices), labels, target_fraction, class_totals
        )
        if best is None or score < best[0]:
            best = (score, list(keep_indices), list(holdout_indices))
    if best is None:
        raise ValueError("Could not create a group-aware split.")
    return best[1], best[2]


def create_split_manifest(
    deduplicated_manifest: Path,
    candidate_groups: Path,
    output_path: Path,
    *,
    allow_inferred_groups: bool = False,
    seed: int = 42,
) -> Path:
    """Create approximate 70/15/15 group splits without editing source images."""
    if not allow_inferred_groups:
        raise ValueError(
            "Candidate image-similarity groups are not verified case IDs. "
            "Review them first, then pass allow_inferred_groups=True explicitly."
        )

    with Path(deduplicated_manifest).open(
        newline="", encoding="utf-8"
    ) as file:
        manifest_rows = list(csv.DictReader(file))
    with Path(candidate_groups).open(newline="", encoding="utf-8") as file:
        group_rows = list(csv.DictReader(file))
    if not manifest_rows or not group_rows:
        raise ValueError("Both input manifests must contain image rows.")

    group_by_image: dict[tuple[str, str], str] = {}
    for row in group_rows:
        label = _label_from_candidate_folder(row["class_folder"])
        key = (label, row["filename"])
        if key in group_by_image:
            raise ValueError(f"Duplicate image in candidate groups: {key}")
        group_by_image[key] = row["candidate_group_id"]

    labels: list[str] = []
    groups: list[str] = []
    rows: list[dict[str, str]] = []
    labels_by_digest: dict[str, set[str]] = {}
    for row in manifest_rows:
        labels_by_digest.setdefault(row["sha256_pixels"], set()).add(row["label"])
    conflicts = [
        digest
        for digest, digest_labels in labels_by_digest.items()
        if len(digest_labels) > 1
    ]
    if conflicts:
        raise ValueError(
            "Resolve cross-class exact-pixel duplicates before splitting; "
            f"conflicting hashes include {conflicts[:5]}"
        )

    for row in manifest_rows:
        label = row["label"]
        if label not in CLASS_NAMES:
            raise ValueError(f"Unknown label in deduplicated manifest: {label}")
        filename = Path(row["relative_path"]).name
        key = (label, filename)
        if key not in group_by_image:
            raise ValueError(f"No candidate group for image: {key}")
        labels.append(label)
        groups.append(group_by_image[key])
        rows.append(row)

    train_validation, test_indices = _best_group_holdout(
        labels, groups, candidate_fraction=0.15, target_fraction=0.15, seed=seed
    )
    remaining_labels = [labels[index] for index in train_validation]
    remaining_groups = [groups[index] for index in train_validation]
    validation_fraction = 0.15 / 0.85
    train_local, validation_local = _best_group_holdout(
        remaining_labels,
        remaining_groups,
        candidate_fraction=validation_fraction,
        target_fraction=validation_fraction,
        seed=seed + 1,
    )

    split_by_index = {index: "test" for index in test_indices}
    for local_index in train_local:
        split_by_index[train_validation[local_index]] = "train"
    for local_index in validation_local:
        split_by_index[train_validation[local_index]] = "validation"

    group_splits: dict[str, set[str]] = {}
    for index, group in enumerate(groups):
        group_splits.setdefault(group, set()).add(split_by_index[index])
    leaked_groups = [group for group, splits in group_splits.items() if len(splits) > 1]
    if leaked_groups:
        raise RuntimeError(f"Groups crossed split boundaries: {leaked_groups[:5]}")
    for split_name in ("train", "validation", "test"):
        split_labels = {
            labels[index]
            for index, assigned_split in split_by_index.items()
            if assigned_split == split_name
        }
        if split_labels != set(CLASS_NAMES):
            raise ValueError(
                f"The {split_name} split does not contain every class. "
                "The candidate groups may be too large or imbalanced."
            )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        fieldnames = (
            "relative_path",
            "label",
            "label_index",
            "sha256_pixels",
            "candidate_group_id",
            "split",
        )
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for index, row in enumerate(rows):
            writer.writerow(
                {
                    **row,
                    "candidate_group_id": groups[index],
                    "split": split_by_index[index],
                }
            )

    totals = Counter(split_by_index.values())
    print(f"Split counts: {dict(totals)}")
    print("Group-based proportions are approximate because groups stay intact.")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create train/validation/test splits from reviewed candidate groups."
    )
    parser.add_argument(
        "--deduplicated-manifest",
        type=Path,
        default=ARTIFACT_ROOT / "deduplicated_manifest.csv",
    )
    parser.add_argument(
        "--candidate-groups",
        type=Path,
        default=ARTIFACT_ROOT / "candidate_case_groups.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ARTIFACT_ROOT / "split_manifest.csv",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--allow-inferred-groups",
        action="store_true",
        help="Explicitly allow similarity-based groups (not verified patient IDs).",
    )
    args = parser.parse_args()
    output = create_split_manifest(
        args.deduplicated_manifest,
        args.candidate_groups,
        args.output,
        allow_inferred_groups=args.allow_inferred_groups,
        seed=args.seed,
    )
    print(f"Split manifest: {output}")


if __name__ == "__main__":
    main()
