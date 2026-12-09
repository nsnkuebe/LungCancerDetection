from dataclasses import dataclass
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = REPOSITORY_ROOT
DATASET_ROOT = (
    REPOSITORY_ROOT
    / "Dataset"
    / "The IQ-OTHNCCD lung cancer dataset"
)
CLASS_NAMES = ("Normal", "Benign", "Malignant")
CLASS_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

CLASS_FOLDERS = {
    "Normal": ("Normal", "Normal cases"),
    "Benign": ("Benign", "Bengin cases"),
    "Malignant": ("Malignant", "Malignant cases"),
}


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    label: str

    @property
    def label_index(self) -> int:
        return CLASS_NAMES.index(self.label)


def load_records(dataset_root: Path = DATASET_ROOT) -> list[ImageRecord]:
    """Enumerate supported image files, using the class directory as the label."""
    dataset_root = Path(dataset_root)
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_root}")

    records: list[ImageRecord] = []
    for label in CLASS_NAMES:
        class_dir = next(
            (
                dataset_root / folder
                for folder in CLASS_FOLDERS[label]
                if (dataset_root / folder).is_dir()
            ),
            None,
        )
        if class_dir is None:
            raise FileNotFoundError(
                f"Class directory not found for {label}; expected one of "
                f"{CLASS_FOLDERS[label]} under {dataset_root}"
            )

        images = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not images:
            raise ValueError(f"No supported images found in {class_dir}")
        records.extend(ImageRecord(path=path, label=label) for path in images)

    if not records:
        raise ValueError(f"No images found under {dataset_root}")
    return records
