from pathlib import Path
from typing import Iterator

from PIL import Image


DATASET_ROOT = (
    Path(__file__).resolve().parent.parent
    / "Dataset"
    / "The IQ-OTHNCCD lung cancer dataset"
)
IMAGE_SIZE = (224, 224)
CLASS_ORDER = ("Normal cases", "Bengin cases", "Malignant cases")
CLASS_INDEX = {folder: index for index, folder in enumerate(CLASS_ORDER)}


def transform_image(
    path: Path,
) -> tuple[list[list[list[float]]], tuple[int, int, int]]:
    try:
        class_index = CLASS_INDEX[path.parent.name]
    except KeyError as error:
        raise ValueError(f"Unknown class folder: {path.parent.name}") from error

    with Image.open(path) as source:
        grayscale = source.convert("L").resize(
            IMAGE_SIZE, Image.Resampling.BILINEAR
        )

    width, height = IMAGE_SIZE
    flat_pixels = [
        (value / 255.0,) * 3
        for value in grayscale.tobytes()
    ]
    image_data = [
        flat_pixels[row * width : (row + 1) * width]
        for row in range(height)
    ]
    one_hot_label = tuple(
        int(index == class_index) for index in range(len(CLASS_ORDER))
    )
    return image_data, one_hot_label


def iter_transformed_images() -> Iterator[
    tuple[Path, list[list[list[float]]], tuple[int, int, int]]
]:
    if not DATASET_ROOT.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {DATASET_ROOT}")

    for folder_name in CLASS_ORDER:
        class_dir = DATASET_ROOT / folder_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Class folder not found: {class_dir}")

        images = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg")
        )
        if not images:
            raise ValueError(f"No JPEG images found in class folder: {class_dir}")

        for path in images:
            image_data, label = transform_image(path)
            yield path, image_data, label


def main() -> None:
    sample = next(iter_transformed_images(), None)
    if sample is None:
        raise ValueError(f"No JPEG images found under {DATASET_ROOT}")

    path, image_data, label = sample
    height = len(image_data)
    width = len(image_data[0])
    channels = len(image_data[0][0])
    values = [
        channel
        for row in image_data
        for pixel in row
        for channel in pixel
    ]
    print(f"Sample: {path}")
    print(f"Image shape: ({height}, {width}, {channels})")
    print(f"One-hot label order: {CLASS_ORDER}")
    print(f"One-hot label: {label}")
    print(f"Normalized pixel range: {min(values):.4f} to {max(values):.4f}")
    print("Use iter_transformed_images() to process the dataset one image at a time.")


if __name__ == "__main__":
    main()
