from math import sqrt
from pathlib import Path

from PIL import Image


DATASET_ROOT = (
    Path(__file__).resolve().parent.parent
    / "Dataset"
    / "The IQ-OTHNCCD lung cancer dataset"
)


def value_at_rank(histogram: list[int], rank: int) -> int:
    cumulative = 0
    for value, frequency in enumerate(histogram):
        cumulative += frequency
        if cumulative > rank:
            return value
    raise ValueError("Rank is outside the pixel histogram.")


def main() -> None:
    if not DATASET_ROOT.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {DATASET_ROOT}")

    print("Class | Images | Pixels | Mean | Median | Mode | Standard deviation")
    for class_dir in sorted(path for path in DATASET_ROOT.iterdir() if path.is_dir()):
        images = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg")
        )
        if not images:
            raise ValueError(f"No JPEG images found in class folder: {class_dir}")

        histogram = [0] * 256
        image_mean_sum = 0.0
        for path in images:
            with Image.open(path) as image:
                grayscale = image.convert("L")
                image_histogram = grayscale.histogram()
                image_pixel_count = sum(image_histogram)
                image_mean_sum += (
                    sum(value * count for value, count in enumerate(image_histogram))
                    / image_pixel_count
                )
                for value, frequency in enumerate(image_histogram):
                    histogram[value] += frequency

        pixel_count = sum(histogram)
        mean = image_mean_sum / len(images)
        median = (
            value_at_rank(histogram, (pixel_count - 1) // 2)
            + value_at_rank(histogram, pixel_count // 2)
        ) / 2
        mode = max(range(256), key=histogram.__getitem__)
        second_moment = (
            sum(value**2 * count for value, count in enumerate(histogram))
            / pixel_count
        )
        standard_deviation = sqrt(second_moment - mean**2)

        print(
            f"{class_dir.name} | {len(images)} | {pixel_count} | "
            f"{mean:.2f} | {median:g} | {mode} | {standard_deviation:.2f}"
        )


if __name__ == "__main__":
    main()
