
from pathlib import Path
from math import sqrt
from statistics import mean

from PIL import Image
import numpy as np


# Dataset directory
DATASET_ROOT = (
    Path(__file__).resolve().parent.parent
    / "Dataset"
    / "The IQ-OTHNCCD lung cancer dataset"
)


def calculate_statistics(path):
    """Calculate intensity statistics for one image."""

    with Image.open(path) as image:

        # Convert the image to grayscale
        grayscale = image.convert("L")

        # Convert the image into a NumPy array
        pixels = np.asarray(grayscale).flatten()

        # Calculate the mean
        image_mean = np.mean(pixels)

        # Calculate the median
        image_median = np.median(pixels)

        # Calculate the mode
        histogram = np.bincount(pixels, minlength=256)
        image_mode = np.argmax(histogram)

        # Calculate the population standard deviation
        image_std = np.std(pixels, ddof=0)

        return (
            float(image_mean),
            float(image_median),
            int(image_mode),
            float(image_std),
            pixels.size
        )


def main():

    if not DATASET_ROOT.is_dir():
        raise FileNotFoundError(DATASET_ROOT)

    print(
        "Class | Images | Pixels | Mean | Median | "
        "Mode | Standard deviation"
    )

    for class_dir in sorted(DATASET_ROOT.iterdir()):

        if not class_dir.is_dir():
            continue

        images = sorted(
            path for path in class_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in (".jpg", ".jpeg")
        )

        if not images:
            continue

        means = []
        medians = []
        modes = []
        standard_deviations = []

        pixel_count = 0

        for path in images:

            mu, med, mode, std, count = (
                calculate_statistics(path)
            )

            means.append(mu)
            medians.append(med)
            modes.append(mode)
            standard_deviations.append(std)

            pixel_count += count

        # Calculate class-level averages
        class_mean = mean(means)
        class_median = mean(medians)
        class_mode = mean(modes)
        class_std = mean(standard_deviations)

        print(
            f"{class_dir.name} | "
            f"{len(images)} | "
            f"{pixel_count} | "
            f"{class_mean:.2f} | "
            f"{class_median:.2f} | "
            f"{class_mode:.2f} | "
            f"{class_std:.2f}"
        )


if __name__ == "__main__":
    main()
