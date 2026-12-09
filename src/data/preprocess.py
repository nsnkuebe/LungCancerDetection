from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import cv2
import numpy as np


MODEL_INPUTS = ("baseline", "resnet50")


def _first_float(value: object) -> float:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if not value:
            raise ValueError("DICOM window metadata must not be empty")
        value = value[0]
    return float(value)


def _read_dicom(path: Path) -> np.ndarray:
    import pydicom

    dataset = pydicom.dcmread(str(path))
    pixels = dataset.pixel_array.astype(np.float32)
    if pixels.ndim != 2:
        raise ValueError(f"Expected a single 2D DICOM slice, got shape {pixels.shape}")

    slope = float(getattr(dataset, "RescaleSlope", 1.0))
    intercept = float(getattr(dataset, "RescaleIntercept", 0.0))
    pixels = pixels * slope + intercept
    if not hasattr(dataset, "WindowCenter") or not hasattr(dataset, "WindowWidth"):
        raise ValueError(
            f"DICOM image has no WindowCenter/WindowWidth metadata: {path}"
        )

    center = _first_float(dataset.WindowCenter)
    width = _first_float(dataset.WindowWidth)
    if width <= 0:
        raise ValueError(f"DICOM WindowWidth must be positive: {path}")

    lower = center - width / 2.0
    windowed = np.clip((pixels - lower) / width, 0.0, 1.0) * 255.0
    windowed = np.rint(windowed).astype(np.uint8)
    if getattr(dataset, "PhotometricInterpretation", "MONOCHROME2") == "MONOCHROME1":
        windowed = 255 - windowed
    return windowed


def preprocess_image(
    path: Path,
    model_input: Literal["baseline", "resnet50"] = "baseline",
    image_size: tuple[int, int] = (224, 224),
) -> np.ndarray:
    """Return one normalized 224x224x3 image, without modifying its source file."""
    path = Path(path)
    if model_input not in MODEL_INPUTS:
        raise ValueError(f"model_input must be one of {MODEL_INPUTS}")

    if path.suffix.lower() == ".dcm":
        grayscale = _read_dicom(path)
    else:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"Could not read image: {path}")
        if image.ndim == 2:
            grayscale = image
        elif image.shape[2] == 3:
            grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif image.shape[2] == 4:
            grayscale = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            raise ValueError(f"Unsupported image shape {image.shape}: {path}")

    width, height = image_size
    resized = cv2.resize(
        grayscale, (width, height), interpolation=cv2.INTER_LINEAR
    )
    rgb = np.repeat(resized[:, :, np.newaxis], 3, axis=2).astype(np.float32)

    if model_input == "baseline":
        return rgb / 255.0

    from tensorflow.keras.applications.resnet50 import preprocess_input

    return preprocess_input(rgb)
