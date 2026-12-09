import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras

from src.data.load_dataset import (
    CLASS_INDEX,
    CLASS_NAMES,
    DATASET_ROOT,
    PROJECT_ROOT,
)
from src.data.preprocess import preprocess_image
from src.models.cnn import build_baseline_cnn
from src.models.resnet50 import build_resnet50, configure_fine_tuning


def read_split(path: Path, split: str) -> tuple[list[Path], np.ndarray]:
    images: list[Path] = []
    labels: list[int] = []
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        required = {"label", "split"}
        if reader.fieldnames is not None:
            required.update(
                {"relative_path"}
                if "relative_path" in reader.fieldnames
                else {"path"}
            )
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"Split CSV must contain columns {sorted(required)}")
        for row in reader:
            if row["split"] != split:
                continue
            if row["label"] not in CLASS_INDEX:
                raise ValueError(f"Unknown class label in split manifest: {row['label']}")
            relative_path = row.get("relative_path") or row.get("path")
            if not relative_path:
                raise ValueError("Split CSV row is missing a relative image path")
            image_path = DATASET_ROOT / relative_path
            if not image_path.is_absolute():
                image_path = PROJECT_ROOT / relative_path
            if not image_path.is_file():
                raise FileNotFoundError(f"Image in split manifest not found: {image_path}")
            images.append(image_path)
            labels.append(CLASS_INDEX[row["label"]])
    if not images:
        raise ValueError(f"No images assigned to split {split!r} in {path}")
    return images, np.asarray(labels, dtype=np.int32)


def make_dataset(
    paths: list[Path],
    labels: np.ndarray,
    model_input: str,
    batch_size: int,
    training: bool,
) -> tf.data.Dataset:
    def generate():
        for path, label in zip(paths, labels):
            image = preprocess_image(path, model_input=model_input)
            yield image, tf.one_hot(int(label), depth=len(CLASS_NAMES)).numpy()

    output_signature = (
        tf.TensorSpec((224, 224, 3), tf.float32),
        tf.TensorSpec((len(CLASS_NAMES),), tf.float32),
    )
    dataset = tf.data.Dataset.from_generator(generate, output_signature=output_signature)
    if training:
        dataset = dataset.shuffle(len(paths), seed=42, reshuffle_each_iteration=True)
    dataset = dataset.batch(batch_size)
    if training:
        augmentation = keras.Sequential(
            [
                keras.layers.RandomRotation(10 / 360),
                keras.layers.RandomTranslation(0.1, 0.1),
                keras.layers.RandomZoom(0.1, 0.1),
            ],
            name="training_augmentation",
        )
        dataset = dataset.map(
            lambda images, targets: (augmentation(images, training=True), targets),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    return dataset.prefetch(tf.data.AUTOTUNE)


def class_weights_from_labels(labels: list[int] | np.ndarray) -> dict[int, float]:
    """Notebook-friendly class-weight helper."""
    return class_weights(np.asarray(labels, dtype=np.int32))


def make_tf_dataset(
    rows: list[dict[str, Any]],
    dataset_root: Path,
    *,
    model_input: str = "baseline",
    training: bool = False,
    class_weights: dict[int, float] | None = None,
) -> tf.data.Dataset:
    """Build a Keras dataset directly from split-manifest row dictionaries."""
    del class_weights
    dataset_root = Path(dataset_root)
    paths: list[Path] = []
    labels: list[int] = []
    for row in rows:
        relative_path = row.get("relative_path")
        if not relative_path:
            raise ValueError("Split row is missing relative_path")
        image_path = dataset_root / str(relative_path)
        if not image_path.is_file():
            raise FileNotFoundError(f"Image in split manifest not found: {image_path}")
        paths.append(image_path)
        labels.append(int(row["label_index"]))
    if not paths:
        raise ValueError("Cannot create a TensorFlow dataset from no rows")
    return make_dataset(paths, np.asarray(labels, dtype=np.int32), model_input, 16, training)


def fit_model(
    model: keras.Model,
    train_dataset: tf.data.Dataset,
    validation_dataset: tf.data.Dataset,
    output_path: Path,
    *,
    learning_rate: float,
    epochs: int,
    class_weights: dict[int, float] | None = None,
) -> keras.callbacks.History:
    """Compile, train, and save a model using the shared callbacks."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=training_callbacks(),
        shuffle=False,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(output_path)
    print(f"Saved model to {output_path}")
    return history


def class_weights(labels: np.ndarray) -> dict[int, float]:
    present = np.unique(labels)
    if len(present) != len(CLASS_NAMES):
        raise ValueError(
            "Training split must contain Normal, Benign, and Malignant images."
        )
    weights = compute_class_weight(
        class_weight="balanced", classes=present, y=labels
    )
    return {int(label): float(weight) for label, weight in zip(present, weights)}


def training_callbacks() -> list[keras.callbacks.Callback]:
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=20, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.2, patience=5, min_lr=1e-7
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a proposed DeepLung classifier.")
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--model", choices=("cnn", "resnet50"), required=True)
    parser.add_argument("--stage", choices=("head", "fine-tune"), default="head")
    parser.add_argument(
        "--initial-model",
        type=Path,
        help="saved head-trained ResNet50 model required for the fine-tuning stage",
    )
    parser.add_argument("--batch-size", type=int, choices=(16, 32), default=16)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    train_paths, train_labels = read_split(args.split_manifest, "train")
    validation_paths, validation_labels = read_split(
        args.split_manifest, "validation"
    )
    weights = class_weights(train_labels)
    if args.model == "cnn":
        if args.stage != "head":
            parser.error("--stage fine-tune is only valid for --model resnet50")
        if args.initial_model is not None:
            parser.error("--initial-model is only valid for ResNet50 fine-tuning")
        model = build_baseline_cnn()
        learning_rate = 1e-3
        model_input = "baseline"
    else:
        model_input = "resnet50"
        if args.stage == "fine-tune":
            if args.initial_model is None:
                parser.error(
                    "--initial-model is required for ResNet50 fine-tuning so the "
                    "trained classification head is retained"
                )
            model = keras.models.load_model(args.initial_model)
            try:
                model.get_layer("resnet50_base")
            except ValueError as error:
                parser.error(
                    f"Initial model does not contain a ResNet50 base: {error}"
                )
            configure_fine_tuning(model)
            learning_rate = 1e-5
        else:
            if args.initial_model is not None:
                parser.error("--initial-model is only valid with --stage fine-tune")
            model = build_resnet50()
            learning_rate = 1e-3

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    train_dataset = make_dataset(
        train_paths, train_labels, model_input, args.batch_size, training=True
    )
    validation_dataset = make_dataset(
        validation_paths,
        validation_labels,
        model_input,
        args.batch_size,
        training=False,
    )
    model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=args.epochs,
        class_weight=weights,
        callbacks=training_callbacks(),
        shuffle=False,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    print(f"Saved model to {args.output}")


if __name__ == "__main__":
    main()
