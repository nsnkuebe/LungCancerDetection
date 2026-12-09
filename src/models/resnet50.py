from tensorflow.keras import Model, layers
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import BatchNormalization


def build_resnet50(
    input_shape: tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 3,
    weights: str | None = "imagenet",
) -> Model:
    inputs = layers.Input(shape=input_shape, name="image")
    base = ResNet50(
        include_top=False,
        weights=weights,
        input_shape=input_shape,
        name="resnet50_base",
    )
    base.trainable = False
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="feature_vector")(x)
    x = layers.Dense(256, activation="relu", name="dense_head")(x)
    x = layers.Dropout(0.5, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="class_probabilities")(x)
    return Model(inputs, outputs, name="resnet50_transfer")


def unfreeze_final_convolutional_block(model: Model) -> None:
    base = model.get_layer("resnet50_base")
    base.trainable = True
    for layer in base.layers:
        layer.trainable = layer.name.startswith("conv5_block")
        if isinstance(layer, BatchNormalization):
            layer.trainable = False


def configure_fine_tuning(model: Model) -> None:
    """Backward-compatible fine-tuning API."""
    unfreeze_final_convolutional_block(model)
