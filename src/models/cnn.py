from tensorflow.keras import Model, layers


def build_baseline_cnn(
    input_shape: tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 3,
) -> Model:
    inputs = layers.Input(shape=input_shape, name="image")
    x = inputs
    for index, filters in enumerate((32, 64, 128, 256), start=1):
        x = layers.Conv2D(
            filters,
            kernel_size=3,
            padding="same",
            activation="relu",
            name=f"conv_{index}",
        )(x)
        x = layers.BatchNormalization(name=f"batch_norm_{index}")(x)
        x = layers.MaxPooling2D(pool_size=2, name=f"max_pool_{index}")(x)

    x = layers.GlobalAveragePooling2D(name="feature_vector")(x)
    x = layers.Dropout(0.5, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="class_probabilities")(x)
    return Model(inputs, outputs, name="baseline_cnn")
