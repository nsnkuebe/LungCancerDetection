from typing import Any


def gradcam_heatmap(
    model: Any,
    image_batch: Any,
    *,
    class_index: int | None = None,
) -> Any:
    import tensorflow as tf

    if image_batch.shape[0] != 1:
        raise ValueError("Grad-CAM expects a batch containing exactly one image")
    base = model.get_layer("resnet50_base")
    feature_maps = base(model.inputs, training=False)
    x = model.get_layer("feature_vector")(feature_maps)
    x = model.get_layer("dense_head")(x)
    x = model.get_layer("dropout")(x, training=False)
    predictions = model.get_layer("class_probabilities")(x)
    grad_model = tf.keras.Model(
        model.inputs,
        [feature_maps, predictions],
    )
    with tf.GradientTape() as tape:
        feature_maps, predictions = grad_model(image_batch, training=False)
        if class_index is None:
            class_index = tf.argmax(predictions[0])
        class_score = predictions[:, class_index]

    gradients = tape.gradient(class_score, feature_maps)
    if gradients is None:
        raise RuntimeError("Grad-CAM gradients are disconnected from the feature map")
    channel_weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
    heatmap = tf.nn.relu(tf.reduce_sum(feature_maps * channel_weights, axis=-1))
    heatmap = heatmap[0]
    maximum = tf.reduce_max(heatmap)
    return tf.math.divide_no_nan(heatmap, maximum)


def overlay_heatmap(original_rgb: Any, heatmap: Any, alpha: float = 0.4) -> Any:
    import cv2
    import numpy as np

    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    original = np.asarray(original_rgb, dtype=np.uint8)
    heatmap_array = np.asarray(heatmap, dtype=np.float32)
    if original.ndim != 3 or original.shape[2] != 3:
        raise ValueError("original_rgb must have shape (height, width, 3)")

    resized = cv2.resize(
        heatmap_array,
        (original.shape[1], original.shape[0]),
        interpolation=cv2.INTER_LINEAR,
    )
    colored = cv2.applyColorMap(
        np.uint8(np.clip(resized, 0, 1) * 255),
        cv2.COLORMAP_JET,
    )
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(original, 1.0 - alpha, colored, alpha, 0)
