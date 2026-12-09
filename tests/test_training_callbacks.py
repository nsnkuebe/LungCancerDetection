import unittest

import numpy as np
import tensorflow as tf

from src.training.train import training_callbacks


class TrainingCallbackTests(unittest.TestCase):
    def test_callbacks_complete_epoch_with_class_weighted_datasets(self) -> None:
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(2,)),
                tf.keras.layers.Dense(3, activation="softmax"),
            ]
        )
        model.compile(
            optimizer=tf.keras.optimizers.Adam(),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        features = np.ones((4, 2), dtype=np.float32)
        labels = np.eye(3, dtype=np.float32)[[0, 1, 2, 0]]
        dataset = tf.data.Dataset.from_tensor_slices((features, labels)).batch(2)

        history = model.fit(
            dataset,
            validation_data=dataset,
            epochs=1,
            class_weight={0: 1.0, 1: 1.0, 2: 1.0},
            callbacks=training_callbacks(),
            shuffle=False,
            verbose=0,
        )

        self.assertIn("val_loss", history.history)


if __name__ == "__main__":
    unittest.main()
