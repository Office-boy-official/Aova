"""
Aim: Utilizing transfer learning to improve model performance on limited datasets.
"""

import tensorflow as tf
from tensorflow.keras.applications import MobileNet
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam


IMG_SIZE = 128
BATCH_SIZE = 16
EPOCHS = 2
LEARNING_RATE = 0.001


def preprocess(image: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    image = tf.image.resize(tf.expand_dims(image, axis=-1), (IMG_SIZE, IMG_SIZE)) / 255.0
    image = tf.image.grayscale_to_rgb(image)
    label = tf.one_hot(label, depth=10)
    return image, label


def main() -> None:
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train, y_train = x_train[:10000], y_train[:10000]
    x_test, y_test = x_test[:2000], y_test[:2000]

    train_dataset = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .map(preprocess)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )
    test_dataset = (
        tf.data.Dataset.from_tensor_slices((x_test, y_test))
        .map(preprocess)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    base_model = MobileNet(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    predictions = Dense(10, activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=predictions)
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(train_dataset, validation_data=test_dataset, epochs=EPOCHS)

    evaluation = model.evaluate(test_dataset, verbose=1)
    print(f"Test Loss: {evaluation[0]:.4f}")
    print(f"Test Accuracy: {evaluation[1]:.4f}")


if __name__ == "__main__":
    main()
