import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt


(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()


x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

y_train = keras.utils.to_categorical(y_train, 10)
y_test = keras.utils.to_categorical(y_test, 10)
print(x_train.shape)

# яркость +
x_train_cnn = np.expand_dims(x_train, -1)
x_test_cnn = np.expand_dims(x_test, -1)


def build_cnn_model_v1():
    model = keras.Sequential(
        [
            layers.Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            layers.Conv2D(128, (3, 3), activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.25),
            layers.Flatten(),
            layers.Dense(256, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(128, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(10, activation="softmax"),
        ]
    )
    return model


def build_cnn_model():
    model = keras.Sequential(
        [
            layers.Conv2D(
                32, kernel_size=(3, 3), activation="relu", input_shape=(28, 28, 1)
            ),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(0.25),
            layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(0.25),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(10, activation="softmax"),
        ]
    )
    return model


cnn_model = build_cnn_model()


cnn_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)


cnn_model.summary()

print("Обучение сверточной нейронной сети...")
cnn_history = cnn_model.fit(
    x_train_cnn, y_train, batch_size=120, epochs=15, validation_split=0.1, verbose=1
)
cnn_model.save("mnist_cnn_model.keras")
# loaded_model = keras.models.load_model('mnist_mlp_model.h5')
cnn_model.save_weights("cnn.weights.h5")

cnn_test_loss, cnn_test_accuracy = cnn_model.evaluate(x_test_cnn, y_test, verbose=0)
print(f"\nТочность CNN на тестовой выборке: {cnn_test_accuracy:.4f}")


plt.figure(figsize=(12, 5))


plt.subplot(1, 2, 1)

plt.plot(
    cnn_history.history["val_accuracy"], label="CNN Validation Accuracy", linewidth=2
)
plt.title("Сравнение точности валидации")
plt.xlabel("Эпохи")
plt.ylabel("Точность")
plt.legend()
plt.grid(True)


plt.subplot(1, 2, 2)

plt.plot(cnn_history.history["val_loss"], label="CNN Validation Loss", linewidth=2)

plt.xlabel("Эпохи")
plt.ylabel("Потери")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
