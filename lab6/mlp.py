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
print(x_test.shape)


def build_mlp_model():
    model = keras.Sequential(
        [
            layers.Flatten(input_shape=(28, 28)),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(10, activation="softmax"),
        ]
    )
    return model


# mlp_model = build_mlp_model()


# mlp_model.compile(
#     optimizer=keras.optimizers.Adam(learning_rate=0.001),
#     loss="categorical_crossentropy",
#     metrics=["accuracy"],
# )


# # mlp_model.summary()


# print("Обучение многослойного персептрона...")
# mlp_history = mlp_model.fit(
#     x_train,
#     y_train,
#     batch_size=120,
#     epochs=40,
#     validation_split=0.1,
#     verbose=1,
# )


# mlp_test_loss, mlp_test_accuracy = mlp_model.evaluate(x_test, y_test, verbose=0)
# print(f"\nТочность MLP на тестовой выборке: {mlp_test_accuracy:.4f}")
# mlp_model.save("mnist_mlp_model.keras")
# loaded_model = keras.models.load_model("mnist_mlp_model.h5")
# mlp_model.save_weights("mlp.weights.h5")


# # new_model.load_weights('mlp_weights.h5')
def train_and_evaluate(epochs_list, batch_size=120):
    results = {}

    for epochs in epochs_list:
        print(f"\n--- Обучение модели с epochs={epochs}, batch_size={batch_size} ---")

        model = build_mlp_model()
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )

        import time

        start_time = time.time()

        history = model.fit(
            x_train,
            y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_split=0.1,
            verbose=0,
        )

        training_time = time.time() - start_time

        test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)

        results[epochs] = {
            "training_time": training_time,
            "test_accuracy": test_accuracy,
            "final_train_accuracy": history.history["accuracy"][-1],
            "final_val_accuracy": history.history["val_accuracy"][-1],
        }

        print(f"Время обучения: {training_time:.2f} сек.")
        print(f"Точность на тесте: {test_accuracy:.4f}")

    return results


# Параметры для исследования
epochs_to_test = [5, 10, 20, 30]
mlp_results = train_and_evaluate(epochs_to_test, batch_size=120)

# Визуализация результатов
plt.figure(figsize=(12, 4))

# График точности на тесте
plt.subplot(1, 2, 1)
epochs_list = list(mlp_results.keys())
test_accs = [mlp_results[e]["test_accuracy"] for e in epochs_list]
plt.plot(epochs_list, test_accs, marker="o", linewidth=2, markersize=8)
plt.title("Зависимость точности от количества эпох")
plt.xlabel("Количество эпох")
plt.ylabel("Точность на тесте")
plt.grid(True)

# График времени обучения
plt.subplot(1, 2, 2)
training_times = [mlp_results[e]["training_time"] for e in epochs_list]
plt.plot(
    epochs_list, training_times, marker="s", color="red", linewidth=2, markersize=8
)
plt.title("Зависимость времени обучения от количества эпох")
plt.xlabel("Количество эпох")
plt.ylabel("Время обучения (сек)")
plt.grid(True)

plt.tight_layout()
plt.show()
