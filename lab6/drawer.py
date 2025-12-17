import numpy as np
from tensorflow import keras
import cv2

# Загружаем сохраненную модель
print("Загрузка модели...")
model = keras.models.load_model("mnist_cnn_model.keras")
print("Модель загружена успешно!")


def draw_with_opencv():
    print("\n=== Режим рисования OpenCV ===")
    print("Инструкции:")
    print("1. Рисуйте цифру белым цветом на черном фоне")
    print("2. Нажмите 'r' для распознавания")
    print("3. Нажмите 'c' для очистки")
    print("4. Нажмите 'q' для выхода")

    drawing = np.zeros((280, 280), dtype=np.uint8)

    drawing_mode = False
    last_point = None

    def draw_line(img, start, end, color=255, thickness=15):
        cv2.line(img, start, end, color, thickness)

    while True:
        display = cv2.resize(drawing, (560, 560), interpolation=cv2.INTER_NEAREST)
        cv2.imshow("Рисование цифры (R-распознать, C-очистить, Q-выход)", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("c"):
            drawing = np.zeros((280, 280), dtype=np.uint8)
            print("Холст очищен")
        elif key == ord("r"):
            img_resized = cv2.resize(drawing, (28, 28), interpolation=cv2.INTER_AREA)
            img_normalized = img_resized.astype("float32") / 255.0

            predictions = model.predict(img_normalized.reshape(1, 28, 28), verbose=0)
            predicted_digit = np.argmax(predictions[0])
            confidence = np.max(predictions[0])

            print(f"\nРезультат распознавания:")
            print(f"Цифра: {predicted_digit}")
            print(f"Уверенность: {confidence:.2%}")
            print("Распределение вероятностей:")
            for i, prob in enumerate(predictions[0]):
                print(f"  {i}: {prob:.2%}")

            result_img = cv2.resize(
                img_resized, (280, 280), interpolation=cv2.INTER_NEAREST
            )
            cv2.putText(
                result_img,
                f"Predicted: {predicted_digit} ({confidence:.1%})",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                255,
                2,
            )
            cv2.imshow("Результат распознавания", result_img)

        def mouse_callback(event, x, y, flags, param):
            nonlocal drawing_mode, last_point

            x = x // 2
            y = y // 2

            if event == cv2.EVENT_LBUTTONDOWN:
                drawing_mode = True
                last_point = (x, y)
            elif event == cv2.EVENT_MOUSEMOVE:
                if drawing_mode and last_point:
                    draw_line(drawing, last_point, (x, y))
                    last_point = (x, y)
            elif event == cv2.EVENT_LBUTTONUP:
                drawing_mode = False
                last_point = None

        cv2.setMouseCallback(
            "Рисование цифры (R-распознать, C-очистить, Q-выход)", mouse_callback
        )

    cv2.destroyAllWindows()


if __name__ == "__main__":
    draw_with_opencv()
