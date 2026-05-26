import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model


def predict_character(image_path):

    # Load trained model
    model = load_model("saved_models/cnn_model.keras")

    # Read image
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # Invert image (white digit on black background)
    image = cv2.bitwise_not(image)

    # Binary threshold
    _, image = cv2.threshold(image, 50, 255, cv2.THRESH_BINARY)

    # Find digit contour
    contours, _ = cv2.findContours(
        image,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Largest contour = digit
    largest_contour = max(contours, key=cv2.contourArea)

    x, y, w, h = cv2.boundingRect(largest_contour)

    # Crop digit
    digit = image[y:y+h, x:x+w]

    # Add padding
    digit = cv2.copyMakeBorder(
        digit,
        20, 20, 20, 20,
        cv2.BORDER_CONSTANT,
        value=0
    )

    # Resize to MNIST size
    digit = cv2.resize(digit, (28, 28))

    # Normalize
    digit = digit.astype("float32") / 255.0

    # Preview processed image
    plt.imshow(digit, cmap="gray")
    plt.title("Processed Image")
    plt.show()

    # Reshape
    digit = digit.reshape(1, 28, 28, 1)

    # Predict
    prediction = model.predict(digit)

    predicted_digit = np.argmax(prediction)
    confidence = np.max(prediction) * 100

    print(f"Predicted Digit: {predicted_digit}")
    print(f"Confidence: {confidence:.2f}%")


if __name__ == "__main__":
    predict_character("sample_images/test_digit.png")