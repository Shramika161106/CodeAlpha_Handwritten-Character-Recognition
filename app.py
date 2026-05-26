import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image


# Load model
model = load_model("saved_models/cnn_model.keras")


def predict_digit(image):

    # Convert to grayscale
    image = image.convert("L")

    # Convert to numpy array
    image = np.array(image)

    # Invert image
    image = cv2.bitwise_not(image)

    # Threshold
    _, image = cv2.threshold(
        image,
        50,
        255,
        cv2.THRESH_BINARY
    )

    # Find contours
    contours, _ = cv2.findContours(
        image,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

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

    # Resize
    digit = cv2.resize(digit, (28, 28))

    # Normalize
    digit = digit.astype("float32") / 255.0

    # Reshape
    digit = digit.reshape(1, 28, 28, 1)

    # Predict
    prediction = model.predict(digit)

    predicted_digit = np.argmax(prediction)
    confidence = np.max(prediction) * 100

    return predicted_digit, confidence


# UI
st.title("Handwritten Digit Recognition")

uploaded_file = st.file_uploader(
    "Upload a handwritten digit image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    digit, confidence = predict_digit(image)

    st.success(f"Predicted Digit: {digit}")
    st.info(f"Confidence: {confidence:.2f}%")