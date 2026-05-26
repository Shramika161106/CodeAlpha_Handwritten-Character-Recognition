from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical


def load_dataset():
    # Load dataset
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    # Normalize pixel values (0–255 → 0–1)
    x_train = x_train / 255.0
    x_test = x_test / 255.0

    # Reshape for CNN
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)

    # One-hot encode labels
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)

    return x_train, y_train, x_test, y_test