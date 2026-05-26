from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten, Dense


def build_model():

    model = Sequential([

        # First convolution layer
        Conv2D(
            32,
            (3, 3),
            activation='relu',
            input_shape=(28, 28, 1)
        ),

        # Reduce image size
        MaxPooling2D((2, 2)),

        # Second convolution layer
        Conv2D(
            64,
            (3, 3),
            activation='relu'
        ),

        # Reduce dimensions again
        MaxPooling2D((2, 2)),

        # Convert to 1D
        Flatten(),

        # Hidden layer
        Dense(128, activation='relu'),

        # Output layer (digits 0–9)
        Dense(10, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model