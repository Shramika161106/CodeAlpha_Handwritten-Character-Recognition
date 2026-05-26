from src.dataset_loader import load_dataset
from src.model import build_model


def train_model():

    # Load dataset
    x_train, y_train, x_test, y_test = load_dataset()

    # Build CNN model
    model = build_model()

    # Train model
    model.fit(
        x_train,
        y_train,
        epochs=10,
        validation_data=(x_test, y_test)
    )

    # Save model
    model.save("saved_models/cnn_model.keras")

    print("Model saved successfully!")


if __name__ == "__main__":
    train_model()