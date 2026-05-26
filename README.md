# Handwritten Character Recognition using CNN

## Project Overview

This project is a Handwritten Character Recognition System developed using Convolutional Neural Networks (CNN). The model identifies handwritten digits from uploaded images using deep learning and image preprocessing techniques.

The project uses the MNIST dataset for training and supports prediction on custom handwritten images through an interactive Streamlit web interface.

---

## Features

- Handwritten digit recognition (0–9)
- CNN-based deep learning model
- Image preprocessing using OpenCV
- Upload handwritten digit images for prediction
- Confidence score display
- Streamlit-based user interface

---

## Technologies Used

- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Matplotlib
- Streamlit
- Pillow

---

## Dataset

MNIST Dataset

- 60,000 training images
- 10,000 testing images
- Grayscale handwritten digit images (28×28)

---

## Project Structure

```text
Handwritten-Character-Recognition/
│
├── dataset/
│
├── saved_models/
│   └── cnn_model.keras
│
├── sample_images/
│
├── src/
│   ├── preprocess.py
│   ├── dataset_loader.py
│   ├── model.py
│   ├── train.py
│   └── predict.py
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Installation

Clone the repository:

```bash
git clone <repository-link>
cd Handwritten-Character-Recognition
```

Create virtual environment:

```bash
python -m venv venv
```

Activate virtual environment:

Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## How to Run

### Train Model

```bash
python -m src.train
```

### Run Prediction Script

```bash
python -m src.predict
```

### Launch Streamlit App

```bash
streamlit run app.py
```

---

## Model Architecture

The project uses a CNN architecture consisting of:

- Convolutional Layers
- Max Pooling Layers
- Flatten Layer
- Dense Layers
- Softmax Output Layer

---

## Future Improvements

- Alphabet recognition using EMNIST
- Real-time webcam digit recognition
- Word-level handwritten recognition
- Character sequence modeling using CRNN

---

## Sample Output

Upload handwritten image → Predict digit → Display confidence score

Example:

```text
Predicted Digit: 8
Confidence: 96.45%
```

---

## Author

Shramika Shukla