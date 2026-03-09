# Facial Emotion Recognition — CNN

A Convolutional Neural Network (CNN) that classifies facial emotions from images into 3 categories: **Happy**, **Sad**, and **Neutral**.

Built with Python, TensorFlow, and OpenCV.

---

## Results

| Metric | Score |
|---|---|
| Test Accuracy | **84.83%** |
| Macro AUC | **0.9512** |
| Happy F1 | 0.94 |
| Sad F1 | 0.77 |
| Neutral F1 | 0.79 |

---

## Project Structure

```
├── src/
│   ├── config.py        # All settings in one place
│   ├── data_loader.py   # Image loading and train/val/test split
│   ├── model.py         # CNN architecture
│   ├── train.py         # Training script + metrics + plots
│   └── evaluate.py      # Evaluation using saved weights
├── models/              # Saved weights (not uploaded to GitHub)
├── Data/                # Dataset (not uploaded to GitHub)
│   ├── happy/
│   ├── sad/
│   └── neutral/
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Model Architecture

```
Input (64x64x3)
│
├── Conv2D(32) → BatchNorm → Conv2D(32) → BatchNorm → MaxPool → Dropout
├── Conv2D(64) → BatchNorm → Conv2D(64) → BatchNorm → MaxPool → Dropout
├── Conv2D(128) → BatchNorm → Conv2D(128) → BatchNorm → MaxPool → Dropout
│
├── GlobalAveragePooling2D
├── Dense(256) → BatchNorm → Dropout(0.5)
├── Dense(128) → Dropout(0.3)
└── Dense(3, softmax)
```

**Total parameters:** 356,131

---

## Dataset

Images are organized into folders by class inside the `Data/` directory.

Compatible with the [Kaggle FER Dataset](https://www.kaggle.com/datasets/fahadullaha/facial-emotion-recognition-dataset).

| Class | Images |
|---|---|
| Happy | 11,398 |
| Neutral | 8,166 |
| Sad | 6,535 |
| **Total** | **26,099** |

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Usage

**1. Train the model:**
```bash
python src/train.py
```

This will:
- Load and split the dataset
- Apply data augmentation
- Train the CNN for up to 50 epochs
- Save weights to `models/emotion_weights.weights.h5`
- Print all metrics and save plots

**2. Evaluate the model:**
```bash
python src/evaluate.py
```

This will load the saved weights and print all metrics again.

---

## Output Files

| File | Description |
|---|---|
| `confusion_matrix.png` | Confusion matrix per class |
| `roc_curve.png` | ROC curve with AUC per class |
| `training_history.png` | Accuracy and loss over epochs |

---

## Configuration

All settings are in `src/config.py`:

| Parameter | Default | Description |
|---|---|---|
| `LABELS` | `["happy", "sad", "neutral"]` | Emotion classes |
| `IMG_SIZE` | `(64, 64)` | Input image size |
| `BATCH_SIZE` | `32` | Training batch size |
| `EPOCHS` | `50` | Max training epochs |
| `LEARNING_RATE` | `1e-3` | Initial Adam learning rate |
| `EARLY_STOPPING_PATIENCE` | `10` | Stop if no improvement |

---

## Training Details

- **Data Augmentation** — rotation, flip, zoom, shift to reduce overfitting
- **Class Weights** — balanced to handle unequal class distribution
- **EarlyStopping** — stops training when validation loss stops improving
- **ReduceLROnPlateau** — reduces learning rate when stuck

---

## Requirements

- Python 3.9+
- TensorFlow 2.13
- OpenCV
- NumPy
- Scikit-learn
- Matplotlib