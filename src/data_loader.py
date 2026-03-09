import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def load_data(dataset_path, labels, img_size=(64, 64)):
    x = []
    y = []

    for label in labels:
        folder_path = os.path.join(dataset_path, label)
        print("Loading:", folder_path)
        for filename in os.listdir(folder_path):
            if os.path.splitext(filename)[1].lower() not in IMAGE_EXTENSIONS:
                continue
            img_path = os.path.join(folder_path, filename)
            img = cv2.imread(img_path)
            if img is None:
                print(f"[WARNING] Skipping: {img_path}")
                continue
            img = cv2.resize(img, img_size)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            x.append(img)
            y.append(labels.index(label))

    x = np.array(x, dtype="float32") / 255.0
    y = np.array(y)

    print("Dataset loaded!")
    print("X shape:", x.shape)
    print("Y shape:", y.shape)
    print("Class distribution:", {labels[i]: int(np.sum(y == i)) for i in range(len(labels))})

    return x, y


def split_data(x, y, test_size=0.2, val_size=0.5, random_state=42):
    x_train, x_temp, y_train, y_temp = train_test_split(
        x, y, test_size=test_size, random_state=random_state, shuffle=True, stratify=y
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=val_size, random_state=random_state, shuffle=True, stratify=y_temp
    )

    print("Train:", x_train.shape)
    print("Val:  ", x_val.shape)
    print("Test: ", x_test.shape)

    return x_train, x_val, x_test, y_train, y_val, y_test