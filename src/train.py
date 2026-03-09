import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    ConfusionMatrixDisplay,
)

from config import (
    DATASET_PATH, LABELS, IMG_SIZE,
    BATCH_SIZE, EPOCHS,
    EARLY_STOPPING_PATIENCE, REDUCE_LR_PATIENCE, REDUCE_LR_FACTOR, MIN_LR,
    X_TEST_PATH, Y_TEST_PATH, WEIGHTS_PATH,
    TEST_SIZE, VAL_SIZE, RANDOM_STATE,
)
from data_loader import load_data, split_data
from model import build_model

x, y = load_data(DATASET_PATH, LABELS, img_size=IMG_SIZE)
x_train, x_val, x_test, y_train, y_val, y_test = split_data(
    x, y, test_size=TEST_SIZE, val_size=VAL_SIZE, random_state=RANDOM_STATE
)

np.save(X_TEST_PATH, x_test)
np.save(Y_TEST_PATH, y_test)
print(f"Test set saved -> {X_TEST_PATH}, {Y_TEST_PATH}")

datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.1,
)
datagen.fit(x_train)

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)
class_weight_dict = dict(enumerate(class_weights))
print("Class weights:", {LABELS[i]: round(w, 2) for i, w in class_weight_dict.items()})


model = build_model(input_shape=(*IMG_SIZE, 3), num_classes=len(LABELS))
model.summary()


callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=EARLY_STOPPING_PATIENCE,
        restore_best_weights=True, verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=REDUCE_LR_FACTOR,
        patience=REDUCE_LR_PATIENCE, min_lr=MIN_LR, verbose=1
    ),
]

history = model.fit(
    datagen.flow(x_train, y_train, batch_size=BATCH_SIZE),
    steps_per_epoch=len(x_train) // BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=(x_val, y_val),
    callbacks=callbacks,
    class_weight=class_weight_dict,
)

os.makedirs(os.path.dirname(WEIGHTS_PATH), exist_ok=True)
model.save_weights(WEIGHTS_PATH)
print(f"Weights saved -> {WEIGHTS_PATH}")


y_pred_probs = model.predict(x_test, verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)

loss, acc = model.evaluate(x_test, y_test, verbose=0)
print("\n" + "=" * 45)
print("  Keras Metrics")
print("=" * 45)
print(f"  Loss     : {loss:.4f}")
print(f"  Accuracy : {acc:.4f}  ({acc*100:.2f}%)")

print("\n" + "=" * 45)
print("  Classification Report")
print("=" * 45)
print(classification_report(y_test, y_pred, target_names=LABELS))

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=LABELS)
fig, ax = plt.subplots(figsize=(6, 5))
disp.plot(cmap="Blues", ax=ax)
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.close()
print("Confusion matrix saved -> confusion_matrix.png")

num_classes = len(LABELS)
y_test_onehot = np.eye(num_classes)[y_test.astype(int)]
auc = roc_auc_score(y_test_onehot, y_pred_probs, multi_class="ovr", average="macro")
print("\n" + "=" * 45)
print("  ROC-AUC")
print("=" * 45)
print(f"  Macro AUC : {auc:.4f}")

plt.figure(figsize=(7, 5))
for i, label in enumerate(LABELS):
    fpr, tpr, _ = roc_curve(y_test_onehot[:, i], y_pred_probs[:, i])
    class_auc = roc_auc_score(y_test_onehot[:, i], y_pred_probs[:, i])
    plt.plot(fpr, tpr, label=f"{label} (AUC = {class_auc:.3f})")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve — One vs Rest")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("roc_curve.png", dpi=150)
plt.close()
print("ROC curves saved -> roc_curve.png")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(history.history["accuracy"], label="Train")
ax1.plot(history.history["val_accuracy"], label="Val")
ax1.set_title("Accuracy")
ax1.set_xlabel("Epoch")
ax1.legend()
ax2.plot(history.history["loss"], label="Train")
ax2.plot(history.history["val_loss"], label="Val")
ax2.set_title("Loss")
ax2.set_xlabel("Epoch")
ax2.legend()
plt.tight_layout()
plt.savefig("training_history.png", dpi=150)
plt.close()
print("Training history saved -> training_history.png")