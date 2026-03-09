import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    ConfusionMatrixDisplay,
)

from config import LABELS, IMG_SIZE, X_TEST_PATH, Y_TEST_PATH, WEIGHTS_PATH
from model import build_model

x_test = np.load(X_TEST_PATH)
y_test = np.load(Y_TEST_PATH)
print("Test set loaded!")


model = build_model(input_shape=(*IMG_SIZE, 3), num_classes=len(LABELS))
model.load_weights(WEIGHTS_PATH)
print(f"Weights loaded from -> {WEIGHTS_PATH}\n")


y_pred_probs = model.predict(x_test, verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)


loss, acc = model.evaluate(x_test, y_test, verbose=0)
print("=" * 45)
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