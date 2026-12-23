"""Train the TensorFlow gesture classifier from data/gestures.csv."""
import csv
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow import keras

from config import DATA_PATH, MODEL_PATH, LABELS_PATH

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

with open(DATA_PATH, encoding="utf-8") as f:
    rows = list(csv.reader(f))[1:]
if len(rows) < 100:
    raise SystemExit("Not enough data. Run collect_data.py first (aim for 300 samples per gesture).")

names = [r[0] for r in rows]
X = np.array([[float(v) for v in r[1:]] for r in rows], dtype=np.float32)
classes = sorted(set(names))
idx = {c: i for i, c in enumerate(classes)}
y = np.array([idx[n] for n in names])

counts = {c: int((y == i).sum()) for c, i in idx.items()}
print("Samples per class:", counts)
if min(counts.values()) < 30:
    print("WARNING: some classes have fewer than 30 samples; accuracy will suffer.")

rng = np.random.default_rng(42)
perm = rng.permutation(len(X))
X, y = X[perm], y[perm]
split = int(0.8 * len(X))
Xtr, ytr, Xva, yva = X[:split], y[:split], X[split:], y[split:]

# data augmentation: add noisy copies of the training set
noise = rng.normal(0, 0.02, Xtr.shape).astype(np.float32)
Xtr = np.concatenate([Xtr, Xtr + noise])
ytr = np.concatenate([ytr, ytr])

model = keras.Sequential([
    keras.layers.Input(shape=(63,)),
    keras.layers.Dense(128, activation="relu"),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(len(classes), activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
history = model.fit(
    Xtr, ytr, validation_data=(Xva, yva), epochs=80, batch_size=32, verbose=2,
    callbacks=[keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)],
)

loss, acc = model.evaluate(Xva, yva, verbose=0)
print(f"\nValidation accuracy: {acc * 100:.1f}%")

preds = model.predict(Xva, verbose=0).argmax(axis=1)
cm = np.zeros((len(classes), len(classes)), dtype=int)
for t, p in zip(yva, preds):
    cm[t, p] += 1
print("\nConfusion matrix (rows = true, cols = predicted):")
print(classes)
print(cm)

model.save(MODEL_PATH)
with open(LABELS_PATH, "w", encoding="utf-8") as f:
    json.dump(classes, f)

# reports for your README / portfolio
plt.figure(figsize=(6, 4))
plt.plot(history.history["accuracy"], label="train")
plt.plot(history.history["val_accuracy"], label="validation")
plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend(); plt.title("Training accuracy")
plt.tight_layout(); plt.savefig("reports/training_accuracy.png", dpi=150); plt.close()

plt.figure(figsize=(7, 6))
plt.imshow(cm, cmap="Blues")
plt.xticks(range(len(classes)), classes, rotation=45, ha="right")
plt.yticks(range(len(classes)), classes)
for i in range(len(classes)):
    for j in range(len(classes)):
        plt.text(j, i, cm[i, j], ha="center", va="center")
plt.title(f"Confusion matrix (val acc {acc * 100:.1f}%)")
plt.tight_layout(); plt.savefig("reports/confusion_matrix.png", dpi=150); plt.close()
print("\nSaved model to", MODEL_PATH, "and charts to reports/")
