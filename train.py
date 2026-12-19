import os
import pathlib
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Update this path after downloading/unzipping the Kaggle dataset:
# https://www.kaggle.com/datasets/revelly/gole-numerals-dataset
DATA_DIR = os.getenv("GOLE_DATA_DIR", "data/gole-numerals-dataset")
IMG_SIZE = (28, 28)
BATCH_SIZE = 32
EPOCHS = 12
SEED = 42

data_path = pathlib.Path(DATA_DIR)
if not data_path.exists():
    raise FileNotFoundError(
        f"Dataset not found at '{DATA_DIR}'. Download from Kaggle and extract it there, "
        "or set GOLE_DATA_DIR in your environment."
    )

train_ds = keras.utils.image_dataset_from_directory(
    data_path,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    color_mode="grayscale",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
)

val_ds = keras.utils.image_dataset_from_directory(
    data_path,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    color_mode="grayscale",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
)

class_names = train_ds.class_names
num_classes = len(class_names)
print(f"Detected {num_classes} classes: {class_names[:10]}{'...' if num_classes > 10 else ''}")

# Save class labels for Raspberry Pi inference
os.makedirs("models", exist_ok=True)
with open("models/labels.txt", "w", encoding="utf-8") as f:
    for name in class_names:
        f.write(f"{name}\n")

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# Tiny CNN designed for low-power devices / Raspberry Pi
model = keras.Sequential([
    layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 1)),
    layers.Rescaling(1.0 / 255.0),
    layers.Conv2D(16, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D(),
    layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D(),
    layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.2),
    layers.Dense(num_classes, activation="softmax"),
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)
loss, acc = model.evaluate(val_ds, verbose=0)
print(f"[MEASURED] Float32 validation accuracy: {acc * 100:.2f}% (loss: {loss:.4f})")

model.save("models/gole_cnn_float32.keras")
print("Saved models/gole_cnn_float32.keras")