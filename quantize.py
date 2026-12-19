import os
import pathlib
import numpy as np
import tensorflow as tf
from tensorflow import keras

DATA_DIR = os.getenv("GOLE_DATA_DIR", "data/gole-numerals-dataset")
IMG_SIZE = (28, 28)
BATCH_SIZE = 32
SEED = 42

model = keras.models.load_model("models/gole_cnn_float32.keras")

val_ds = keras.utils.image_dataset_from_directory(
    pathlib.Path(DATA_DIR),
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    color_mode="grayscale",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
)

# Evaluate float32 baseline
_, float_acc = model.evaluate(val_ds, verbose=0)

# Representative dataset for int8 calibration
def representative_data_gen():
    for images, _ in val_ds.take(10):
        for img in images:
            yield [tf.expand_dims(tf.cast(img, tf.float32), axis=0)]

# Save float32 TFLite for size comparison
converter_fp32 = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_fp32 = converter_fp32.convert()
fp32_path = "models/gole_cnn_fp32.tflite"
with open(fp32_path, "wb") as f:
    f.write(tflite_fp32)

# Convert to full INT8 TFLite
converter_int8 = tf.lite.TFLiteConverter.from_keras_model(model)
converter_int8.optimizations = [tf.lite.Optimize.DEFAULT]
converter_int8.representative_dataset = representative_data_gen
converter_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter_int8.inference_input_type = tf.int8
converter_int8.inference_output_type = tf.int8

tflite_int8 = converter_int8.convert()
int8_path = "models/gole_cnn_int8.tflite"
with open(int8_path, "wb") as f:
    f.write(tflite_int8)

# Evaluate INT8 TFLite on the same validation set
interpreter = tf.lite.Interpreter(model_path=int8_path)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()[0]
output_details = interpreter.get_output_details()[0]

in_scale, in_zero = input_details["quantization"]
correct = 0
total = 0

for images, labels in val_ds:
    for img, label in zip(images.numpy(), labels.numpy()):
        img_q = np.round(img / in_scale + in_zero).astype(np.int8)
        img_q = np.expand_dims(img_q, axis=0)
        interpreter.set_tensor(input_details["index"], img_q)
        interpreter.invoke()
        out = interpreter.get_tensor(output_details["index"])[0]
        if int(np.argmax(out)) == int(label):
            correct += 1
        total += 1

int8_acc = correct / total if total else 0.0
fp32_kb = os.path.getsize(fp32_path) / 1024.0
int8_kb = os.path.getsize(int8_path) / 1024.0

print(f"[MEASURED] Float32 TFLite size: {fp32_kb:.2f} KB | Accuracy: {float_acc * 100:.2f}%")
print(f"[MEASURED] INT8 TFLite size:    {int8_kb:.2f} KB | Accuracy: {int8_acc * 100:.2f}%")
print(f"[MEASURED] Accuracy delta (int8 - float32): {(int8_acc - float_acc) * 100:+.2f}%")