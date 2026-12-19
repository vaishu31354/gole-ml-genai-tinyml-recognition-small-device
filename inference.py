import argparse
import os
import time
import numpy as np
from PIL import Image

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    from tensorflow.lite.python.interpreter import Interpreter

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

def load_labels(path="models/labels.txt"):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

def preprocess_image(image_path, img_size=(28, 28)):
    img = Image.open(image_path).convert("L").resize(img_size)
    return np.expand_dims(np.array(img, dtype=np.float32), axis=-1)

def main():
    parser = argparse.ArgumentParser(description="Run INT8 Gole digit inference on Raspberry Pi")
    parser.add_argument("--model", default="models/gole_cnn_int8.tflite")
    parser.add_argument("--image", required=True, help="Path to a stored grayscale/RGB glyph image")
    parser.add_argument("--labels", default="models/labels.txt")
    parser.add_argument("--runs", type=int, default=50, help="Benchmark iterations")
    args = parser.parse_args()

    proc = psutil.Process(os.getpid()) if HAS_PSUTIL else None
    mem_before = proc.memory_info().rss / (1024 * 1024) if proc else 0.0

    interpreter = Interpreter(model_path=args.model)
    interpreter.allocate_tensors()

    mem_after = proc.memory_info().rss / (1024 * 1024) if proc else 0.0
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]
    in_scale, in_zero = in_det["quantization"]

    img = preprocess_image(args.image, (in_det["shape"][2], in_det["shape"][1]))
    if in_det["dtype"] == np.int8:
        inp = np.round(img / in_scale + in_zero).astype(np.int8)
    else:
        inp = img.astype(in_det["dtype"])
    inp = np.expand_dims(inp, axis=0)

    # Warm-up
    interpreter.set_tensor(in_det["index"], inp)
    interpreter.invoke()

    # Measure latency
    t0 = time.perf_counter()
    for _ in range(args.runs):
        interpreter.set_tensor(in_det["index"], inp)
        interpreter.invoke()
    t1 = time.perf_counter()

    avg_ms = ((t1 - t0) / args.runs) * 1000.0
    out = interpreter.get_tensor(out_det["index"])[0]
    pred_idx = int(np.argmax(out))
    labels = load_labels(args.labels)
    pred_label = labels[pred_idx] if pred_idx < len(labels) else str(pred_idx)
    size_kb = os.path.getsize(args.model) / 1024.0

    print(f"Predicted Gole class: {pred_label} (index {pred_idx})")
    print(f"[MEASURED] Model size:       {size_kb:.2f} KB")
    print(f"[MEASURED] Avg latency:      {avg_ms:.3f} ms/digit ({args.runs} runs)")
    if HAS_PSUTIL:
        print(f"[MEASURED] Process RSS delta: {max(0.0, mem_after - mem_before):.2f} MB (total RSS: {mem_after:.2f} MB)")

if __name__ == "__main__":
    main()