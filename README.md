# TinyML: Gole Recognition on Raspberry Pi

A lightweight CNN trained on the Kaggle Gole numerals dataset, quantized to full **int8** TFLite, and benchmarked with `tflite-runtime` on a Raspberry Pi.

## Gole Packages & Licence Attribution
- **Official Font:** [esetu-solutions/gole-number-system-fonts](https://github.com/esetu-solutions/gole-number-system-fonts) (kept unmodified under the Gole Number System Community Licence: https://www.esetu.in/gole-number-system/licence).
- **Dataset:** [revelly/gole-numerals-dataset](https://www.kaggle.com/datasets/revelly/gole-numerals-dataset) (check dataset licence before commercial use).

## Setup
```bash
pip install tensorflow pillow numpy psutil
python train.py
python quantize.py
python inference.py --model models/gole_cnn_int8.tflite --image path/to/sample.png
```

## Hardware & Results
| Metric | Value | Status |
| --- | --- | --- |
| Device | Raspberry Pi (update with exact model, RAM, clock speed) | Pending / Measured |
| Float32 Model Size | _run `quantize.py`_ | Pending |
| INT8 Model Size | _run `quantize.py`_ | Pending |
| Float32 vs INT8 Accuracy | _run `quantize.py`_ | Pending |
| Peak RAM / RSS Delta | _run `inference.py` on Pi_ | Pending |
| Latency per Digit | _run `inference.py` on Pi_ | Pending |