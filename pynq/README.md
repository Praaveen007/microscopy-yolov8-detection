# PYNQ-Z2 bring-up (ONNX Runtime on the Zynq ARM cores)

These are the notebooks from the PYNQ-Z2 board, recovered from its `jupyter_notebooks` folder. They cover the first deployment step: running the YOLOv8 ONNX model on the board's ARM Cortex-A9 cores, with no FPGA acceleration yet.

## Board environment

| Item | Version |
|---|---|
| OS | PYNQ image on Ubuntu 22.04 (jammy), armv7l |
| Python | 3.10 |
| OpenCV | 4.5.4 (preinstalled) |
| NumPy | 1.21.5 (preinstalled) |
| ONNX Runtime | 1.10.0, prebuilt `onnxruntime-1.10.0-cp310-cp310-linux_armv7l.whl` |

## What happened

1. **Ultralytics would not install.** `pip install ultralytics` could not reach the package index from the board. This is why the board uses the ONNX model and ONNX Runtime instead of PyTorch.
2. **No ONNX Runtime package was available.** `apt` has no `python3-onnxruntime`, and loading the shared library directly from a source build failed.
3. **The prebuilt armv7 wheel worked.** Installing it from a local file also pulled in `flatbuffers`. It imports with `ort.__version__ = 1.10.0` on the CPU execution provider (`notebooks/01_onnxruntime_install_pynq.ipynb`).
4. **On-board inference script.** `notebooks/02_yolo_onnx_inference_pynq.ipynb` loads `best.onnx` at 640 px and runs one image (`test.jpg`). It then draws the highest-scoring box and times `session.run`. The recovered files have no saved output from this run, and the 640 px `best.onnx` it used was not among them.

## Running the main model on the board

`scripts/infer_onnx.py` needs only NumPy, OpenCV and ONNX Runtime, and all three are already on the board after step 3. It is the better script to run there. The notebook script is a single-image test with two problems:
- It scales box coordinates as if they were normalised, so boxes can be drawn in the wrong place.
- It computes precision and recall from one hand-set label.

The repo script does letterboxing, correct scaling and per-class NMS.

```
python3 scripts/infer_onnx.py weights/yolov8s_plankton_best.onnx pynq --out pynq/out
```

On a laptop CPU, this command finds one Zooplankton detection in `test.jpg` in about 0.74 s. Latency on the board's Cortex-A9 has not been measured yet.

## Not included

- The 185 MB ONNX Runtime source build folder (`onnxruntime-armv7/`) and the wheel file. Build them from the ONNX Runtime sources for `linux_armv7l`, Python 3.10.
- Stock PYNQ example notebooks, and notebooks holding only failed install attempts. Those attempts are summarised above.

## Next steps

- Measure Cortex-A9 latency for the 1024 px and 640 px models.
- Move the backbone convolutions to the programmable logic, for example with a quantized model through hls4ml or a custom HLS conv engine.
