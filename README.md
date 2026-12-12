# Embedded Intelligent Microscopy System for Aquatic Microorganism Detection

Detection, classification and counting of aquatic microorganisms (**phytoplankton** and **zooplankton**)
in microscope images with **YOLOv8**, exported to **ONNX** and run with **ONNX Runtime**, which is the
portable inference path towards an embedded or FPGA (PYNQ-Z2) deployment.

![Sample detections](results/samples/SNAP-141001-0308_jpg.rf.773096b7c90f280b2480a7131b6cdf0f.jpg)

## Dataset

**DeepSea Detectives** (Roboflow, CC BY 4.0) —
https://universe.roboflow.com/rahul-sivesh-tywbb/deepsea-detectives-qpnel

| Version | Train | Valid | Test | Classes |
|---|---|---|---|---|
| v2 (run 1) | 197 | 12 | 3 | Phytoplankton, Zooplankton |
| v3 (run 2) | 1,230 | 105 | 51 | Phytoplankton (1,514 boxes), Zooplankton (806 boxes) |

Dataset v2 is stored in full (`data/v2/`). For v3, the validation and test splits are stored (`data/v3/`);
download the train split from Roboflow in YOLOv8 format into `data/v3/train/` to train. The v3 export carries an extra class `'0'` with 6 boxes in total; it is a labelling
leftover and has no test instances.

## Model

**Main model: YOLOv8s, 1024 × 1024 input, 120-epoch training schedule, 2 classes (Phytoplankton, Zooplankton)**,
trained on DeepSea Detectives v3. A first YOLOv8n model at 640 px on dataset v2 is kept for comparison.

| Run | Model | Image size | Schedule | Checkpoint in this repo | Val mAP50 | Val mAP50-95 |
|---|---|---|---|---|---|---|
| 1 | YOLOv8n | 640 | 50 epochs | best of 50 (epoch 25) | 0.588 | 0.318 |
| 2 (main) | YOLOv8s | 1024 | 120 epochs | best saved by 20 Jan 2026 (epoch 10 of the 12 logged) | 0.566 | 0.342 |

Training curves, settings (`args.yaml`) and plots are in `results/run1_yolov8n/` and `results/run2_yolov8s/`.
When the weights from the end of the 120-epoch schedule are added, `weights/` and the numbers below are updated.

## Results of the main model (`weights/yolov8s_plankton_best.pt`)

| Split | Images | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| Validation | 105 | 0.621 | 0.522 | 0.567 | 0.341 |
| Test | 49 | 0.610 | 0.627 | 0.669 | 0.403 |

Test mAP50 per class: Phytoplankton 0.693, Zooplankton 0.645. Two test images are skipped by the
evaluator because their label files mix polygon and box rows. Full numbers: `results/run2_yolov8s/*_metrics.json`.

## ONNX Runtime inference

`weights/yolov8s_plankton_best.onnx` (opset 12, input 1×3×1024×1024) runs with **ONNX Runtime only**:
`scripts/infer_onnx.py` does the letterbox pre-processing, decoding and per-class NMS itself in NumPy/OpenCV,
so the target needs no PyTorch or Ultralytics.

- On all 51 test images it gives the same per-class detections as the PyTorch model
  (`scripts/compare_onnx_pytorch.py`, output in `results/onnx_vs_pytorch.txt`).
- Mean latency on a laptop-class CPU: about 0.63 s per 1024×1024 image (`results/onnx_runtime_test_log.txt`).

```
pip install -r requirements.txt
python scripts/infer_onnx.py weights/yolov8s_plankton_best.onnx data/v3/test/images --out results/out
python scripts/evaluate.py weights/yolov8s_plankton_best.pt data/v3/data.yaml test 1024
python scripts/evaluate.py weights/yolov8n_plankton_run1.pt data/v2/data.yaml val 640
python scripts/compare_onnx_pytorch.py
python scripts/train.py --device 0          # after downloading the v3 train split into data/v3/train/
python scripts/export_onnx.py
```

## Layout

```
weights/   yolov8s_plankton_best.pt (run 2, 22 MB), yolov8s_plankton_best.onnx (43 MB), yolov8n_plankton_run1.pt (run 1, 6 MB)
scripts/   train.py, evaluate.py, export_onnx.py, infer_onnx.py, compare_onnx_pytorch.py
data/      v2/ (complete dataset of run 1), v3/ (validation and test splits of run 2, data.yaml)
results/   run1_yolov8n/ (curves, confusion matrix, PR/F1 curves), run2_yolov8s/ (curves, metrics),
           samples/ (annotated test images), ONNX Runtime and comparison logs
pynq/      PYNQ-Z2 bring-up: ONNX Runtime install and on-board inference notebooks, board test image
```

## Next steps

- Clean the mixed polygon/box labels in two test images.
- PYNQ-Z2 deployment: ONNX Runtime 1.10.0 is installed and working on the Zynq ARM cores, and a first on-board
  inference notebook is in [`pynq/`](pynq). Next: measure on-board latency, then move the backbone convolutions to
  the programmable logic (for example a quantized model through hls4ml or an HLS conv engine).
- Web interface (Flask) for uploading microscope images and returning counts.

## Team

Department of ECE, Bannari Amman Institute of Technology — Praaveen Hari G S and team (team of three).
