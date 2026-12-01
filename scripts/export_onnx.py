"""Export the trained weights to ONNX (opset 12, static 1x3x1024x1024 input) for ONNX Runtime."""
import sys
from ultralytics import YOLO
w = sys.argv[1] if len(sys.argv) > 1 else 'weights/yolov8s_plankton_best.pt'
print(YOLO(w).export(format='onnx', imgsz=1024, opset=12, simplify=True, dynamic=False))
