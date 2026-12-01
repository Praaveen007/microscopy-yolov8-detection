"""Check that scripts/infer_onnx.py (ONNX Runtime only) gives the same detections as Ultralytics/PyTorch."""
import glob, os, sys
import cv2, onnxruntime as ort
from ultralytics import YOLO
sys.path.insert(0, os.path.dirname(__file__)); import infer_onnx as I
T = sys.argv[1] if len(sys.argv) > 1 else 'data/v3/test/images'
pt = YOLO('weights/yolov8s_plankton_best.pt')
sess = ort.InferenceSession('weights/yolov8s_plankton_best.onnx', providers=['CPUExecutionProvider'])
same = n = 0
for f in sorted(glob.glob(T + '/*.jpg')):
    a = sorted(d[0] for d in I.detect(sess, cv2.imread(f)))
    b = sorted(int(c) for c in pt.predict(f, imgsz=1024, conf=0.25, iou=0.5, verbose=False, device='cpu')[0].boxes.cls.tolist())
    n += 1; same += a == b
print(f'{same} / {n} images: identical per-class detections (ONNX Runtime vs PyTorch)')
