"""Train YOLOv8s on the DeepSea Detectives plankton dataset (settings of run 2).

Put the full Roboflow export (YOLOv8 format) in data/ first, then:
    python scripts/train.py            # add --device 0 to use a GPU
"""
import argparse
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='yolov8s.pt'); ap.add_argument('--epochs', type=int, default=120)
ap.add_argument('--imgsz', type=int, default=1024); ap.add_argument('--batch', type=int, default=2)
ap.add_argument('--device', default='cpu'); ap.add_argument('--data', default='data/v3/data.yaml')
a = ap.parse_args()
YOLO(a.model).train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device, project='runs', name='train')
