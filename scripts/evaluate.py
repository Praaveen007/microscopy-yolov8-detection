"""Evaluate weights on a split: python scripts/evaluate.py weights/yolov8s_plankton_best.pt data/v3/data.yaml test 1024"""
import sys, json
from ultralytics import YOLO
w, data, split = sys.argv[1], sys.argv[2], sys.argv[3]
m = YOLO(w)
r = m.val(data=data, split=split, imgsz=int(sys.argv[4]), batch=4, device='cpu', plots=False, verbose=False)
out = dict(weights=w, split=split, precision=float(r.box.mp), recall=float(r.box.mr), mAP50=float(r.box.map50), mAP50_95=float(r.box.map),
           per_class={m.names[c]: dict(mAP50=float(r.box.ap50[i]), mAP50_95=float(r.box.ap[i])) for i, c in enumerate(r.box.ap_class_index)})
print(json.dumps(out, indent=1))
