"""Plankton detection with ONNX Runtime only (no PyTorch / Ultralytics needed).

python scripts/infer_onnx.py weights/yolov8s_plankton_best.onnx image_or_folder [--out results] [--conf 0.25]
Prints per-image counts of Phytoplankton and Zooplankton and writes annotated images.
"""
import argparse, os, glob, time
import numpy as np, cv2, onnxruntime as ort

NAMES = ['0', 'Phytoplankton', 'Zooplankton']          # class 0 is an empty Roboflow placeholder class
COLORS = {1: (60, 180, 75), 2: (230, 50, 50)}


def letterbox(img, size):
    h, w = img.shape[:2]; r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.full((size, size, 3), 114, np.uint8)
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, left, top


def detect(sess, img, conf=0.25, iou=0.5):
    size = sess.get_inputs()[0].shape[2]
    lb, r, dx, dy = letterbox(img, size)
    x = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    pred = sess.run(None, {sess.get_inputs()[0].name: x})[0][0].T          # (N, 4 + classes)
    scores = pred[:, 4:]; cls = scores.argmax(1); sc = scores.max(1)
    keep = sc > conf; b, sc, cls = pred[keep, :4], sc[keep], cls[keep]
    xyxy = np.column_stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2])
    xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - dx) / r; xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - dy) / r
    out = []
    for c in np.unique(cls):                       # per-class NMS (same settings as Ultralytics predict)
        m = np.where(cls == c)[0]
        idx = cv2.dnn.NMSBoxes([[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in xyxy[m]], sc[m].tolist(), conf, iou)
        out += [(int(c), float(sc[m[i]]), *xyxy[m[i]].tolist()) for i in np.array(idx).reshape(-1)]
    return sorted(out, key=lambda d: -d[1])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('src')
    ap.add_argument('--out', default='results'); ap.add_argument('--conf', type=float, default=0.25)
    a = ap.parse_args()
    sess = ort.InferenceSession(a.model, providers=['CPUExecutionProvider'])
    files = sorted(glob.glob(os.path.join(a.src, '*.jpg')) + glob.glob(os.path.join(a.src, '*.png'))) if os.path.isdir(a.src) else [a.src]
    os.makedirs(a.out, exist_ok=True); times = []
    for f in files:
        img = cv2.imread(f); t = time.perf_counter(); dets = detect(sess, img, a.conf); times.append(time.perf_counter() - t)
        counts = {n: sum(1 for d in dets if d[0] == i) for i, n in enumerate(NAMES) if i}
        for c, s, x1, y1, x2, y2 in dets:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), COLORS.get(c, (255, 255, 0)), 2)
            cv2.putText(img, '%s %.2f' % (NAMES[c], s), (int(x1), max(12, int(y1) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS.get(c, (255, 255, 0)), 1)
        cv2.imwrite(os.path.join(a.out, os.path.basename(f)), img)
        print('%-60s %s' % (os.path.basename(f)[:60], '  '.join('%s=%d' % kv for kv in counts.items())))
    print('images: %d  mean latency: %.1f ms (ONNX Runtime, CPU)' % (len(files), 1000 * np.mean(times)))


if __name__ == '__main__':
    main()
