"""Minimal YOLOv8 ONNX inference — no ultralytics, no training code.

Runs 3daimtrainer.onnx (or any single-class YOLOv8 export) on an image and
prints where the target is.

Usage:
    python inference.py                            # every images/*.png
    python inference.py --image images/shot_01.png  # one image
    python inference.py --image shot.png --save out.png   # draw the result

Contract this script implements:
    input   images   [1,3,640,640] float32, RGB, 0..1, NCHW
    output  output0  [1,5,8400]    (5 = cx cy w h + class score, nc=1)
"""

import argparse
import glob
import os

import cv2
import numpy as np
import onnxruntime as ort

INPUT = 640
CONF_MIN = 0.25


def load_session(path):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    size = inp.shape[-1] if isinstance(inp.shape[-1], int) else INPUT
    return sess, inp.name, size


def preprocess(bgr, size):
    """BGR -> RGB, resize, normalize, HWC -> NCHW."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    big = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    x = big.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    return x


def detect(sess, iname, bgr, size, conf_min=CONF_MIN):
    """Returns (cx, cy, conf, w, h) in original-image pixels, or None."""
    out = sess.run(None, {iname: preprocess(bgr, size)})[0][0]
    scores = out[4]
    i = int(scores.argmax())
    conf = float(scores[i])
    if conf < conf_min:
        return None
    h, w = bgr.shape[:2]
    sx, sy = w / size, h / size
    cx, cy = float(out[0, i]) * sx, float(out[1, i]) * sy
    bw, bh = float(out[2, i]) * sx, float(out[3, i]) * sy
    return cx, cy, conf, bw, bh


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="3daimtrainer.onnx")
    ap.add_argument("--image", default=None, help="image path (default: all images)")
    ap.add_argument("--conf", type=float, default=CONF_MIN)
    ap.add_argument("--save", default=None, help="write an annotated copy here")
    args = ap.parse_args()

    if args.image:
        files = [args.image]
    else:
        files = sorted(glob.glob(os.path.join("images", "*.png")))
        if not files:
            raise SystemExit("no images found — pass --image <path>")

    sess, iname, size = load_session(args.model)
    print(f"{args.model}  input={iname} {size}x{size}\n")

    hits = 0
    for f in files:
        bgr = cv2.imread(f)
        if bgr is None:
            print(f"  skip (unreadable): {f}")
            continue
        det = detect(sess, iname, bgr, size, args.conf)
        if det is None:
            print(f"  no target (conf < {args.conf})   {os.path.basename(f)}")
            continue
        cx, cy, conf, bw, bh = det
        hits += 1
        print(f"  ({cx:7.1f},{cy:7.1f})  conf {conf:.3f}   {os.path.basename(f)}")
        if args.save:
            cv2.rectangle(bgr, (int(cx - bw / 2), int(cy - bh / 2)),
                          (int(cx + bw / 2), int(cy + bh / 2)),
                          (0, 220, 0), 2, cv2.LINE_AA)
            cv2.circle(bgr, (int(cx), int(cy)), 6, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.putText(bgr, f"{conf:.2f}", (int(cx) + 8, int(cy) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imwrite(args.save, bgr)
            print(f"  wrote {args.save}")

    print(f"\n{hits}/{len(files)} detected")


if __name__ == "__main__":
    main()
