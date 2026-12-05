"""Run the exported ONNX on every real screenshot and draw the result.

Prints localization error in original-image pixels and writes onnx_check.png
(a contact sheet of all shots with the detected target circled).
"""

import argparse
import glob
import os

import cv2
import numpy as np
import onnxruntime as ort

import data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="target.onnx")
    ap.add_argument("--out", default="onnx_check.png")
    args = ap.parse_args()

    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name

    files = sorted(glob.glob(os.path.join("images", "*.png")))
    cells, errs = [], []
    for f in files:
        bgr = cv2.imread(f)
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        gt = data.find_orange_center(bgr)

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        inp = cv2.resize(rgb, (data.INPUT, data.INPUT), interpolation=cv2.INTER_LINEAR)
        x = inp.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        hm = sess.run(None, {iname: x})[0][0, 0]

        idx = int(np.argmax(hm))
        gy, gx = divmod(idx, hm.shape[1])
        conf = float(hm.flat[idx])
        px = (gx * 2 + 1) * w / data.INPUT
        py = (gy * 2 + 1) * h / data.INPUT

        err = None
        if gt is not None:
            err = float(np.hypot(px - gt[0], py - gt[1]))
            errs.append(err)

        vis = bgr.copy()
        if gt is not None:
            cv2.circle(vis, (int(gt[0]), int(gt[1])), 9, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.circle(vis, (int(px), int(py)), 6, (0, 0, 255), 1, cv2.LINE_AA)
        tag = f"{conf:.2f}" + (f" {err:.1f}px" if err is not None else "")
        cv2.putText(vis, tag, (3, h - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1, cv2.LINE_AA)

        scale = max(1, 240 // max(w, h))
        if scale > 1:
            vis = cv2.resize(vis, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
        cells.append(vis)

    if not cells:
        raise SystemExit("no images found")

    if errs:
        print(f"shots: {len(cells)}   mean error: {np.mean(errs):.1f} px   max: {np.max(errs):.1f} px")

    cols = 6
    rows = (len(cells) + cols - 1) // cols
    cw = max(c.shape[1] for c in cells)
    ch = max(c.shape[0] for c in cells)
    sheet = np.full((rows * ch, cols * cw, 3), 30, np.uint8)
    for i, c in enumerate(cells):
        r, cc = divmod(i, cols)
        sheet[r * ch:r * ch + c.shape[0], cc * cw:cc * cw + c.shape[1]] = c
    cv2.imwrite(args.out, sheet)
    print(f"wrote {args.out}  (green = ground truth, red = onnx prediction)")


if __name__ == "__main__":
    main()
