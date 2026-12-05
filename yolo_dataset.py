"""Build a YOLO-format dataset (images/ + labels/ + data.yaml).

Real images get auto-labeled from the orange blob's exact bounding box;
synthetic scenes are drawn with known geometry so labels are exact.
"""

import glob
import os
import shutil

import cv2
import numpy as np

import data

OUT = "yolo_dataset"
SYNTH_TRAIN = 500
SYNTH_VAL = 100
SYNTH_SIZE = 640
N_VAL_REAL = 5


def orange_box(bgr):
    """Exact bbox of the dominant orange blob, or None."""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (5, 80, 80), (25, 255, 255))
    n, _lab, stats, _cent = cv2.connectedComponentsWithStats(m)
    best, best_a = None, 0
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a < 15:
            continue
        L = int(stats[i, cv2.CC_STAT_LEFT])
        T = int(stats[i, cv2.CC_STAT_TOP])
        Wd = int(stats[i, cv2.CC_STAT_WIDTH])
        Ht = int(stats[i, cv2.CC_STAT_HEIGHT])
        border = L <= 1 or T <= 1 or L + Wd >= w - 1 or T + Ht >= h - 1
        if border and best is not None:
            continue
        if a > best_a:
            best_a, best = a, (L, T, Wd, Ht)
    return best


def write_label(path, box, w, h):
    """YOLO line: class cx cy bw bh, all normalised 0-1."""
    L, T, Wd, Ht = box
    cx = (L + Wd / 2) / w
    cy = (T + Ht / 2) / h
    bw = Wd / w
    bh = Ht / h
    with open(path, "w") as f:
        f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")


def synth_sample(size=SYNTH_SIZE):
    """Returns (rgb_uint8, box) for one synthetic scene."""
    img = data.rand_bg(size)
    base = np.clip(data.ORANGE + np.random.uniform(-15, 15, 3), 0, 255)
    cx = float(np.random.uniform(size * 0.15, size * 0.85))
    cy = float(np.random.uniform(size * 0.15, size * 0.85))
    r = float(np.random.uniform(size * 0.045, size * 0.10))
    col = tuple(int(v) for v in base)
    cv2.circle(img, (int(cx), int(cy)), int(r), col, -1, cv2.LINE_AA)
    cv2.circle(img, (int(cx), int(cy)), int(r),
               tuple(int(v * 0.65) for v in col), 2, cv2.LINE_AA)
    if np.random.rand() < 0.4:
        L = int(size * 0.05)
        x, y = int(np.random.randint(0, size)), int(np.random.randint(0, size))
        cv2.line(img, (x - L, y), (x + L, y), (0, 230, 0), 2, cv2.LINE_AA)
        cv2.line(img, (x, y - L), (x, y + L), (0, 230, 0), 2, cv2.LINE_AA)
    box = (int(cx - r), int(cy - r), int(2 * r), int(2 * r))
    return img, box


def main():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    for split in ("train", "val"):
        os.makedirs(f"{OUT}/images/{split}", exist_ok=True)
        os.makedirs(f"{OUT}/labels/{split}", exist_ok=True)

    files = sorted(glob.glob(os.path.join("images", "*.png")))
    n_val = min(N_VAL_REAL, max(1, len(files) // 4))
    for i, f in enumerate(files):
        split = "val" if i >= len(files) - n_val else "train"
        bgr = cv2.imread(f)
        if bgr is None:
            continue
        box = orange_box(bgr)
        if box is None:
            print("  skip (no target):", f)
            continue
        h, w = bgr.shape[:2]
        name = os.path.basename(f)
        dst = f"{OUT}/images/{split}/{name}"
        shutil.copy(f, dst)
        write_label(f"{OUT}/labels/{split}/{name[:-4]}.txt", box, w, h)

    for split, n in (("train", SYNTH_TRAIN), ("val", SYNTH_VAL)):
        for i in range(n):
            img, box = synth_sample()
            name = f"synth_{split}_{i:04d}.png"
            cv2.imwrite(f"{OUT}/images/{split}/{name}", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            write_label(f"{OUT}/labels/{split}/{name[:-4]}.txt", box, SYNTH_SIZE, SYNTH_SIZE)

    with open(f"{OUT}/data.yaml", "w") as f:
        f.write(f"path: {os.path.abspath(OUT)}\n"
                f"train: images/train\nval: images/val\n"
                f"names:\n  0: target\n")

    ntr = len(os.listdir(f"{OUT}/images/train"))
    nva = len(os.listdir(f"{OUT}/images/val"))
    print(f"dataset ready: {ntr} train / {nva} val  ->  {OUT}/data.yaml")


if __name__ == "__main__":
    main()
