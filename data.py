import glob

import cv2
import numpy as np

INPUT = 128
GRID = 64

REAL = []
ORANGE = np.array([255.0, 140.0, 30.0], np.float32)


def find_orange_center(bgr):
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (5, 80, 80), (25, 255, 255))
    n, _lab, stats, cent = cv2.connectedComponentsWithStats(m)
    cands = []
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a < 15:
            continue
        L = int(stats[i, cv2.CC_STAT_LEFT])
        T = int(stats[i, cv2.CC_STAT_TOP])
        Wd = int(stats[i, cv2.CC_STAT_WIDTH])
        Ht = int(stats[i, cv2.CC_STAT_HEIGHT])
        border = L <= 1 or T <= 1 or L + Wd >= w - 1 or T + Ht >= h - 1
        cands.append((a, border, float(cent[i][0]), float(cent[i][1])))
    if not cands:
        return None
    nonb = [c for c in cands if not c[1]]
    pool = nonb if nonb else cands
    best = max(pool, key=lambda c: c[0])
    return best[2], best[3]


def load_real(pattern="*.png"):
    global ORANGE
    REAL.clear()
    cols = []
    for f in sorted(glob.glob(pattern)):
        bgr = cv2.imread(f)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (INPUT, INPUT), interpolation=cv2.INTER_CUBIC)
        bgr2 = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cen = find_orange_center(bgr2)
        if cen is None:
            continue
        REAL.append((np.ascontiguousarray(rgb), cen[0], cen[1]))
        hsv = cv2.cvtColor(bgr2, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, (5, 80, 80), (25, 255, 255))
        px = rgb[m > 0]
        if len(px):
            cols.append(px.mean(0))
    if cols:
        ORANGE = np.mean(cols, 0).astype(np.float32)
    return REAL


def augment(img, cx, cy):
    img = img.copy()
    cx, cy = float(cx), float(cy)
    if np.random.rand() < 0.5:
        img = img[:, ::-1]
        cx = img.shape[1] - 1 - cx
    if np.random.rand() < 0.5:
        img = img[::-1]
        cy = img.shape[0] - 1 - cy
    a = 0.8 + 0.4 * np.random.rand()
    b = (np.random.rand(3) * 2 - 1) * 30
    img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img), cx, cy


def _cross(img, c, col=(0, 230, 0), L=8, t=1):
    x, y = int(c[0]), int(c[1])
    cv2.line(img, (x - L, y), (x + L, y), col, t, cv2.LINE_AA)
    cv2.line(img, (x, y - L), (x, y + L), col, t, cv2.LINE_AA)


def rand_bg(size=INPUT):
    t = np.random.randint(0, 6)
    if t == 0:
        img = np.random.randint(0, 255, (size, size, 3), np.uint8)
        return cv2.GaussianBlur(img, (0, 0), 2.5)
    if t == 1:
        c1 = np.random.randint(0, 255, 3).astype(np.float32)
        c2 = np.random.randint(0, 255, 3).astype(np.float32)
        g = np.linspace(0, 1, size).astype(np.float32)
        col = c1[None, :] * (1 - g[:, None]) + c2[None, :] * g[:, None]
        if np.random.rand() < 0.5:
            img = np.repeat(col[:, None, :], size, axis=1)
        else:
            img = np.repeat(col[None, :, :], size, axis=0)
        return img.astype(np.uint8)
    if t == 2:
        small = np.random.randint(0, 255, (max(2, size // 8), max(2, size // 8), 3), np.uint8)
        return cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC)
    if t == 3:
        img = np.full((size, size, 3), int(np.random.randint(170, 255)), np.uint8)
        for _ in range(int(np.random.randint(3, 8))):
            x1, y1 = np.random.randint(0, size, 2)
            x2, y2 = np.random.randint(0, size, 2)
            col = tuple(int(v) for v in np.random.randint(0, 255, 3))
            cv2.rectangle(img, (min(x1, x2), min(y1, y2)), (max(x1, x2), max(y1, y2)), col, -1)
        return img
    if t == 4:
        img = np.zeros((size, size, 3), np.uint8)
        for _ in range(int(np.random.randint(4, 9))):
            c = (int(np.random.randint(0, size)), int(np.random.randint(0, size)))
            r = int(np.random.uniform(size * 0.15, size * 0.45))
            col = tuple(int(v) for v in np.random.randint(0, 255, 3))
            cv2.circle(img, c, r, col, -1, cv2.LINE_AA)
        return cv2.GaussianBlur(img, (0, 0), 4)
    img = np.full((size, size, 3), int(np.random.randint(0, 60)), np.uint8)
    cc = (size // 2 + int(np.random.randint(-8, 9)), size // 2 + int(np.random.randint(-8, 9)))
    R = int(size * 0.42)
    cv2.circle(img, cc, R, (40, 80, 220), 1, cv2.LINE_AA)
    for k in range(1, 5):
        cv2.ellipse(img, cc, (R, int(R * k / 5)), 0, 0, 360, (40, 80, 140), 1, cv2.LINE_AA)
    for k in range(6):
        ang = k * 30
        rx = max(1, int(R * abs(np.cos(np.radians(ang)))))
        cv2.ellipse(img, cc, (rx, R), 0, 0, 360, (40, 80, 140), 1, cv2.LINE_AA)
    return img


def make_synthetic(size=INPUT):
    img = rand_bg(size)
    base = np.clip(ORANGE + np.random.uniform(-15, 15, 3), 0, 255)
    cx = float(np.random.uniform(size * 0.15, size * 0.85))
    cy = float(np.random.uniform(size * 0.15, size * 0.85))
    r = float(np.random.uniform(4, 14))
    col = tuple(int(v) for v in base)
    cv2.circle(img, (int(cx), int(cy)), int(r), col, -1, cv2.LINE_AA)
    cv2.circle(img, (int(cx), int(cy)), int(r), tuple(int(v * 0.65) for v in col), 1, cv2.LINE_AA)
    if np.random.rand() < 0.4:
        _cross(img, (np.random.randint(0, size), np.random.randint(0, size)))
    if np.random.rand() < 0.3:
        c = (int(np.random.randint(0, size)), int(np.random.randint(0, size)))
        rr = int(np.random.uniform(3, 8))
        bad = tuple(int(v) for v in np.random.randint(0, 255, 3))
        if abs(int(bad[0]) - int(bad[2])) < 60:
            bad = (int(bad[0]), 30, 220)
        cv2.circle(img, c, rr, bad, -1, cv2.LINE_AA)
    return np.ascontiguousarray(img), cx, cy
