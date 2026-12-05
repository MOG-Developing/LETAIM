import argparse
import os

import numpy as np
import torch
import torch.nn as nn

import data
from model import TargetHeatmap, gaussian_heatmap


def real_batch(bs):
    idx = np.random.randint(len(data.REAL), size=bs)
    imgs, hms = [], []
    for i in idx:
        img, cx, cy = data.REAL[i]
        img, cx, cy = data.augment(img, cx, cy)
        imgs.append(img)
        hms.append(gaussian_heatmap(cx / 2.0, cy / 2.0, data.GRID, 2.5))
    x = np.stack(imgs).astype(np.float32).transpose(0, 3, 1, 2) / 255.0
    y = np.stack(hms).astype(np.float32)[:, None]
    return torch.from_numpy(x), torch.from_numpy(y)


def sample_batch(bs):
    imgs, hms = [], []
    for _ in range(bs):
        if data.REAL and np.random.rand() < 0.5:
            i = np.random.randint(len(data.REAL))
            img, cx, cy = data.augment(*data.REAL[i])
        else:
            img, cx, cy = data.make_synthetic()
        imgs.append(img)
        hms.append(gaussian_heatmap(cx / 2.0, cy / 2.0, data.GRID, 2.5))
    x = np.stack(imgs).astype(np.float32).transpose(0, 3, 1, 2) / 255.0
    y = np.stack(hms).astype(np.float32)[:, None]
    return torch.from_numpy(x), torch.from_numpy(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="target.onnx")
    args = ap.parse_args()

    data.load_real("images/*.png")
    print(f"real samples: {len(data.REAL)}   orange base: {data.ORANGE.round(0)}")

    torch.manual_seed(0)
    np.random.seed(0)
    model = TargetHeatmap()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    lossf = nn.BCELoss()

    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for _ in range(args.steps):
            x, y = sample_batch(args.batch)
            loss = lossf(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"epoch {ep + 1:3d}/{args.epochs}  loss {tot / args.steps:.4f}")

    model.eval()
    with torch.no_grad():
        errs = []
        for img, cx, cy in data.REAL:
            x = torch.from_numpy(img.astype(np.float32).transpose(2, 0, 1)[None] / 255.0)
            hm = model(x)[0, 0].numpy()
            gy, gx = np.unravel_index(int(np.argmax(hm)), hm.shape)
            errs.append(np.hypot(gx * 2 + 1 - cx, gy * 2 + 1 - cy))
        print(f"real-shot mean localization error: {np.mean(errs):.1f} px (of {data.INPUT})")

    torch.onnx.export(
        model,
        torch.zeros(1, 3, data.INPUT, data.INPUT),
        args.out,
        input_names=["image"],
        output_names=["heatmap"],
        dynamic_axes={"image": {0: "n"}, "heatmap": {0: "n"}},
        opset_version=17,
        dynamo=False,
    )
    print(f"exported {args.out}  ({os.path.getsize(args.out) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
