"""Train YOLOv8n on the target dataset and export a rank-3 ONNX.

The heatmap `target.onnx` outputs (1,1,64,64) — rank 4 — which third-party
aimers reject with "unexpected output rank". YOLO export gives (1,84,8400),
rank 3, the format those tools expect.
"""

import os
import shutil

from ultralytics import YOLO

OUT_ONNX = "3daimtrainer.onnx"


def main():
    try:
        model = YOLO("yolov8n.pt")
        print("pretrained yolov8n loaded")
    except Exception as e:
        print(f"pretrained unavailable ({type(e).__name__}), training from scratch")
        model = YOLO("yolov8n.yaml")

    results = model.train(
        data="yolo_dataset/data.yaml",
        epochs=6,
        imgsz=640,
        batch=16,
        device="cpu",
        workers=8,
        project="runs",
        name="target",
        exist_ok=True,
        plots=False,
        val=True,
        patience=6,
        cache="disk",
    )

    best_pt = os.path.join(results.save_dir, "weights", "best.pt")
    print("best weights:", best_pt)

    best = YOLO(best_pt)
    path = best.export(format="onnx", imgsz=640, opset=17, dynamic=False, simplify=True)
    if os.path.abspath(path) != os.path.abspath(OUT_ONNX):
        shutil.copy(path, OUT_ONNX)
    print("exported", OUT_ONNX, f"({os.path.getsize(OUT_ONNX) / 1024:.0f} KB)")

    import onnxruntime as ort

    sess = ort.InferenceSession(OUT_ONNX, providers=["CPUExecutionProvider"])
    for o in sess.get_outputs():
        print("output:", o.name, o.shape, "rank", len(o.shape))
    for i in sess.get_inputs():
        print("input :", i.name, i.shape)


if __name__ == "__main__":
    main()
