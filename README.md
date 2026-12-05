# LETAIM

![python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![onnx](https://img.shields.io/badge/ONNX-ready-231F1F?logo=onnx&logoColor=white)
![accuracy](https://img.shields.io/badge/accuracy-0.15px%20held--out-brightgreen)
![license](https://img.shields.io/badge/license-AGPL--3.0-blue)

LETAIM is a target-detection model developed for
[3daimtrainer.com](https://www.3daimtrainer.com/). The trained model ships
as a [release download](https://github.com/MOG-Developing/LETAIM/releases);
this repository contains the training pipeline and the data.

**Training data:** 24 images (19 used for training, 5 held out for
validation). **Training time:** about 12 minutes on a desktop CPU, no GPU
required.

<a href="assets/onnx_check.png"><img src="assets/onnx_check.png" alt="contact sheet: green = ground truth, red = prediction" width="380"></a>

## Contents

- [Setup](#setup)
- [Quickstart](#quickstart)
- [Compatibility](#compatibility)
- [Training data](#training-data)
- [The model](#the-model)
- [Accuracy](#accuracy)
- [Training](#training)
- [Disclaimer](#disclaimer)
- [License](#license)

## Setup

You need **Python 3.11+** and `pip`. No GPU code, no Windows-only code, so
it runs on any OS.

```bash
python -m pip install -r requirements.txt
```

Using a virtual environment is recommended so the dependencies stay separate
from your system Python:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
python -m pip install -r requirements.txt
```

Download the trained model (about 12 MB) into the project folder:

```bash
curl -LO https://github.com/MOG-Developing/LETAIM/releases/latest/download/3daimtrainer.onnx
```

(or grab it from the [Releases page](https://github.com/MOG-Developing/LETAIM/releases) by hand).

Verify the installation:

```bash
python inference.py             # should print 23/24 detected
```

> [!NOTE]
> Always use `python -m pip`, not bare `pip`. Bare pip may be bound to a
> different interpreter than `python`, which installs packages into the
> wrong environment.

`inference.py` only needs `numpy`, `opencv-python` and `onnxruntime`. The
rest of `requirements.txt` is for training (`torch`, `onnx`,
`ultralytics`).

## Quickstart

```bash
python inference.py                                    # detect in all images
python inference.py --image images/shot_01.png --save out.png
```

## Compatibility

The exported model has been tested with a custom aimbot and with
[sunone_aimbot_2](https://github.com/SunOner/sunone_aimbot_2), the C++
sunone aimbot. Any tool that reads a standard single-class YOLOv8 output
of shape `(1, 5, 8400)` will load it the same way.

<img src="assets/demo.gif" alt="demo: aimbot tracking the orange-dot targets in 3daimtrainer" width="400">

## Training data

The folder `images/` contains 24 screenshots of an orange-dot target
(101x94 pixels each), in chronological order. Ground truth labels are
derived automatically from the orange blob's bounding box
(`data.find_orange_center` and `yolo_dataset.orange_box`), so no manual
labeling is needed.

| Split | Images | Used for |
|---|---|---|
| `shot_01` .. `shot_19` | 19 | Training |
| `shot_20` .. `shot_24` | 5 | **Held out**, validation only |

All 24 images are included in the repository so the model can be retrained
and re-verified from scratch. The dataset built from them:

| Dataset | Train | Validation |
|---|---|---|
| YOLO (`yolo_dataset.py`) | **519** = 19 real + 500 synthetic | **105** = 5 held-out + 100 synthetic |

The 5 held-out images never touch training, so they produce the honest
accuracy number below. Synthetic scenes (random backgrounds, known target
geometry) pad the real set so the model cannot simply memorize 19 pictures.

## The model

| File | Output shape | Notes |
|---|---|---|
| [`3daimtrainer.onnx`](https://github.com/MOG-Developing/LETAIM/releases/latest/download/3daimtrainer.onnx) | `(1,5,8400)` boxes, **rank 3** | YOLOv8n |

The 5 channels of the YOLO output are 4 box coordinates plus 1 class
(nc=1), which is correct YOLO output for a single-class model. Tools that
expect the stock 84-channel output will reject `3daimtrainer.onnx`.

## Accuracy

Measured on all 24 images:

| Model | Mean error | Notes |
|---|---|---|
| YOLOv8n | **0.12px** mean, 0.33px max | 23/24 detected; 1 refused (conf 0.088) instead of guessing |
| YOLOv8n, held-out 5 only | **0.15px** mean, 0.22px max | Never trained on these |

<details>
<summary>Validation metrics</summary>

**P 0.999 / R 1.00 / mAP50 1.000 / mAP50-95 0.977** on the 105-image
validation split (5 held-out real + 100 synthetic).

</details>

Green is the ground truth, red is the model's prediction (contact sheet at
the top of this file).

## Training

```bash
python yolo_dataset.py    # rebuild yolo_dataset/ from images/  (519 train / 105 val)
python train_yolo.py      # 6 epochs on CPU, ~12 min, -> 3daimtrainer.onnx
```

`train_yolo.py` uses multiple dataloader workers and disk caching, so it
does not leave the CPU idle. Adjust `epochs` and `batch` at the top of the
file if needed.

## Disclaimer

This software was developed for
[3daimtrainer.com](https://www.3daimtrainer.com/) and is provided for
educational purposes. It is intended for aim trainers, single-player games,
and your own software.

> [!WARNING]
> The exported model is meant to be loaded by aim-assist tools that combine
> screen capture with synthetic mouse input. That is exactly what
> kernel-level anti-cheat software flags, and using it in online multiplayer
> games will very likely result in a permanent ban.

- The author accepts no responsibility for account bans, data loss, or any
  other consequence arising from the use of this software.
- The model detects only the orange-dot target it was trained on. It will
  not detect people or objects in other games.
- This project is not affiliated with, endorsed by, or sponsored by any
  game publisher.

## License

This project is released under the
[GNU Affero General Public License v3.0](LICENSE). The model was trained
with Ultralytics YOLOv8, which carries the same license, and the exported
ONNX file is tagged AGPL-3.0 in its metadata.
