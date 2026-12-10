# Pruning Detection Heads on YOLO11 (v2)

YOLO11 predicts objects at three scales: three detection heads on the P3, P4
and P5 feature maps (80×80, 40×40 and 20×20 grids for a 640×640 input). This
project keeps **only one head** and removes the neck layers that fed the other
two. It then measures how accuracy, size, speed and counting quality change
for motorcycle detection.

| Variant      | Kept head      | Grid @ 640 | Meant for      | Model YAML                         |
|--------------|----------------|------------|----------------|------------------------------------|
| **Baseline** | P3 + P4 + P5   | 80, 40, 20 | all sizes      | stock `yolo11.yaml`                |
| **DHS**      | P3 / stride 8  | 80×80      | small objects  | `configs/models/yolo11-dhs.yaml`   |
| **DHM**      | P4 / stride 16 | 40×40      | medium objects | `configs/models/yolo11-dhm.yaml`   |
| **DHL**      | P5 / stride 32 | 20×20      | large objects  | `configs/models/yolo11-dhl.yaml`   |

DHS also drops the P5 backbone stage, because no layer uses it anymore.

Dataset: [DetectionMotorcycle v2 on Roboflow](https://universe.roboflow.com/kickhands/detectionmotorcycle-0hskx/dataset/2)
(1 class `Motorcycle`; 674 train / 145 valid / 144 test images, CC BY 4.0).

> v2 is a cleaned-up version of the original thesis notebooks. The method and
> settings are unchanged. See [What changed from v1](#what-changed-from-v1).

---

## Project layout

```
configs/
  experiment.yaml        every path and setting, in one file
  hyp/tuned.yaml         tuned training hyperparameters
  models/                DHS / DHM / DHL model definitions
headprune/
  download.py            get the dataset from Roboflow
  tune.py                hyperparameter search
  train.py               train baseline / DHS / DHM / DHL or any Ultralytics model
  evaluate.py            test-set mAP + object-count RMSE  -> runs/eval/summary.csv
  count_video.py         ByteTrack line-crossing counter   -> runs/video/summary.csv
  object_sizes.py        small / medium / large object distribution
  models.py, counting.py, config.py   shared helpers
```

All outputs go to `runs/`.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
# 1. PyTorch with CUDA for your GPU, see https://pytorch.org (thesis: torch 2.7.1 + cu118)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
# 2. The rest
pip install -r requirements.txt
```

Recommended: create **a separate environment for each variant** (baseline, DHS,
DHM, DHL). Each variant is applied by editing the library's `yolo11.yaml` (step
2), so separate environments keep one variant from overwriting another.

## Usage

Run every command from the repository root. Each one accepts `--help`, and
`--config <file>` if you want to use a copy of `experiment.yaml`.

### 1. Get the dataset

```powershell
$env:ROBOFLOW_API_KEY = "your-roboflow-key"
python -m headprune.download
```

The export goes to `datasets/DetectionMotorcycle-2/`. If you already have it
somewhere else, point `dataset.data_yaml` in `configs/experiment.yaml` to it.

### 2. Apply the modification

Find `yolo11.yaml` inside the installed Ultralytics library. Either search for
it with the **Everything** app, or use Command Prompt (change `C:` to the drive
where the library is installed):

```cmd
dir C:\yolo11.yaml /s /b
```

or ask Python, from the activated environment:

```powershell
python -c "import ultralytics, pathlib; print(pathlib.Path(ultralytics.__file__).parent / 'cfg/models/11/yolo11.yaml')"
```

Open that file, and replace its whole content with the config of the variant you
want to train:

| Variant  | Paste this file                    |
|----------|------------------------------------|
| Baseline | nothing, keep the stock file       |
| DHS      | `configs/models/yolo11-dhs.yaml`   |
| DHM      | `configs/models/yolo11-dhm.yaml`   |
| DHL      | `configs/models/yolo11-dhl.yaml`   |

### 3. Verify the modification (manual check)

When training starts, Ultralytics prints the model architecture. Look at the
last row, the **Detect** layer, for example (DHS, scale n):

```text
 12                [11]  1     88081  ultralytics.nn.modules.head.Detect           [1, 16, None, [64]]
```

The second column is the list of layers that feed the detection head:

| Variant  | Detect row | Detect input (`from`) | Head grid @ 640 |
|----------|-----------:|-----------------------|-----------------|
| Baseline | 23         | `[16, 19, 22]`        | 80, 40, 20      |
| DHS      | 12         | `[11]`                | 80×80           |
| DHM      | 17         | `[16]`                | 40×40           |
| DHL      | 14         | `[13]`                | 20×20           |

If a pruned variant still shows `[16, 19, 22]`, the stock YOLO11 config was
loaded instead of the modified one.

### 4. (Optional) Tune hyperparameters

```powershell
python -m headprune.tune
```

This runs the genetic tuner (yolo11n, 100 iterations × 10 epochs, Adam). Then
copy `runs/tune/tune/best_hyperparameters.yaml` over `configs/hyp/tuned.yaml`.
The file in the repo already holds the values used in the thesis.

### 5. Train

```powershell
python -m headprune.train --variant dhs --scale x            # DHS, x size
python -m headprune.train --variant dhs --scale n s m l x    # every size of DHS
python -m headprune.train --variant dhm --scale x --batch 4  # lower batch if out of GPU memory
python -m headprune.train --model yolov8x.yaml yolov9e.yaml yolov10x.yaml yolo12x.yaml yolo26x.yaml
```

YOLO11 variants are trained from `yolo11<scale>.yaml`, so the architecture is
whatever is pasted in the library's `yolo11.yaml` (step 2). `--variant` only
names the output folder, so make it match the config you pasted.

Weights are saved to `runs/train/<name>/weights/best.pt`, for example
`runs/train/yolo11x-dhs/`. All models train from scratch for 100 epochs at
640 px with `configs/hyp/tuned.yaml`.

### 6. Evaluate on the test split

```powershell
python -m headprune.evaluate
```

The command reads the weights listed under `evaluate.models` in the config.
They default to the training output paths above. Uncomment the YOLOv8–26
entries to include them. For each model it reports precision, recall, mAP50,
mAP50-95, inference time, and the **count RMSE**: per-image
error between the number of detections (conf ≥ 0.25) and the number of
labelled motorcycles.

### 7. Count motorcycles in video

Put the videos in `videos/` (or edit `video.sources`), then:

```powershell
python -m headprune.count_video
```

Frames are resized to 800×600 and every 2nd frame is tracked with ByteTrack.
A motorcycle is counted when its centre crosses the line at 80 % of the frame
height, moving downwards. The command writes annotated videos and a summary
CSV with frames, average FPS and count per model and video.

### 8. Object size distribution

```powershell
python -m headprune.object_sizes --split train
```

This uses COCO area bins on original-image pixels: small < 32², medium ≤ 96²,
large > 96².

## Thesis results (x scale, test split: 144 images, 751 motorcycles)

| Model     | Params (fused) | GFLOPs | P     | R     | mAP50 | mAP50-95 | Inference (ms) | Predicted count | Count RMSE |
|-----------|---------------:|-------:|------:|------:|------:|---------:|---------------:|----------------:|-----------:|
| Baseline  | 56.8 M         | 194.4  | 0.975 | 0.977 | 0.992 | 0.901    | 18.6           | 779             | 0.527      |
| **DHS**   | 20.9 M         | 144.8  | 0.971 | 0.979 | 0.992 | **0.902**| 15.9           | 798             | 0.702      |
| **DHM**   | 45.3 M         | 163.3  | 0.967 | 0.976 | 0.992 | 0.896    | 15.1           | 791             | 0.646      |
| **DHL**   | 42.6 M         | 121.7  | 0.976 | 0.966 | 0.991 | 0.869    | **11.8**       | 793             | 0.773      |
| YOLOv8x   | 68.1 M         | 257.4  | 0.960 | 0.981 | 0.991 | 0.898    | 21.8           | 790             | 0.692      |
| YOLOv9e   | 57.4 M         | 189.1  | 0.960 | 0.971 | 0.991 | 0.880    | 48.0           | 757             | 0.687      |
| YOLOv10x  | 29.4 M         | 160.0  | 0.967 | 0.971 | 0.990 | 0.893    | 17.9           | 793             | 0.755      |
| YOLO12x   | 59.0 M         | 198.5  | 0.966 | 0.964 | 0.989 | 0.870    | 24.7           | 775             | 0.635      |
| YOLO26x   | 55.6 M         | 193.4  | 0.964 | 0.941 | 0.980 | 0.823    | 18.7           | 814             | 0.961      |

Hardware: RTX 3060 12 GB, Ultralytics 8.4.x, torch 2.7.1 + CUDA 11.8. Inference
time is the per-image figure reported by `model.val()`.

## Notes

- **Optimizer.** `train.optimizer: auto` reproduces the thesis. With `auto`,
  Ultralytics chooses the optimizer and learning rate itself. On this dataset
  it picked AdamW with lr 0.002, so it ignores the tuned `lr0` and `momentum`.
  Set `optimizer: AdamW` to use the tuned values instead. That is a different
  experiment from the thesis.
- **Batch size.** The thesis used batch 16, lowered for some x-size models to
  fit 12 GB of GPU memory (baseline-x, YOLO12x and YOLO26x used 2, YOLOv9e 4,
  YOLOv8x and YOLOv10x 8). Use `--batch` to match.

## What changed from v1

v1 (the original notebooks) is kept as is on the [`v1` branch](https://github.com/Kickhands/PruningHeadOnYOLO11/tree/v1).

| v1 | v2 |
|----|----|
| `file-config/yolo11-dhs.yaml` and `yolo11-dhm.yaml` (now `configs/models/`) did **not** match the trained models (DHS kept the P5 backbone stage; DHM read from layer `-1` instead of backbone P3, which cannot build) | YAMLs rebuilt from the architectures printed in the training logs. They reproduce the same layers and parameter counts |
| Hard-coded `C:\Users\...` paths in every notebook | One `configs/experiment.yaml`, with paths relative to the repo |
| Roboflow API key written in the notebooks | Read from the `ROBOFLOW_API_KEY` environment variable |
| Hyperparameter file outside the repo | `configs/hyp/tuned.yaml`, taken from the training logs |
| Video counter reused one tracker across videos, so track IDs carried over | Fresh tracker per video |
| Video results written to a hard-coded `l-object/` folder | `runs/video/<model>/` + `summary.csv` |
| Results only in notebook output | CSV summaries in `runs/eval/` and `runs/video/` |
