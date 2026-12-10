"""Train the baseline and pruned-head YOLO11 models (or any Ultralytics model).

    python -m headprune.train --variant dhs --scale x
    python -m headprune.train --variant dhm --scale n s m l x  # every size of one variant
    python -m headprune.train --model yolov8x.yaml             # comparison models

YOLO11 variants are built from `yolo11<scale>.yaml`, i.e. from the yolo11.yaml
inside the installed Ultralytics library. Before training a variant, paste its
config from configs/models/ over that file (see README). --variant only names
the output folder; it does not change the architecture.

Every model is trained from scratch with the tuned hyperparameters in
configs/hyp/tuned.yaml. Weights end up in runs/train/<name>/weights/best.pt,
e.g. runs/train/yolo11x-dhs/.
"""

from __future__ import annotations

import sys
from pathlib import Path

from .config import base_parser, data_yaml, load_config, load_yaml, runs_dir
from .models import SCALES, VARIANTS, run_name


def train_one(model_path: str, name: str, cfg: dict, args) -> Path:
    from ultralytics import YOLO

    train_cfg = cfg["train"]
    save_dir = runs_dir(cfg, "train", name)
    if save_dir.exists() and not args.overwrite:
        sys.exit(f"{save_dir} already exists. Pass --overwrite, or --name for a new folder.")

    print(f"\n=== Training {name} ===")
    model = YOLO(model_path)

    hyp = load_yaml(train_cfg["hyp"])
    model.train(
        data=str(data_yaml(cfg)),
        epochs=args.epochs or train_cfg["epochs"],
        imgsz=train_cfg["imgsz"],
        batch=args.batch or train_cfg["batch"],
        workers=train_cfg["workers"],
        device=args.device if args.device is not None else train_cfg["device"],
        seed=train_cfg["seed"],
        optimizer=train_cfg["optimizer"],
        project=str(save_dir.parent),
        name=save_dir.name,
        exist_ok=True,
        **hyp,
    )
    best = save_dir / "weights" / "best.pt"
    print(f"Best weights: {best}")
    return best


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0])
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--variant",
        choices=VARIANTS,
        help="YOLO11 variant currently pasted into the library's yolo11.yaml (names the output folder)",
    )
    target.add_argument("--model", nargs="+", help="any Ultralytics model YAML, e.g. yolov8x.yaml")
    parser.add_argument("--scale", nargs="+", choices=SCALES, default=["x"], help="model size(s) (default: x)")
    parser.add_argument("--epochs", type=int, help="override train.epochs")
    parser.add_argument("--batch", type=int, help="override train.batch")
    parser.add_argument("--device", help="override train.device, e.g. 0 or cpu")
    parser.add_argument("--name", help="output folder name (only with a single model)")
    parser.add_argument("--overwrite", action="store_true", help="reuse an existing output folder")
    args = parser.parse_args()
    cfg = load_config(args.config)

    jobs: list[tuple[str, str]] = []  # (model path, run name)
    if args.variant:
        for scale in args.scale:
            jobs.append((f"yolo11{scale}.yaml", run_name(args.variant, scale)))
    else:
        for model in args.model:
            jobs.append((model, Path(model).stem))

    if args.name:
        if len(jobs) != 1:
            sys.exit("--name only works when training a single model.")
        jobs[0] = (jobs[0][0], args.name)

    for model_path, name in jobs:
        train_one(model_path, name, cfg, args)


if __name__ == "__main__":
    main()
